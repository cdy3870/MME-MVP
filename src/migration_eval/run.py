"""Run an evaluation (RUN-1): the glue that chains the pieces into one report.

    records for a component
      -> profile and sample                              (profile.py, replay.select_sample)
      -> candidates: Stage 1 and Stage 2 filters         (candidates.py)
      -> the incumbent replayed 3 times -> noise floor   (noise_floor.py)
      -> each candidate on the sample, stopping early    (early_sample.py)
      -> per request: deterministic checks, then compare (checks.py, judge.py later)
      -> each output's correctness, labelled by a judge  (correctness.py, when the config has a judge)
         and agreement decided by the same judge model    (equivalence.py, EVL-5) instead of exact text
      -> agreement overall and by category               (agreement.py)
      -> latency, cost, conversion flags                 (metrics.py, request_builders.py)
      -> a verdict                                       (verdict.py)
      -> a Report                                        (models/report.py, schema/report.v0.schema.json)

Nothing here calls a provider directly. The model-calling function comes from the caller, as in
the replay (`CompleteFactory` below), and the harness never calls `migration_eval.start()`: it
would record the replays.

Open decisions (see the notes on RUN-1 and RUN-4):
    * the sample size per tier. EVL-2 says 50 to 200 requests per candidate "(smaller in smoke
      runs)", and NFR-8 mentions a 200-request smoke run in under 30 minutes. They disagree; the
      numbers in `TIER_SAMPLE_SIZE` are placeholders.
    * `replay_incumbent` takes one `complete` for every run, but the cache needs a different
      replica number for each of the three runs (see cache.py), so it needs a small change: take
      a function from the run number to a `complete`.
    * `count_agreements` returns only a count, and the report needs a yes/no per request (for the
      categories and the check failures), so `request_outcomes` below replaces it for the report.
    * a `Comparator` receives two results and not the request, but the deterministic checks need
      the request, so they are applied in `request_outcomes`, before the comparator.
    * without a judge the comparator is `same_output` (identical text), which only suits
      structured components; with one (`judge_model`), agreement is the judge's (EVL-5) unless
      `judge_agreement` is off.
    * the stages become resumable jobs under RUN-4, so this function should be a straight line of
      stage functions that can each be run, saved and skipped on resume
    * what `spending_cap_usd` covers (candidate calls, incumbent replays, the judge) and what a
      run does when the cap is reached: stop and mark the unfinished candidates "insufficient
      data" (RUN-5, RUN-6)
    * early stopping (`run_candidate`) counts agreement with the comparator alone, while the
      report's outcomes also apply the deterministic checks, so a candidate can be stopped
      slightly later or earlier than its final numbers suggest
    * an incumbent that is not in the catalog has no prices, so its replays are not metered
    * no rate limiter is passed to the replays yet: where the partner's limits come from is open
    * a baseline where most calls failed (a bad key, an outage) is treated as unmeasurable: with
      failures counted as disagreement its noise floor would be near 0, and a candidate that fails
      just as often would then look "safe to swap". `MAX_BASELINE_FAILURE_RATE` is a placeholder.
"""

from __future__ import annotations

import itertools
import json
import os
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from migration_eval.agreement import Agreement, agreement, agreement_by_category
from migration_eval.candidates import API_HOSTING, Constraints, dropped_for_report, stage_one, stage_two
from migration_eval.capture.grading import Grade, grade
from migration_eval.catalog import CatalogError, Offering, catalog_provenance, load_catalog
from migration_eval.checks import CheckResult, first_failure, run_checks
from migration_eval.correctness import JUDGE_PROVIDER, CorrectnessJudge, Label, judge_info
from migration_eval.equivalence import PROMPT_VERSION as AGREEMENT_PROMPT_VERSION
from migration_eval.equivalence import MAX_JUDGE_FAILURE_RATE, EquivalenceJudge
from migration_eval.early_sample import CandidateRun, run_candidate
from migration_eval.metrics import LatencySummary, candidate_metrics, latency_summary
from migration_eval.models import CallRecord, Report
from migration_eval.noise_floor import NOISE_FLOOR_RUNS, Comparator, noise_floor, replay_incumbent, same_output
from migration_eval.pricing import request_cost
from migration_eval.profile import Incumbent, Profile, build_profile, records_for_component
from migration_eval.replay import CompleteFn, ReplayResult, error_result, select_sample
from migration_eval.request_builders import unconverted_for_report
from migration_eval.verdict import CorrectnessComparison, Thresholds, Verdict, assign_verdict, explain_verdict

Tier = Literal["smoke", "full"]

TIER_SAMPLE_SIZE: dict[Tier, int] = {"smoke": 50, "full": 200}  # placeholders, see the open decisions
MAX_BASELINE_FAILURE_RATE = 0.5  # above this share of failed incumbent calls there is no usable noise floor
ERRORS_SHOWN_PER_MODEL = 3  # how many distinct error messages the report keeps for each model

# Given the provider the traffic was logged from, return the function that calls models.
# (`request_builders.make_complete` is the real one; tests pass a fake.)
CompleteFactory = Callable[[str], CompleteFn]

# Told each model's correctness labels as they are made: (provider, model, [(request id, label)]).
# The labels' reasons can quote the request, so they are kept with the partner's data, not in the report.
LabelsSink = Callable[[str, str, list[tuple[str, Label]]], None]


class RunError(Exception):
    """The run cannot start or continue for a reason the user can fix: no replay-grade records for
    the component, no incumbent, a bad catalog, an empty allow-list. The message says which."""


@dataclass(frozen=True)
class RunConfig:
    component: str
    tier: Tier  # "smoke" or "full": sets the sample size
    spending_cap_usd: float  # the most this run may spend on provider calls (RUN-5)
    allow_list: frozenset[str]  # providers candidates may be called on; empty drops everything
    cost_cap_usd: float | None = None  # Stage 2: drop candidates predicted above this per month
    hosting: str = API_HOSTING
    region: str | None = None
    window: timedelta = timedelta(days=7)  # the period the records cover, for the monthly prediction
    replay_speed: float = 1.0  # 1 is the logged pace, and the only speed at which latency is comparable
    seed: int = 1  # the same seed picks the same sample, so candidates are compared on the same requests
    judge_model: str | None = None  # the correctness judge (EVL-9, correctness.JUDGE_MODEL); None: not judged
    judge_provider: str = JUDGE_PROVIDER  # where the judge runs: anthropic, or openrouter for a non-Claude judge
    judge_agreement: bool = True  # with a judge, it also decides agreement (EVL-5); off: exact text match
    judge_rubric: str | None = None  # the component's own rubric for the judge, if it has one


@dataclass(frozen=True)
class Prepared:
    """What the run works on, decided once and shared by every candidate."""

    records: list[CallRecord]  # the component's replay-grade records
    profile: Profile
    incumbent: Incumbent
    sample: list[CallRecord]  # the same requests for every candidate, in time order
    tokens: TokenEstimates | None = None  # bounds for the spend meter, from the logged usage


@dataclass(frozen=True)
class Baseline:
    """The incumbent measured now (EVL-1, EVL-7): what candidates are compared with."""

    runs: list[list[ReplayResult]]  # one list of results per replay, each lined up with the sample
    noise_floor: float | None
    latency: LatencySummary
    cost_per_request_usd: float | None


@dataclass(frozen=True)
class CandidateEvaluation:
    """Everything the report needs about one candidate, before it is turned into the schema."""

    offering: Offering
    run: CandidateRun
    outcomes: list[bool]  # one per request run: did it agree with the incumbent?
    checks: list[list[CheckResult]]  # the deterministic checks for each request run
    cancelled: bool = False  # not finished because the run was stopped or hit its cap (RUN-6)
    labels: list[Label] | None = None  # the judge's label per request run (EVL-9); None when not judged


@dataclass
class SpendMeter:
    """Keeps the running total of what the run has spent and refuses calls that could pass the cap (RUN-5)."""

    cap_usd: float
    spent_usd: float = 0.0
    refused: int = 0  # calls not made because they might have passed the cap

    def can_afford(self, worst_case_usd: float) -> bool:
        """True when spending `worst_case_usd` more stays within the cap."""
        return self.spent_usd + worst_case_usd <= self.cap_usd

    def record(self, actual_usd: float) -> None:
        """Add what a finished call really cost (a negative amount takes back an over-estimate)."""
        self.spent_usd += actual_usd


CHARS_PER_TOKEN = 4  # a rough rule, used only to bound a request's input cost when its record has no usage
DEFAULT_OUTPUT_TOKENS = 4096  # assumed when a request sets no output limit and nothing better is known
SAME_PROVIDER_MARGIN = 1.2  # logged input tokens, sent to a model of the provider that logged them
OTHER_PROVIDER_MARGIN = 1.5  # another provider's tokenizer and request format can count quite differently
OUTPUT_MARGIN = 2.0  # times the longest logged answer, when a request sets no output limit
MIN_OUTPUT_TOKENS = 256


def logged_input_tokens(record: CallRecord) -> int | None:
    """The whole prompt the provider counted for a logged call, cached parts included.

    Anthropic's `input_tokens` leaves out what was read from or written to its prompt cache, so
    those are added back; OpenAI's and Gemini's already include their cached tokens.
    """
    usage = record.usage
    if usage is None or usage.input_tokens is None:
        return None
    if record.provider == "anthropic":
        return usage.input_tokens + (usage.cached_input_tokens or 0) + (usage.cache_write_input_tokens or 0)
    return usage.input_tokens


def _request_key(request: Any) -> str:
    return request.model_dump_json()


@dataclass
class TokenEstimates:
    """How many tokens a call could use, before it is sent, for the spend meter's worst case (RUN-5).

    Input, best source first:
      1. what the same model really counted for the same request earlier in this run (the
         baseline replays each request three times);
      2. the logged count for the request (cached parts included), with a margin for the
         model's tokenizer and request format: SAME_PROVIDER_MARGIN for the provider that logged
         it, OTHER_PROVIDER_MARGIN for another;
      3. the request's JSON length / CHARS_PER_TOKEN, for a record without usage.

    Output: the request's own limit when it sets one. Otherwise OUTPUT_MARGIN times the longest
    answer logged for the component (at least MIN_OUTPUT_TOKENS, at most DEFAULT_OUTPUT_TOKENS),
    or DEFAULT_OUTPUT_TOKENS when nothing was logged. A call with no limit can still answer
    longer than that, so the cap bounds what the run expects to spend rather than every case.
    """

    logged: dict[str, CallRecord]  # by request
    output_bound: int
    seen: dict[tuple[str, str, str], int] = field(default_factory=dict)  # (provider, model, request) -> real input tokens

    @classmethod
    def from_records(cls, records: list[CallRecord]) -> TokenEstimates:
        outputs = [r.usage.output_tokens for r in records if r.usage is not None and r.usage.output_tokens is not None]
        bound = DEFAULT_OUTPUT_TOKENS
        if outputs:
            bound = min(DEFAULT_OUTPUT_TOKENS, max(MIN_OUTPUT_TOKENS, round(max(outputs) * OUTPUT_MARGIN)))
        return cls(logged={_request_key(r.request): r for r in records}, output_bound=bound)

    def input_tokens(self, provider: str, model: str, request: Any) -> int:
        key = _request_key(request)
        if (provider, model, key) in self.seen:
            return self.seen[(provider, model, key)]
        record = self.logged.get(key)
        logged = logged_input_tokens(record) if record is not None else None
        if logged is not None:
            margin = SAME_PROVIDER_MARGIN if provider == record.provider else OTHER_PROVIDER_MARGIN
            return round(logged * margin) + 1
        return len(key) // CHARS_PER_TOKEN + 1

    def output_tokens(self, request: Any) -> int:
        limit = request.parameters.max_output_tokens if request.parameters else None
        return limit or self.output_bound

    def observe(self, provider: str, model: str, request: Any, result: ReplayResult) -> None:
        """Remember what the model really counted, for its next call with this request."""
        if result.input_tokens is not None:
            self.seen[(provider, model, _request_key(request))] = result.input_tokens


def metered(complete: CompleteFn, meter: SpendMeter, offering: Offering, tokens: TokenEstimates | None = None) -> CompleteFn:
    """Wrap `complete` so each call is checked against the cap first, using the worst case cost
    (`tokens`' input and output bounds at `offering`'s prices; without `tokens`, the request's JSON
    length and its output limit or DEFAULT_OUTPUT_TOKENS), and recorded after.
    A call that would pass the cap is not sent: it returns a ReplayResult with an `error`.
    """

    async def wrapper(provider: str, model: str, request: Any) -> ReplayResult:
        if tokens is not None:
            input_tokens, output_tokens = tokens.input_tokens(provider, model, request), tokens.output_tokens(request)
        else:
            input_tokens = len(_request_key(request)) // CHARS_PER_TOKEN + 1
            limit = request.parameters.max_output_tokens if request.parameters else None
            output_tokens = limit or DEFAULT_OUTPUT_TOKENS
        worst_case = request_cost(offering, input_tokens, output_tokens)

        if not meter.can_afford(worst_case):
            meter.refused += 1
            return error_result("spending cap reached")

        meter.record(worst_case)  # reserve it first: calls run concurrently
        try:
            result = await complete(provider, model, request)
        except BaseException:
            meter.record(-worst_case)  # nothing was spent (for example a 429 that will be retried)
            raise

        if result.input_tokens is not None and result.output_tokens is not None:
            meter.record(request_cost(offering, result.input_tokens, result.output_tokens) - worst_case)
        if tokens is not None:
            tokens.observe(provider, model, request, result)
        return result

    return wrapper


# --- the stages ----------------------------------------------------------------------------


def prepare(records: list[CallRecord], config: RunConfig) -> Prepared:
    """Pick the work: the component's replay-grade records (`grading`), its profile and incumbent
    (`profile.build_profile`), and the sample (`replay.select_sample`, sized by the tier and seeded
    by `config.seed`). Raise RunError when there is nothing to evaluate.
    """
    component_records = [
        r for r in records_for_component(records, config.component) if grade(r).grade == Grade.REPLAY_GRADE
    ]
    if not component_records:
        raise RunError(f"no replay-grade records for component {config.component!r}")

    profile = build_profile(component_records, config.component)
    if profile.incumbent is None:
        raise RunError(f"could not tell which model component {config.component!r} runs on")

    sample = select_sample(component_records, TIER_SAMPLE_SIZE[config.tier], config.seed)
    return Prepared(
        records=component_records, profile=profile, incumbent=profile.incumbent, sample=sample,
        tokens=TokenEstimates.from_records(component_records),
    )  # fmt: skip


def choose_candidates(
    catalog_path: Path, prepared: Prepared, config: RunConfig
) -> tuple[list[Offering], list[dict]]:
    """Load the catalog, run Stage 1 then Stage 2 (when a cost cap is set), and return
    `(candidates, dropped)`, where `dropped` is `dropped_for_report`'s output. An empty
    allow-list drops everything (a RunError is kinder than an empty report, say which you chose).

    An empty allow-list is a RunError here: it would drop every offering, and a report that says
    "nothing was tested" for a setup mistake is worse than telling the user.
    """
    if not config.allow_list:
        raise RunError("the provider allow-list is empty, so no candidate may be called")

    try:
        catalog = load_catalog(catalog_path)
    except CatalogError as exc:
        raise RunError(str(exc)) from exc

    constraints = Constraints(allow_list=config.allow_list, hosting=config.hosting, region=config.region)
    kept, dropped_one = stage_one(catalog, prepared.profile, constraints)

    dropped_two: list[tuple[Offering, list[str]]] = []
    if config.cost_cap_usd is not None:
        kept, dropped_two = stage_two(kept, prepared.records, config.window, config.cost_cap_usd)

    return kept, dropped_for_report(dropped_one, dropped_two)


def incumbent_offering(catalog_path: Path, incumbent: Incumbent) -> Offering | None:
    """The incumbent's catalog entry (for its prices), or None when the catalog does not list it."""
    try:
        catalog = load_catalog(catalog_path)
    except CatalogError as exc:
        raise RunError(str(exc)) from exc
    return next((o for o in catalog.offerings if (o.provider, o.model) == (incumbent.provider, incumbent.model)), None)


async def measure_baseline(
    prepared: Prepared,
    incumbent_offering: Offering | None,
    make_complete: CompleteFactory,
    config: RunConfig,
    comparator: Comparator = same_output,
    meter: SpendMeter | None = None,
    on_request_done: Callable[[], None] | None = None,
) -> Baseline:
    """Replay the incumbent three times on the sample, then take the noise floor, the latency and
    the cost of those replays. `incumbent_offering` is the incumbent's catalog entry for its
    prices, or None when it is not in the catalog (cost is then None). `on_request_done` is
    called as each replayed request finishes, for progress.
    """
    incumbent = prepared.incumbent
    complete = make_complete(incumbent.provider)  # the factory is told where the traffic came from
    if meter is not None and incumbent_offering is not None:
        complete = metered(complete, meter, incumbent_offering, prepared.tokens)

    runs = await replay_incumbent(
        prepared.sample, incumbent.provider, incumbent.model, complete, speed=config.replay_speed,
        on_request_done=on_request_done,
    )  # fmt: skip

    every_call = [result for run in runs for result in run]
    if incumbent_offering is None:
        latency, cost_per_request = latency_summary(every_call), None
    else:
        measured = candidate_metrics(incumbent_offering, every_call)
        latency, cost_per_request = measured.latency, measured.cost_per_request_usd

    failed = sum(1 for result in every_call if result.error is not None)
    usable = not every_call or failed / len(every_call) <= MAX_BASELINE_FAILURE_RATE
    floor = noise_floor(runs, comparator) if usable else None

    return Baseline(runs=runs, noise_floor=floor, latency=latency, cost_per_request_usd=cost_per_request)


def request_outcomes(
    sample: list[CallRecord],
    candidate_results: list[ReplayResult],
    baseline: Baseline,
    comparator: Comparator = same_output,
) -> tuple[list[bool], list[list[CheckResult]]]:
    """For each request the candidate ran: run the deterministic checks (`checks.run_checks`
    against the incumbent's first run); a failed check means "different" without asking the
    comparator; otherwise the candidate agrees when most of the incumbent's runs agree with it
    (the same rule as `early_sample.count_agreements`). Return the yes/no list and each request's
    checks.
    """
    outcomes: list[bool] = []
    all_checks: list[list[CheckResult]] = []

    for i, (record, candidate) in enumerate(zip(sample, candidate_results)):
        incumbent_results = [run[i] for run in baseline.runs]
        checks = run_checks(record.request, incumbent_results[0], candidate)
        all_checks.append(checks)

        if first_failure(checks) is not None:
            outcomes.append(False)
            continue

        votes = sum(1 for incumbent in incumbent_results if comparator(candidate, incumbent))
        outcomes.append(votes * 2 > len(incumbent_results))

    return outcomes, all_checks


async def evaluate_candidate(
    offering: Offering,
    prepared: Prepared,
    baseline: Baseline,
    make_complete: CompleteFactory,
    config: RunConfig,
    comparator: Comparator = same_output,
    should_cancel: Callable[[], bool] = lambda: False,
    meter: SpendMeter | None = None,
    on_request_done: Callable[[], None] | None = None,
    equivalence: EquivalenceJudge | None = None,
) -> CandidateEvaluation:
    """Run one candidate with `early_sample.run_candidate` and turn its results into outcomes.
    With `equivalence` (EVL-5), each batch's comparisons with the incumbent's runs are judged
    before they are counted, and `comparator` should be `equivalence.comparator`.
    Stop when `should_cancel()` is true or the spend meter refuses, and return what finished,
    marked `cancelled`. `on_request_done` is called as each request finishes, for progress.
    """
    send = make_complete(prepared.incumbent.provider)  # the factory is told where the traffic came from
    if meter is not None:
        send = metered(send, meter, offering, prepared.tokens)

    async def complete(provider: str, model: str, request: Any) -> ReplayResult:
        if should_cancel():
            return error_result("run stopped")
        return await send(provider, model, request)

    refused_before = meter.refused if meter is not None else 0
    floor = baseline.noise_floor if baseline.noise_floor is not None else 0.0  # 0 never stops a run early

    async def judge_batch(records: list[CallRecord], results: list[ReplayResult], incumbent_runs: list[list[ReplayResult]]) -> None:
        assert equivalence is not None
        await equivalence.judge_pairs([(r.request, c, run[i]) for i, (r, c) in enumerate(zip(records, results)) for run in incumbent_runs])

    candidate_run = await run_candidate(
        offering.provider,
        offering.model,
        prepared.sample,
        baseline.runs,
        floor,
        complete,
        comparator,
        speed=config.replay_speed,
        on_request_done=on_request_done,
        before_counting=judge_batch if equivalence is not None else None,
    )
    outcomes, checks = request_outcomes(prepared.sample, candidate_run.results, baseline, comparator)

    cancelled = should_cancel() or (meter is not None and meter.refused > refused_before)
    return CandidateEvaluation(offering=offering, run=candidate_run, outcomes=outcomes, checks=checks, cancelled=cancelled)


def _unfinished(offering: Offering) -> CandidateEvaluation:
    """A candidate that was never started because the run was stopped first."""
    run = CandidateRun(offering.provider, offering.model, [], None, 0, False)
    return CandidateEvaluation(offering=offering, run=run, outcomes=[], checks=[], cancelled=True)


def correctness_summary(records: list[CallRecord], labels: list[Label]) -> tuple[dict[str, Any], Agreement]:
    """The report's correctness counts for one model, and its correct rate for the verdict."""
    judged = [(r, l) for r, l in zip(records, labels) if l.label is not None]
    outcomes = [l.label == "correct" for _, l in judged]
    overall = agreement(outcomes)
    by_category = agreement_by_category([r for r, _ in judged], outcomes)
    counts = Counter(l.label for _, l in judged)
    summary = {
        "correct": counts["correct"], "partly_correct": counts["partly_correct"], "wrong": counts["wrong"],
        "unjudged": len(labels) - len(judged), "n": overall.n,
        "rate": overall.rate, "ci_low": overall.ci_low, "ci_high": overall.ci_high,
        "by_category": [
            {"category": name, "correct": a.agreed, "n": a.n, "rate": a.rate, "ci_low": a.ci_low, "ci_high": a.ci_high}
            for name, a in by_category.items()
        ],
    }  # fmt: skip
    return summary, overall


def _candidate_entry(
    evaluation: CandidateEvaluation, prepared: Prepared, baseline: Baseline, thresholds: Thresholds,
    incumbent_correct_rate: float | None = None, equivalence: EquivalenceJudge | None = None,
) -> dict[str, Any]:
    run, offering = evaluation.run, evaluation.offering
    ran = prepared.sample[: len(evaluation.outcomes)]
    correctness, comparison = None, None
    if evaluation.labels is not None:
        correctness, correct = correctness_summary(prepared.sample[: len(evaluation.labels)], evaluation.labels)
        if incumbent_correct_rate is not None:
            comparison = CorrectnessComparison(candidate=correct, incumbent_rate=incumbent_correct_rate)

    overall = agreement(evaluation.outcomes)
    by_category = {
        name: a for name, a in agreement_by_category(ran, evaluation.outcomes).items()
    }
    metrics = candidate_metrics(offering, run.results)
    conversion = unconverted_for_report(run.results)
    converted = conversion["converted_requests"] > 0

    if evaluation.cancelled:
        verdict, explanation = Verdict.INSUFFICIENT_DATA, "The run was stopped before this candidate finished."
    elif baseline.noise_floor is None:
        verdict = Verdict.INSUFFICIENT_DATA
        explanation = "The current model could not be measured against itself, so there is no noise floor to compare with."
        if equivalence is not None and equivalence.failures:
            explanation += " Most of the agreement judge's comparisons failed: see the calls that failed."
    else:
        verdict = assign_verdict(
            run, overall, by_category, baseline.noise_floor, thresholds, used_converted_requests=converted, correctness=comparison
        )
        explanation = explain_verdict(
            verdict, run, overall, baseline.noise_floor, thresholds, by_category=by_category,
            used_converted_requests=converted, correctness=comparison,
        )  # fmt: skip

    failures = Counter(f.check for f in (first_failure(c) for c in evaluation.checks) if f is not None)
    return {
        "provider": offering.provider,
        "model": offering.model,
        "verdict": verdict.name.lower(),
        "explanation": explanation,
        "stopped_early": run.stopped_early,
        "requests_run": run.requests_run,
        "agreement": asdict(overall),
        "by_category": [{"category": name, "agreement": asdict(a)} for name, a in by_category.items()],
        "latency": asdict(metrics.latency),
        "cost": {"total_usd": metrics.cost_usd, "per_request_usd": metrics.cost_per_request_usd},
        "conversion": conversion,
        "check_failures": [{"check": name, "requests": n} for name, n in sorted(failures.items())],
        "correctness": correctness,
        "comparisons": equivalence.counts(
            [(output, replayed[i]) for i, output in enumerate(run.results) for replayed in baseline.runs],
            better=("candidate better", "current model better"),
        ) if equivalence is not None and run.results else None,
    }


def _failures(where: str, results: list[ReplayResult]) -> list[dict[str, Any]]:
    """The most common error messages among `results`, so a run where calls failed says why."""
    counts = Counter(r.error for r in results if r.error is not None)
    return [{"where": where, "message": message, "count": n} for message, n in counts.most_common(ERRORS_SHOWN_PER_MODEL)]


def build_report(
    config: RunConfig,
    prepared: Prepared,
    baseline: Baseline,
    evaluations: list[CandidateEvaluation],
    dropped: list[dict],
    catalog_path: Path,
    incumbent_offering: Offering | None,
    now: datetime,
    incumbent_labels: list[Label] | None = None,
    judge_metered: bool = True,
    equivalence: EquivalenceJudge | None = None,
) -> Report:
    """Assemble the `Report` (schema/report.v0.schema.json): per candidate the agreement overall
    and by category, latency, cost, conversion summary (`request_builders.unconverted_for_report`),
    check-failure counts, and the verdict and its explanation (`verdict.assign_verdict`,
    `explain_verdict`). A cancelled candidate is "insufficient data". Validate by building the
    model, so a schema mismatch is an error here and not in the viewer.
    """
    thresholds = Thresholds()
    provenance = catalog_provenance(catalog_path)
    incumbent_correctness, incumbent_rate = None, None
    if incumbent_labels is not None:
        incumbent_correctness, correct = correctness_summary(prepared.sample, incumbent_labels)
        incumbent_rate = correct.rate

    errors = _failures("baseline", [result for run in baseline.runs for result in run])
    if equivalence is not None:  # why the agreement judge's calls failed: the reason only, never the reply
        errors += [
            {"where": "agreement judge", "message": message, "count": n}
            for message, n in sorted(equivalence.failures.items(), key=lambda item: -item[1])[:ERRORS_SHOWN_PER_MODEL]
        ]  # fmt: skip
    unjudged = Counter(
        label.reason.split(":")[0] if "reply" in label.reason else label.reason[:200]
        for labels in [incumbent_labels or [], *[e.labels or [] for e in evaluations]]
        for label in labels if label.label is None and not label.reason.startswith("not judged")
    )  # fmt: skip
    errors += [{"where": "correctness judge", "message": m, "count": n} for m, n in unjudged.most_common(ERRORS_SHOWN_PER_MODEL)]
    for evaluation in evaluations:
        errors += _failures(f"{evaluation.offering.provider}/{evaluation.offering.model}", evaluation.run.results)

    return Report.model_validate(
        {
            "schema_version": "v0",
            "generated_at": now,
            "component": config.component,
            "catalog": {"sha256": provenance["catalog_sha256"], "as_of": provenance["catalog_as_of"]},
            "incumbent": {
                "provider": prepared.incumbent.provider,
                "model": prepared.incumbent.model,
                "latency": asdict(baseline.latency),
                "cost_per_request_usd": baseline.cost_per_request_usd,
                "correctness": incumbent_correctness,
            },
            "sample": {
                "records_available": len(prepared.records),
                "requests_replayed": len(prepared.sample),
                "replay_speed": config.replay_speed,
                "seed": config.seed,
            },
            "noise_floor": {
                "value": baseline.noise_floor, "runs": len(baseline.runs), "requests": len(prepared.sample),
                "comparisons": equivalence.counts([
                    (a, b) for i in range(len(prepared.sample)) for a, b in itertools.combinations([run[i] for run in baseline.runs], 2)
                ], better=("one replay better", "one replay better")) if equivalence is not None else None,
            },  # fmt: skip
            "thresholds": asdict(thresholds),
            "candidates": [_candidate_entry(e, prepared, baseline, thresholds, incumbent_rate, equivalence) for e in evaluations],
            "dropped_candidates": dropped,
            "errors": errors,
            "judge": {
                **judge_info(config.judge_model, config.judge_rubric, config.judge_provider, judge_metered),
                "agreement_prompt_version": AGREEMENT_PROMPT_VERSION if equivalence is not None else None,
            } if config.judge_model else None,
        }
    )


async def run_evaluation(
    records: list[CallRecord],
    catalog_path: Path,
    config: RunConfig,
    make_complete: CompleteFactory,
    *,
    comparator: Comparator = same_output,
    on_stage: Callable[[str], None] | None = None,
    should_cancel: Callable[[], bool] = lambda: False,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    meter: SpendMeter | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    judge_complete: CompleteFn | None = None,
    on_labels: LabelsSink | None = None,
) -> Report:
    """Evaluate every candidate for one component and return the report.

    The stages, in order, each announced to `on_stage` (for progress and for RUN-4's jobs):
    "prepare", "candidates", "baseline", one "candidate <provider>/<model>" per candidate, then
    "report". The candidates are run one after another (they share the rate limits), each against
    the same sample and the same incumbent runs. A stop request or the spending cap ends the run
    early and the report still gets written, with the unfinished candidates marked
    "insufficient data" (RUN-6).

    Pass a `meter` to read the spend while the run is going (the server shows it); by default one
    is made from `config.spending_cap_usd`.

    `on_progress(done, total)` counts the replayed requests of the stage going on: (0, total) when
    the baseline or a candidate starts, then once per finished request (retries are not counted
    again). The baseline's total is three replays of the sample; a candidate's is the sample, and
    it can end below that when early stopping drops the candidate.

    With `config.judge_model`, every output is labelled for correctness (EVL-9) by `judge_complete`
    (the judge's model, metered like every other call when the catalog prices it): a
    "correctness baseline" stage after the baseline, and a "correctness <provider>/<model>" stage
    after each candidate. Each model's labels go to `on_labels`; the report keeps only counts.
    """
    announce = on_stage or (lambda stage: None)
    if config.judge_model and judge_complete is None:
        raise RunError("the run has a correctness judge but nothing to call it with")
    if meter is None:
        meter = SpendMeter(config.spending_cap_usd)
    counts = {"done": 0, "total": 0}

    def begin(total: int) -> None:
        counts.update(done=0, total=total)
        if on_progress is not None:
            on_progress(0, total)

    def request_done() -> None:
        counts["done"] += 1
        if on_progress is not None:
            on_progress(counts["done"], counts["total"])

    announce("prepare")
    prepared = prepare(records, config)

    announce("candidates")
    candidates, dropped = choose_candidates(catalog_path, prepared, config)

    announce("baseline")
    begin(NOISE_FLOOR_RUNS * len(prepared.sample))
    incumbent_prices = incumbent_offering(catalog_path, prepared.incumbent)
    baseline = await measure_baseline(prepared, incumbent_prices, make_complete, config, comparator, meter, request_done)
    if meter.refused:
        raise RunError("the spending cap was reached before the current model's baseline finished")

    judge, judge_prices, equivalence = None, None, None
    if config.judge_model:
        judge_prices = incumbent_offering(catalog_path, Incumbent(config.judge_provider, config.judge_model))
        send = metered(judge_complete, meter, judge_prices) if judge_prices is not None else judge_complete  # type: ignore[arg-type]
        judge = CorrectnessJudge(send, model=config.judge_model, provider=config.judge_provider, rubric=config.judge_rubric)
        if config.judge_agreement:  # EVL-5: the same model decides agreement, with its own prompt
            equivalence = EquivalenceJudge(send, model=config.judge_model, provider=config.judge_provider, rubric=config.judge_rubric)
            comparator = equivalence.comparator

    if equivalence is not None and baseline.noise_floor is not None:
        # The noise floor again, from the judge's verdicts on every pair of the incumbent's replays.
        announce("agreement baseline")
        pairs = [
            (record.request, a, b)
            for i, record in enumerate(prepared.sample)
            for a, b in itertools.combinations([run[i] for run in baseline.runs], 2)
        ]  # fmt: skip
        begin(len(pairs))
        await equivalence.judge_pairs(pairs, request_done)
        tally = equivalence.counts([(a, b) for _, a, b in pairs])
        failed = tally.get("judge failed", 0) / len(pairs) if pairs else 0.0
        # A judge that mostly failed (no credits, unreadable replies) measured nothing: say so, not 0%.
        floor = noise_floor(baseline.runs, comparator) if failed <= MAX_JUDGE_FAILURE_RATE else None
        baseline = replace(baseline, noise_floor=floor)

    async def judged(provider: str, model: str, records_run: list[CallRecord], outputs: list[ReplayResult]) -> list[Label]:
        begin(len(outputs))
        labels = await judge.label_all(records_run, outputs, request_done)  # type: ignore[union-attr]
        if on_labels is not None:
            on_labels(provider, model, [(r.id, label) for r, label in zip(records_run, labels)])
        return labels

    incumbent_labels = None
    if judge is not None:
        announce("correctness baseline")
        incumbent_labels = await judged(prepared.incumbent.provider, prepared.incumbent.model, prepared.sample, baseline.runs[0])

    evaluations: list[CandidateEvaluation] = []
    for offering in candidates:
        if should_cancel() or meter.refused or any(e.cancelled for e in evaluations):
            evaluations.append(_unfinished(offering))
            continue
        announce(f"candidate {offering.provider}/{offering.model}")
        begin(len(prepared.sample))
        evaluation = await evaluate_candidate(
            offering, prepared, baseline, make_complete, config, comparator, should_cancel, meter, request_done, equivalence
        )
        if judge is not None and evaluation.run.results:
            announce(f"correctness {offering.provider}/{offering.model}")
            refused_before = meter.refused
            labels = await judged(offering.provider, offering.model, prepared.sample[: len(evaluation.run.results)], evaluation.run.results)
            evaluation = replace(evaluation, labels=labels, cancelled=evaluation.cancelled or meter.refused > refused_before)
        evaluations.append(evaluation)

    announce("report")
    metered_judge = judge is not None and judge_prices is not None
    return build_report(
        config, prepared, baseline, evaluations, dropped, catalog_path, incumbent_prices, now(), incumbent_labels, metered_judge, equivalence
    )


def write_report(report: Report, path: Path) -> None:
    """Write the report as JSON (RPT-1's `report.json`): `model_dump(mode="json", by_alias=True)`,
    indented, with the file readable by its owner only (it describes partner traffic).
    """
    text = json.dumps(report.model_dump(mode="json", by_alias=True), indent=2) + "\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        os.fchmod(handle.fileno(), 0o600)  # the mode above only applies when the file is new
        handle.write(text)
