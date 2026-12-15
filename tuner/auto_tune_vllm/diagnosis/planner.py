"""The diagnosis loop: diagnose, propose, judge (MME, MOD-137).

How StudyController runs it (core/study_controller.py, the MOD-137 rule phase section):

1. After the baselines and starting points (the static recommendation, and the partner's
   current settings when they have GPUs), and before each further trial while the rule
   budget lasts: ``proposal = planner.propose(study)``; if there is one,
   ``study.enqueue_trial(proposal.params, user_attrs=proposal.user_attrs())``. The rule
   phase runs one trial at a time: each proposal depends on the last verdict.
2. When a rule trial finishes, just before it is told (Optuna doesn't change a finished
   trial): ``verdict = planner.judge(parent, child, rule)``, stored on the child as
   ``rule_verdict``. A kept change makes the child a candidate incumbent; a
   reverted one leaves the parent in place, and that change from that parent is tried.
3. When ``propose`` returns None or the budget runs out, Optuna's sampler takes the
   remaining trials (``diagnosis.then_search``), with frozen settings fixed
   (``optuna.samplers.PartialFixedSampler``).

How ``propose`` chooses:

* the **incumbent** is the best trial so far that ran with a full set of search-space
  parameters and that the loop accepts: a starting point, a search trial, or a rule trial
  whose change was kept. Feasible trials first; with none, the best infeasible one (fixing
  it is the job). Baselines usually have no search-space parameters, so a study needs a
  starting point (the static recommendation) for the loop to start from;
* every rule is checked against the incumbent's symptoms and the study's facts. ``finding``
  rules are recorded once on the study; ``freeze`` rules fix their settings at the
  incumbent's values; ``change`` rules give **candidates**: each alternative whose setting
  is in the search space and not frozen, that moves (``apply_change``), passes its ``if``
  guard, and hasn't been tried from this incumbent, with an identical trial not already run;
* candidates are ranked by predicted ``gain`` (largest first; a gain of 0 or less drops the
  candidate), then those without a gain in rulebook order. The first one is proposed.

"Tried" is keyed by (parent trial, change), so a kept "raise max_num_seqs" can be followed
by another raise from the new incumbent: the loop climbs.

Trial user attributes written by the loop:

* ``rule``, ``rule_change`` (e.g. "raise max_num_seqs"), ``rule_parent`` (trial number),
  ``rule_symptoms`` (the values that made the rule fire), ``rule_gain`` (predicted);
* ``rule_verdict``: {"kept": bool, "reasons": [...], "moved": {symptom: [before, after]}}.

Study user attributes: ``diagnosis_frozen`` ({setting: value}) and ``diagnosis_findings``
([{rule, trial, values, why}]). The decision trail and rule scorecard
(reporting/decision_trail.py) are built from these.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

from optuna.trial import FrozenTrial, TrialState

from ..core.parameters import EnvironmentParameter, ListParameter, RangeParameter
from ..core.starting_points import fit_value
from .conditions import MissingSymptom, evaluate, value
from .rules import Change, Rule, Rulebook
from .symptoms import read_symptoms, trial_symptoms

RULE = "rule"
RULE_CHANGE = "rule_change"
RULE_PARENT = "rule_parent"
RULE_SYMPTOMS = "rule_symptoms"
RULE_GAIN = "rule_gain"
RULE_VERDICT = "rule_verdict"
FROZEN = "diagnosis_frozen"
FINDINGS = "diagnosis_findings"
# Relative run-to-run noise assumed for a symptom or the objective when the baseline
# repeats didn't measure it (judge).
DEFAULT_NOISE = 0.05


@dataclass
class Diagnosis:
    """One rule checked against one trial's symptoms and the study's facts."""

    rule: Rule
    fired: Optional[bool]  # None: a symptom or fact it needs is unknown
    values: dict[str, float] = field(default_factory=dict)
    missing: Optional[str] = None


@dataclass
class Candidate:
    """One alternative of a fired rule, ready to try."""

    rule: Rule
    change: Change
    old_value: Any
    new_value: Any
    gain: Optional[float]
    values: dict[str, float]  # what made the rule fire


@dataclass
class Proposal:
    """A rule trial to enqueue."""

    rule: Rule
    change: Change
    parent_trial: int
    params: dict[str, Any]
    symptoms: dict[str, float]
    gain: Optional[float] = None
    passed_over: list[str] = field(default_factory=list)  # why other alternatives weren't proposed

    def user_attrs(self) -> dict[str, Any]:
        return {
            RULE: self.rule.id,
            RULE_CHANGE: self.change.describe(),
            RULE_PARENT: self.parent_trial,
            RULE_SYMPTOMS: self.symptoms,
            RULE_GAIN: self.gain,
        }


@dataclass
class Verdict:
    kept: bool
    reasons: list[str]
    moved: dict[str, tuple[Optional[float], Optional[float]]] = field(default_factory=dict)


# --- diagnosing ------------------------------------------------------------------------------


def diagnose(
    rulebook: Rulebook, symptoms: Mapping[str, float], facts: Optional[Mapping[str, float]] = None
) -> list[Diagnosis]:
    """Check every rule against a trial's symptoms and the study's facts."""
    known = {**(facts or {}), **symptoms}
    out = []
    for rule in rulebook:
        values = {name: known[name] for name in rule.symptoms_used() if name in known}
        try:
            out.append(Diagnosis(rule, evaluate(rule.when, known), values))
        except MissingSymptom as e:
            out.append(Diagnosis(rule, None, values, missing=e.args[0]))
    return out


def diagnose_metrics(rulebook: Rulebook, metrics: Mapping[str, Any], user_attrs=None, facts=None) -> list[Diagnosis]:
    return diagnose(rulebook, read_symptoms(metrics, user_attrs), facts)


# --- one change ------------------------------------------------------------------------------


def _number(v: Any) -> Optional[float]:
    if isinstance(v, bool) or v is None:
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def apply_change(change: Change, current: Any, parameter: Any) -> Optional[Any]:
    """The setting's new value, or None when it can't move: at the end of its range or
    options, ``set`` to the value it already has or to one the space doesn't have, or
    ``raise``/``lower`` on a setting without an order (on/off, or vLLM's default)."""
    if change.action == "set":
        ok, fitted = fit_value(parameter, change.to)
        return fitted if ok and fitted != current else None
    sign = 1 if change.action == "raise" else -1
    if isinstance(parameter, RangeParameter):
        cur = _number(current)
        if cur is None:
            return None
        low, high = float(parameter.min_value), float(parameter.max_value)
        if parameter.step:
            step = float(parameter.step)
        else:
            step = 1.0 if parameter.data_type is int else (high - low) / 10
        new = min(max(cur + sign * change.steps * step, low), high)
        new = int(round(new)) if parameter.data_type is int else round(new, 10)
        return None if new == cur else new
    if isinstance(parameter, (ListParameter, EnvironmentParameter)):
        cur = _number(current)
        numeric = sorted({n for n in (_number(o) for o in parameter.options) if n is not None})
        if cur is None or cur not in numeric:
            return None
        index = min(max(numeric.index(cur) + sign * change.steps, 0), len(numeric) - 1)
        if numeric[index] == cur:
            return None
        return next(o for o in parameter.options if _number(o) == numeric[index])
    return None  # BooleanParameter: only "set" moves it


# --- proposing -------------------------------------------------------------------------------


def _feasible(trial: FrozenTrial) -> bool:
    return all(v <= 0 for v in (trial.constraints or {}).values())


def noise_from_baselines(study: Any) -> dict[str, float]:
    """Run-to-run spread (max - min) of every symptom and of the objective across the
    completed baseline runs, which ran with identical settings. {} with fewer than two."""
    runs = [
        t for t in study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
        if t.user_attrs.get("is_baseline") and "failure_reason" not in t.user_attrs
    ]
    if len(runs) < 2:
        return {}
    values: dict[str, list[float]] = {}
    for t in runs:
        for name, v in trial_symptoms(t).items():
            values.setdefault(name, []).append(v)
        if t.values:
            values.setdefault("objective", []).append(t.values[0])
    return {name: max(vs) - min(vs) for name, vs in values.items() if len(vs) >= 2}


class Planner:
    """Chooses rule trials for a study. Everything it needs about earlier decisions is in the
    study, so a resumed study carries on where it stopped."""

    def __init__(
        self,
        rulebook: Rulebook,
        parameters: Mapping[str, Any],
        facts: Optional[Mapping[str, float]] = None,
        noise: Optional[Mapping[str, float]] = None,
        maximize: bool = True,
    ):
        self.rulebook = rulebook
        self.maximize = maximize  # the study's (first) objective direction
        self.parameters = {name: p for name, p in parameters.items() if p.enabled}
        self.facts = dict(facts or {})
        self.noise = dict(noise or {})  # symptom -> run-to-run spread from the baselines

    # -- incumbent --

    def incumbent(self, study: Any) -> Optional[FrozenTrial]:
        """The trial to improve on (module docstring)."""
        enabled = set(self.parameters)
        eligible = []
        for t in study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,)):
            attrs = t.user_attrs
            if "confirmation_of" in attrs or "failure_reason" in attrs or not enabled <= set(t.params):
                continue
            if RULE in attrs and not (attrs.get(RULE_VERDICT) or {}).get("kept"):
                continue
            eligible.append(t)
        if not eligible:
            return None
        pool = [t for t in eligible if _feasible(t)] or eligible
        sign = 1 if study.directions[0].name == "MAXIMIZE" else -1
        return max(pool, key=lambda t: (sign * t.values[0] if t.values else -math.inf, -t.number))

    # -- candidates --

    def candidates(self, study: Any, parent: FrozenTrial) -> tuple[list[Candidate], list[str]]:
        """Ranked candidates from ``parent``, and why the others were passed over. Records
        findings and frozen settings on the study as it goes."""
        symptoms = trial_symptoms(parent)
        known = {**self.facts, **symptoms}
        frozen = dict(study.user_attrs.get(FROZEN) or {})
        tried = self._tried(study, parent.number)
        passed: list[str] = []
        found: list[tuple[int, Candidate]] = []
        order = 0
        for d in diagnose(self.rulebook, symptoms, self.facts):
            rule = d.rule
            if d.fired is None:
                passed.append(f"{rule.id}: unknown ({d.missing} not measured or not in the context)")
                continue
            if not d.fired:
                continue
            if rule.then == "finding":
                self._record_finding(study, rule, parent, d.values)
                continue
            if rule.then == "freeze":
                newly = {n: parent.params.get(n) for n in rule.settings() if n in self.parameters and n not in frozen}
                if newly:
                    frozen.update(newly)
                    study.set_user_attr(FROZEN, frozen)
                continue
            if rule.then == "revert":
                continue  # applied by judge(): a child that changed answers isn't kept
            for change in rule.try_:
                order += 1
                label = f"{rule.id}: {change.describe()}"
                candidate = self._candidate(rule, change, parent, known, frozen, tried, study, d.values)
                if isinstance(candidate, str):
                    passed.append(f"{label}: {candidate}")
                else:
                    found.append((order, candidate))
        # Largest predicted gain first; without a gain, after those, in rulebook order.
        found.sort(key=lambda pair: (pair[1].gain is None, -(pair[1].gain or 0.0), pair[0]))
        return [c for _, c in found], passed

    def _candidate(self, rule, change, parent, known, frozen, tried, study, fired_values) -> Candidate | str:
        """A candidate, or why this alternative is passed over."""
        if change.setting not in self.parameters:
            return "not in the search space"
        if change.setting in frozen:
            return "frozen"
        if change.describe() in tried:
            return f"already tried from trial {parent.number}"
        old = parent.params.get(change.setting)
        new = apply_change(change, old, self.parameters[change.setting])
        if new is None:
            return f"can't move from {old!r}"
        values = {**known, "old_value": _number(old), "new_value": _number(new)}
        values = {k: v for k, v in values.items() if v is not None}
        if change.if_:
            try:
                if not evaluate(change.if_, values):
                    return f"guard {change.if_!r} is false for {new!r}"
            except MissingSymptom as e:
                return f"guard needs {e.args[0]}, which is unknown"
        gain = None
        if change.gain:
            try:
                gain = float(value(change.gain, values))
            except (MissingSymptom, ZeroDivisionError):
                gain = None
            if gain is not None and gain <= 0:
                return f"predicted gain {gain:.3g}"
        if self._already_ran(study, {**parent.params, change.setting: new}):
            return "these settings already ran"
        return Candidate(rule, change, old, new, gain, fired_values)

    def propose(self, study: Any) -> Optional[Proposal]:
        """The next rule trial, or None when no rule has an untried change left."""
        parent = self.incumbent(study)
        if parent is None:
            return None
        ranked, passed = self.candidates(study, parent)
        if not ranked:
            return None
        best = ranked[0]
        return Proposal(
            rule=best.rule,
            change=best.change,
            parent_trial=parent.number,
            params={**parent.params, best.change.setting: best.new_value},
            symptoms=best.values,
            gain=best.gain,
            passed_over=passed,
        )

    # -- judging --

    def judge(self, parent: FrozenTrial, child: FrozenTrial, rule: Rule) -> Verdict:
        """Keep the change if the child is feasible, every expectation was met beyond the
        noise, and the objective didn't get worse beyond the noise; otherwise revert it.

        Every check runs (no early return), so the verdict lists every reason, and
        ``moved`` records each expected symptom before and after for the decision trail.
        """
        reasons: list[str] = []
        moved: dict[str, tuple[Optional[float], Optional[float]]] = {}

        # 1. The child must have run and be feasible.
        reasons += self._infeasible_reasons(child)

        # 2. Every expectation of the rule must be met, beyond the noise.
        before, after = trial_symptoms(parent), trial_symptoms(child)
        for expectation in rule.expect:
            old, new = before.get(expectation.symptom), after.get(expectation.symptom)
            moved[expectation.symptom] = (old, new)
            problem = self._expectation_unmet(expectation, old, new)
            if problem:
                reasons.append(problem)

        # 3. The objective must not get worse beyond the noise.
        problem = self._objective_worse(parent, child)
        if problem:
            reasons.append(problem)

        return Verdict(kept=not reasons, reasons=reasons, moved=moved)

    def _infeasible_reasons(self, child: FrozenTrial) -> list[str]:
        """Why the child can't be kept, or [] when it ran and is feasible: it failed, or broke
        a constraint (a latency limit; the quality check, i.e. the ``answers-changed`` revert)."""
        reasons = []
        if child.state != TrialState.COMPLETE or "failure_reason" in child.user_attrs:
            reasons.append(f"failed: {child.user_attrs.get('failure_reason') or child.state.name}")
        for name, v in (child.constraints or {}).items():
            if v > 0 and name != "trial_failed":  # trial_failed repeats the failure above
                reasons.append(f"broke {name}")
        return reasons

    def _expectation_unmet(self, expectation: Any, old: Optional[float], new: Optional[float]) -> Optional[str]:
        """Why one expectation wasn't met, or None when it was."""
        name, goes = expectation.symptom, expectation.goes
        if new is None:
            return f"{name} not measured"
        if goes == "zero":
            return None if new == 0 else f"{name} is {new:g}, expected 0"
        if old is None:
            return f"{name} not measured on the parent: can't tell if it went {goes}"
        noise = self._noise(name, old)
        change = new - old if goes == "up" else old - new  # positive = moved the expected way
        if change > noise:
            return None
        return f"{name} went {old:g} -> {new:g}, expected {goes} by more than the noise ({noise:g})"

    def _objective_worse(self, parent: FrozenTrial, child: FrozenTrial) -> Optional[str]:
        """Why the objective got worse beyond the noise, or None."""
        if not parent.values or not child.values or child.user_attrs.get("failure_reason"):
            return None  # a failed child is already reverted by _infeasible_reasons
        old, new = parent.values[0], child.values[0]
        worse = (old - new) if self.maximize else (new - old)
        noise = self._noise("objective", old)
        if worse > noise:
            return f"objective went {old:g} -> {new:g}, worse by more than the noise ({noise:g})"
        return None

    def _noise(self, name: str, reference: Optional[float]) -> float:
        """How much ``name`` moves between identical runs: ``self.noise[name]`` (the
        baseline repeats' spread), else DEFAULT_NOISE of ``reference`` (0 without one)."""
        if self.noise.get(name) is not None:
            return float(self.noise[name])
        return DEFAULT_NOISE * abs(reference) if reference is not None else 0.0

    # -- bookkeeping in the study --

    @staticmethod
    def _tried(study: Any, parent_number: int) -> set[str]:
        return {
            t.user_attrs.get(RULE_CHANGE)
            for t in study.get_trials(deepcopy=False)
            if t.user_attrs.get(RULE_PARENT) == parent_number
        }

    @staticmethod
    def _already_ran(study: Any, params: Mapping[str, Any]) -> bool:
        states = (TrialState.COMPLETE, TrialState.RUNNING, TrialState.WAITING)
        return any(t.params == params for t in study.get_trials(deepcopy=False, states=states))

    @staticmethod
    def _record_finding(study: Any, rule: Rule, trial: FrozenTrial, values: Mapping[str, float]) -> None:
        findings = list(study.user_attrs.get(FINDINGS) or [])
        if any(f["rule"] == rule.id for f in findings):
            return
        findings.append({"rule": rule.id, "trial": trial.number, "values": dict(values), "why": rule.why})
        study.set_user_attr(FINDINGS, findings)
