"""Agreement by an LLM judge (EVL-5): are two outputs for the same request equivalent?

Exact text matching (`noise_floor.same_output`) only suits structured output: two good PR
reviews never match word for word, so the incumbent "agrees with itself" 0% of the time and the
noise floor says nothing. This judge reads the request and two outputs and says whether they are
equivalent, or which is better.

* Both orders: each pair is asked twice, (A, B) and (B, A), because judges favour a position.
  When the two answers agree, that is the verdict; when they don't, it counts as a tie.
* Agreement means equivalent, and a tie counts as equivalent (the judge couldn't tell them
  apart once the order was swapped). A consistent preference either way is a disagreement, so
  the noise floor and a candidate's agreement measure the same thing.
* Shortcuts, which cost nothing: identical outputs (`same_output`) are equivalent without
  asking, and a failed call agrees with nothing, as with `same_output`.
* The judge is the correctness judge's model (EVL-9, same provider and model) with its own
  prompt, versioned as `PROMPT_VERSION` and saved in the report.

The rest of the evaluation compares synchronously (`noise_floor.Comparator`), so the judging
happens first: `judge_pairs` decides every pair the noise floor or a batch of a candidate will
look at, and `comparator` then reads those decisions.

Open decisions:
    * "equivalent only", or "equivalent or better": a candidate consistently better than the
      incumbent counts as disagreeing here (EVL-1 and EVL-6 share this question)
    * a judge call that fails or can't be read leaves the pair "not equivalent", which lowers
      both the noise floor and the candidate's agreement
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field

from migration_eval.correctness import JUDGE_MAX_OUTPUT_TOKENS, find_json, judge_temperature, render_output, render_request, unreadable

MAX_JUDGE_FAILURE_RATE = 0.5  # above this share of failed judgments the noise floor isn't measured
from migration_eval.models.record import ModelRequest
from migration_eval.noise_floor import same_output
from migration_eval.replay import CompleteFn, ReplayResult, call_with_retry

PROMPT_VERSION = "equivalence-v1"
JUDGE_CONCURRENCY = 4
VERDICTS = ("equivalent", "first", "second")

SYSTEM_PROMPT = """You compare two outputs that AI models gave for the same request.

You see the request (its messages, any tool results and tool definitions) and two outputs.
Decide whether they are equivalent: would the person who sent the request get the same thing
from either one? The wording, order and length can differ. What matters is the substance: the
same answer, the same findings, the same actions (tool calls) and no material error in one that
the other doesn't have.

- "equivalent": either output would do; neither is materially better.
- "first": the first output is materially better.
- "second": the second output is materially better.

Reply with one JSON object and nothing else:
{"verdict": "equivalent" | "first" | "second", "reason": "<one line>"}"""

RUBRIC_PROMPT = """

This component has its own rubric for what matters in an output. Use it to decide:
{rubric}"""


def equivalence_request(
    request: ModelRequest, first: ReplayResult, second: ReplayResult, rubric: str | None, provider: str
) -> ModelRequest:
    system = SYSTEM_PROMPT + (RUBRIC_PROMPT.format(rubric=rubric.strip()) if rubric and rubric.strip() else "")
    user = (
        f"<request>\n{render_request(request)}\n</request>\n\n"
        f"<first_output>\n{render_output(first)}\n</first_output>\n\n<second_output>\n{render_output(second)}\n</second_output>"
    )
    return ModelRequest.model_validate({
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "parameters": {"max_output_tokens": JUDGE_MAX_OUTPUT_TOKENS, "temperature": judge_temperature(provider)},
    })  # fmt: skip


def parse_verdict(text: str | None) -> str | None:
    data = find_json(text, "verdict", VERDICTS)
    return data["verdict"] if data is not None else None


def combine(forward: str | None, backward: str | None) -> tuple[bool, str]:
    """Both orders' verdicts -> (equivalent?, how it was decided). `backward` was asked with the
    outputs swapped, so its "first" means the forward order's "second"."""
    if forward is None or backward is None:
        return False, "judge failed"
    unswapped = {"first": "second", "second": "first"}.get(backward, backward)
    if forward != unswapped:
        return True, "tie"  # the orders disagree: position, not substance, decided it
    return forward == "equivalent", forward


@dataclass
class EquivalenceJudge:
    """Decides pairs of outputs with `complete` (the judge's model), and remembers each decision."""

    complete: CompleteFn
    model: str
    provider: str
    rubric: str | None = None
    concurrency: int = JUDGE_CONCURRENCY
    # (id(a), id(b)) -> (equivalent?, how, id of the output asked first): "first"/"second" are relative to it
    decided: dict[tuple[int, int], tuple[bool, str, int]] = field(default_factory=dict)
    failures: dict[str, int] = field(default_factory=dict)  # why judge calls failed, for the report and the log
    _gate: asyncio.Semaphore | None = field(default=None, repr=False)

    async def _ask(self, request: ModelRequest, first: ReplayResult, second: ReplayResult) -> str | None:
        assert self._gate is not None
        async with self._gate:
            reply = await call_with_retry(self.complete, self.provider, self.model, equivalence_request(request, first, second, self.rubric, self.provider))
        verdict = None if reply.error is not None else parse_verdict(reply.text)
        if verdict is None:  # the reason without the reply itself, which can quote the request
            why = f"the judge call failed: {reply.error}"[:200] if reply.error is not None else unreadable(reply.text).split(":")[0]
            self.failures[why] = self.failures.get(why, 0) + 1
        return verdict

    async def decide(self, request: ModelRequest, a: ReplayResult, b: ReplayResult) -> tuple[bool, str]:
        if a.error is not None or b.error is not None:
            return False, "a call failed"
        if same_output(a, b):
            return True, "same output"
        forward, backward = await asyncio.gather(self._ask(request, a, b), self._ask(request, b, a))
        return combine(forward, backward)

    async def judge_pairs(self, pairs: list[tuple[ModelRequest, ReplayResult, ReplayResult]], on_done: Callable[[], None] | None = None) -> None:
        """Decide every pair not decided yet, a few judge calls at a time."""
        if self._gate is None:
            self._gate = asyncio.Semaphore(self.concurrency)

        async def one(request: ModelRequest, a: ReplayResult, b: ReplayResult) -> None:
            if self._key(a, b) not in self.decided:
                equivalent, how = await self.decide(request, a, b)
                self.decided[self._key(a, b)] = (equivalent, how, id(a))
            if on_done is not None:
                on_done()

        await asyncio.gather(*(one(r, a, b) for r, a, b in pairs))

    @staticmethod
    def _key(a: ReplayResult, b: ReplayResult) -> tuple[int, int]:
        return (id(a), id(b)) if id(a) <= id(b) else (id(b), id(a))  # the decision doesn't depend on the order asked

    def comparator(self, a: ReplayResult, b: ReplayResult) -> bool:
        """The decided answer for this pair (`noise_floor.Comparator`); exact match if it was never judged."""
        decision = self.decided.get(self._key(a, b))
        return decision[0] if decision is not None else same_output(a, b)

    def counts(self, pairs: list[tuple[ReplayResult, ReplayResult]], better: tuple[str, str] = ("first better", "second better")) -> dict[str, int]:
        """How the given (a, b) pairs were decided: "same output", "equivalent", "tie", "a call failed",
        "judge failed", or a preference, named by `better` (a's name, b's name) whichever order was asked."""
        tally: dict[str, int] = {}
        for a, b in pairs:
            _, how, asked_first = self.decided.get(self._key(a, b), (False, "not judged", id(a)))
            if how in ("first", "second"):
                a_won = (how == "first") == (asked_first == id(a))
                how = better[0] if a_won else better[1]
            tally[how] = tally.get(how, 0) + 1
        return tally
