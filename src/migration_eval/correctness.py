"""Correctness (EVL-9): an LLM judge labels each replayed output correct, partly correct or wrong.

Agreement (EVL-5, EVL-6) says whether a candidate answers like the incumbent. This says whether an
answer is right for its request, the incumbent's included, so a candidate that agrees well but is
right less often, or one that words things differently but is just as right, shows in the report.

For each replayed request, for the incumbent (its first replay) and every candidate:

* the judge sees the original request (messages, tool results, tools) and ONE output. It never
  sees another model's output.
* it answers with JSON: a label, a one-line reason and, when the component's rubric asks for it,
  a label per finding (a code reviewer: valid, nitpick or wrong).

By default the judge is Claude (`JUDGE_PROVIDER`, `JUDGE_MODEL`), called through the Anthropic
API with the ANTHROPIC_API_KEY in the environment, through the same request builder as the
replays (`request_builders.make_complete`). It can be any provider with a builder instead, such
as OpenRouter (OPENROUTER_API_KEY) for a judge outside the candidates' model family; another
provider has no default model, so one must be named. The provider, model and prompt version are
saved with every report. Temperature: 0, except on Anthropic, whose API rejects `temperature`
for current models (see request_builders.py), so a Claude judge runs at the model's own sampling.

Labels:
* a call that failed at the provider is "wrong": it gave the user nothing (as agreement counts a
  failure as a disagreement)
* a call the run itself did not make (the spending cap, a stop request) has no label
* a judge call that fails or answers something unreadable has no label, with the reason

Open decisions:
    * "partly correct" counts as not correct in the rate; its count is reported beside it
    * the judge sees only the first of the incumbent's three replays
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from migration_eval.models import CallRecord
from migration_eval.models.record import ModelRequest
from migration_eval.replay import CompleteFn, ReplayResult, call_with_retry

JUDGE_PROVIDER = "anthropic"
JUDGE_MODEL = "claude-opus-5-5"
PROMPT_VERSION = "correctness-v1"
JUDGE_MAX_OUTPUT_TOKENS = 4096  # room for a reasoning model to think before its JSON
REPLY_SHOWN_CHARS = 200  # how much of an unreadable reply a label keeps, to see what the judge sent
JUDGE_CONCURRENCY = 4
LABELS = ("correct", "partly_correct", "wrong")
NOT_MADE = ("spending cap reached", "run stopped")  # errors the run gives calls it did not send

SYSTEM_PROMPT = """You check whether one output of an AI model is correct for the request it was given.

You see the request (its messages, any tool results and tool definitions) and one output. You do
not see any other model's output, and you should not guess what another model would have said.

Label the output:
- "correct": it does what the request asks, and nothing in it is materially wrong.
- "partly_correct": it is useful, but has a material error or leaves out something the request needs.
- "wrong": it does not do what the request asks, is materially wrong, or is unusable.

Judge correctness for this request only: not style, length or tone, unless the request asks for them.

Reply with one JSON object and nothing else:
{"label": "correct" | "partly_correct" | "wrong", "reason": "<one line>"}"""

RUBRIC_PROMPT = """

This component has its own rubric. Apply it as well:
{rubric}

When the rubric labels individual findings, add them to the JSON object as
"findings": [{{"finding": "<a few words>", "label": "<the rubric's label>"}}]."""


@dataclass(frozen=True)
class Label:
    """The judge's label for one output. `label` is None when the output was not judged."""

    label: str | None
    reason: str
    findings: tuple[dict[str, str], ...] = ()


def _part(part: Any) -> str:
    p = part.root if hasattr(part, "root") else part
    kind = getattr(p, "type", None)
    if kind == "text":
        return p.text
    if kind == "tool_call":
        return f"[tool call {p.name}: {json.dumps(p.arguments) if p.arguments is not None else p.arguments_raw}]"
    if kind == "tool_result":
        return f"[tool result for {p.tool_call_id}{' (error)' if p.is_error else ''}]\n{p.content}"
    return f"[{kind or 'content'} not shown]"


def render_request(request: ModelRequest) -> str:
    """The request as plain text: each message under its role, then the tools it offered."""
    blocks = []
    for message in request.messages or []:
        content = message.content if isinstance(message.content, str) else "\n".join(_part(p) for p in message.content)
        blocks.append(f"[{message.role}]\n{content}")
    if request.tools:
        tools = "\n".join(f"- {t.name}: {t.description or ''} {json.dumps(t.input_schema) if t.input_schema else ''}".rstrip() for t in request.tools)
        blocks.append(f"[tools offered]\n{tools}")
    return "\n\n".join(blocks)


def render_output(output: ReplayResult) -> str:
    parts = [output.text] if output.text else []
    for call in output.tool_calls or []:
        parts.append(f"[tool call {call.get('name')}: {json.dumps(call.get('arguments'))}]")
    return "\n".join(parts) or "[empty output]"


def judge_temperature(provider: str) -> float | None:
    """0 where the provider accepts it; None (the model's own) on Anthropic, which rejects it."""
    return None if provider == "anthropic" else 0.0


def default_judge_model(provider: str) -> str | None:
    """The pinned judge for the provider, or None when the user must name one."""
    return JUDGE_MODEL if provider == JUDGE_PROVIDER else None


def judge_request(request: ModelRequest, output: ReplayResult, rubric: str | None = None, provider: str = JUDGE_PROVIDER) -> ModelRequest:
    """The judge's own request: the instructions, then the request and the output to label."""
    system = SYSTEM_PROMPT + (RUBRIC_PROMPT.format(rubric=rubric.strip()) if rubric and rubric.strip() else "")
    user = f"<request>\n{render_request(request)}\n</request>\n\n<output>\n{render_output(output)}\n</output>"
    return ModelRequest.model_validate({
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "parameters": {"max_output_tokens": JUDGE_MAX_OUTPUT_TOKENS, "temperature": judge_temperature(provider)},
    })  # fmt: skip


def without_thinking(text: str | None) -> str:
    """The reply without a reasoning model's `<think>...</think>` (or an unfinished `<think>...`)."""
    return re.sub(r"<think>.*?(</think>|$)", "", text or "", flags=re.DOTALL)


def find_json(text: str | None, key: str, allowed: tuple[str, ...]) -> dict[str, Any] | None:
    """The last JSON object in `text` whose `key` is one of `allowed` (so a finding's own "label"
    inside the answer isn't mistaken for it). Tolerates what models put around it: a code fence,
    a sentence, or reasoning (`<think>...</think>`, which may itself contain braces)."""
    text = without_thinking(text)
    decoder, found = json.JSONDecoder(), None
    for start in (i for i, ch in enumerate(text) if ch == "{"):
        try:
            value, _ = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and value.get(key) in allowed:
            found = value
    return found


def unreadable(text: str | None) -> str:
    """Why a reply couldn't be used, with its start, so a judge that answers oddly can be seen."""
    if not without_thinking(text).strip():
        return "the judge's reply was empty (a reasoning model may have used its whole reply on thinking)"
    shown = " ".join(text.split())[:REPLY_SHOWN_CHARS]
    return f"the judge's reply could not be read: {shown!r}"


def parse_reply(text: str | None) -> Label:
    """The judge's JSON reply as a Label; one that can't be read has no label, saying why."""
    data = find_json(text, "label", LABELS)
    if data is None:
        return Label(None, unreadable(text))
    findings = tuple(
        {"finding": str(f.get("finding", "")), "label": str(f.get("label", ""))}
        for f in data.get("findings") or [] if isinstance(f, dict)
    )  # fmt: skip
    return Label(data["label"], str(data.get("reason") or "").strip() or "no reason given", findings)


@dataclass
class CorrectnessJudge:
    """Labels outputs with `complete` (the judge's model, usually metered by the run)."""

    complete: CompleteFn
    model: str = JUDGE_MODEL
    provider: str = JUDGE_PROVIDER
    rubric: str | None = None
    concurrency: int = JUDGE_CONCURRENCY
    _gate: asyncio.Semaphore | None = field(default=None, repr=False)

    async def label(self, request: ModelRequest, output: ReplayResult) -> Label:
        if output.error is not None:
            if output.error in NOT_MADE:
                return Label(None, f"not judged: {output.error}")
            return Label("wrong", f"the call failed: {output.error}")
        reply = await call_with_retry(self.complete, self.provider, self.model, judge_request(request, output, self.rubric, self.provider))
        if reply.error is not None:
            return Label(None, f"the judge call failed: {reply.error}")
        return parse_reply(reply.text)

    async def label_all(
        self, records: list[CallRecord], outputs: list[ReplayResult], on_done: Callable[[], None] | None = None
    ) -> list[Label]:
        """One label per output, in order, a few judge calls at a time."""
        if self._gate is None:
            self._gate = asyncio.Semaphore(self.concurrency)
        gate = self._gate

        async def one(record: CallRecord, output: ReplayResult) -> Label:
            async with gate:
                label = await self.label(record.request, output)
            if on_done is not None:
                on_done()
            return label

        return list(await asyncio.gather(*(one(r, o) for r, o in zip(records, outputs))))


def judge_info(model: str, rubric: str | None, provider: str = JUDGE_PROVIDER, metered: bool = True) -> dict[str, Any]:
    """What the report saves about the judge, so a score can be traced and re-run."""
    return {
        "provider": provider, "model": model, "prompt_version": PROMPT_VERSION,
        "rubric": rubric.strip() if rubric and rubric.strip() else None,
        "temperature": judge_temperature(provider), "metered": metered,
    }  # fmt: skip


def label_rows(
    provider: str, model: str, labels: list[tuple[str, Label]], judge_model: str, judge_provider: str = JUDGE_PROVIDER
) -> list[dict[str, Any]]:
    """One JSON-ready row per label: which output, its label, and the judge that gave it."""
    return [
        {
            "provider": provider, "model": model, "request_id": request_id, "label": label.label, "reason": label.reason,
            "findings": list(label.findings), "judge_provider": judge_provider, "judge_model": judge_model,
            "prompt_version": PROMPT_VERSION,
        }
        for request_id, label in labels
    ]  # fmt: skip


def write_labels(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write the labels as JSON lines, readable by the owner only: their reasons can quote the
    partner's requests, so they are kept like the records, not like the report."""
    text = "".join(json.dumps(row) + "\n" for row in rows)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        os.fchmod(handle.fileno(), 0o600)  # the mode above only applies when the file is new
        handle.write(text)
