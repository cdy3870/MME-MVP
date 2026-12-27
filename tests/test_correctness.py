"""EVL-9: the correctness judge, on its own and inside a run."""

from __future__ import annotations

import asyncio
import json

import pytest

from migration_eval.correctness import (
    JUDGE_MODEL,
    PROMPT_VERSION,
    CorrectnessJudge,
    Label,
    judge_request,
    parse_reply,
)
from migration_eval.models.record import ModelRequest
from migration_eval.replay import RateLimited, ReplayResult
from migration_eval.run import RunError, run_evaluation

# tests/ has no __init__.py files, so pytest puts this directory on sys.path (prepend mode).
from test_run import NOW, catalog_path, config, factory, records  # noqa: F401 - catalog_path is a fixture


def out(text=None, error=None, tool_calls=None) -> ReplayResult:
    return ReplayResult(text, tool_calls, 10, 5, 1.0, error)


REQUEST = ModelRequest.model_validate({
    "messages": [
        {"role": "system", "content": "You review pull requests."},
        {"role": "user", "content": "Review this diff: - a\n+ b"},
        {"role": "assistant", "content": [{"type": "tool_call", "id": "t1", "name": "read_file", "arguments": {"path": "x.py"}}]},
        {"role": "tool", "content": [{"type": "tool_result", "tool_call_id": "t1", "content": "def f(): pass"}]},
    ],
    "tools": [{"name": "read_file", "description": "Read a file"}],
})  # fmt: skip


def test_the_judge_sees_the_request_and_one_output_and_the_rubric():
    asked = judge_request(REQUEST, out("Looks fine.", tool_calls=[{"name": "approve", "arguments": {}}]), rubric="Label each finding valid, nitpick or wrong.")
    system, user = asked.messages[0].content, asked.messages[1].content
    assert asked.messages[0].role == "system" and "correct" in system and "valid, nitpick or wrong" in system and '"findings"' in system
    for seen in ("[system]\nYou review pull requests.", "Review this diff", "[tool call read_file", "[tool result for t1]\ndef f(): pass", "- read_file: Read a file"):
        assert seen in user
    assert "<output>\nLooks fine.\n[tool call approve: {}]\n</output>" in user
    assert asked.parameters.max_output_tokens and asked.parameters.temperature is None  # Anthropic rejects temperature
    assert '"findings"' not in judge_request(REQUEST, out("x")).messages[0].content  # no rubric, no findings


def test_a_judge_on_another_provider_runs_at_temperature_zero():
    from migration_eval.correctness import default_judge_model, judge_info

    assert judge_request(REQUEST, out("x"), provider="openrouter").parameters.temperature == 0.0
    assert judge_request(REQUEST, out("x")).parameters.temperature is None  # Anthropic rejects temperature
    assert default_judge_model("anthropic") == JUDGE_MODEL and default_judge_model("openrouter") is None
    info = judge_info("qwen/qwen3-235b-a22b", None, "openrouter", metered=False)
    assert (info["provider"], info["temperature"], info["metered"]) == ("openrouter", 0.0, False)


def test_replies_are_read_and_unreadable_ones_have_no_label():
    assert parse_reply('{"label": "correct", "reason": "Right."}') == Label("correct", "Right.")
    fenced = parse_reply('```json\n{"label": "partly_correct", "reason": "One miss.", "findings": [{"finding": "null check", "label": "valid"}]}\n```')
    assert fenced.label == "partly_correct" and fenced.findings == ({"finding": "null check", "label": "valid"},)
    assert parse_reply("I think it's fine").label is None and parse_reply('{"label": "great"}').label is None
    # A reasoning model's thinking first, braces and all, then its answer.
    thought = parse_reply('<think>It says {"label": "wrong"}? No: {x}.</think>\n{"label": "partly_correct", "reason": "misses one"}')
    assert thought == Label("partly_correct", "misses one")
    assert "could not be read" in (r := parse_reply("I think it's fine").reason) and "I think it's fine" in r  # what it said, to see why
    assert parse_reply("").reason.startswith("the judge's reply was empty")


def test_failed_calls_are_wrong_and_calls_never_made_are_unjudged():
    async def judge_says(provider, model, request):
        assert (provider, model) == ("anthropic", JUDGE_MODEL)
        return out('{"label": "wrong", "reason": "Misses the bug."}')

    async def judge_fails(provider, model, request):
        return out(error="HTTP 500: overloaded")

    judge = CorrectnessJudge(judge_says)
    assert asyncio.run(judge.label(REQUEST, out("ok"))) == Label("wrong", "Misses the bug.")
    assert asyncio.run(judge.label(REQUEST, out(error="HTTP 400: bad request"))) == Label("wrong", "the call failed: HTTP 400: bad request")
    assert asyncio.run(judge.label(REQUEST, out(error="spending cap reached"))).label is None
    failed = asyncio.run(CorrectnessJudge(judge_fails).label(REQUEST, out("ok")))
    assert failed.label is None and "the judge call failed" in failed.reason


def test_a_rate_limited_judge_is_retried_and_labels_keep_their_order():
    calls = []

    async def judge(provider, model, request):
        calls.append(1)
        if len(calls) == 1:
            raise RateLimited(0.0)
        text = request.messages[1].content
        return out(json.dumps({"label": "correct" if "good" in text else "wrong", "reason": "r"}))

    recs = records(3)
    labels = asyncio.run(CorrectnessJudge(judge).label_all(recs, [out("good"), out("bad"), out("good")]))
    assert [l.label for l in labels] == ["correct", "wrong", "correct"] and len(calls) == 4


def correct_unless_bad(provider, model, request):
    """A fake judge: an answer like the incumbent's is correct; bad-model's "something else" is wrong."""

    async def call():
        text = request.messages[1].content
        return ReplayResult(json.dumps({"label": "wrong" if "something else" in text else "correct", "reason": "said so"}), None, 1000, 50, 1.0, None)

    return call()


def test_a_run_with_a_judge_reports_correctness_beside_agreement(catalog_path):  # noqa: F811
    stages, sunk = [], {}
    cfg = config(cost_cap_usd=5.0, judge_model="judge-model", judge_rubric="Label each finding.")
    report = asyncio.run(run_evaluation(
        records(120), catalog_path, cfg, factory(), on_stage=stages.append, now=lambda: NOW,
        judge_complete=correct_unless_bad, on_labels=lambda p, m, labels: sunk.update({f"{p}/{m}": labels}),
    ))  # fmt: skip
    assert "correctness baseline" in stages and "correctness openai/good-model" in stages
    assert report.judge.model == "judge-model" and report.judge.prompt_version == PROMPT_VERSION and report.judge.rubric == "Label each finding."
    assert report.incumbent.correctness.rate == 1.0 and report.incumbent.correctness.n == len(sunk["openai/gpt-4o"])
    models = {c.model: c for c in report.candidates}
    assert models["good-model"].correctness.correct == models["good-model"].requests_run
    assert models["bad-model"].correctness.wrong == len(sunk["openai/bad-model"]) and models["bad-model"].correctness.rate == 0.0
    # Each output's label, by request id, goes to the sink; the report has only the counts.
    request_id, label = sunk["openai/good-model"][0]
    assert request_id.startswith("r") and label.reason == "said so"
    assert "said so" not in json.dumps(report.model_dump(mode="json"))


def test_the_judges_calls_count_against_the_cap(catalog_path):  # noqa: F811
    from migration_eval.run import SpendMeter

    def spend(judge_model):
        meter, labelled = SpendMeter(100.0), []
        asyncio.run(run_evaluation(
            # Correctness only: the agreement judge (EVL-5) makes calls of its own (test_equivalence.py).
            records(120), catalog_path, config(cost_cap_usd=5.0, judge_model=judge_model, judge_agreement=False), factory(), now=lambda: NOW, meter=meter,
            judge_complete=correct_unless_bad, on_labels=lambda p, m, labels: labelled.extend(labels),
        ))  # fmt: skip
        return meter.spent_usd, len(labelled)

    # anthropic/other-model is in the test catalog at $3 in and $15 out per million; judge-model isn't.
    priced, judged = spend("other-model")
    unpriced, _ = spend("judge-model")
    per_call = (1000 * 3.0 + 50 * 15.0) / 1e6  # the fake judge reports 1,000 in and 50 out
    assert priced - unpriced == pytest.approx(judged * per_call)


def test_a_judge_without_a_way_to_call_it_is_a_run_error(catalog_path):  # noqa: F811
    with pytest.raises(RunError, match="correctness judge"):
        asyncio.run(run_evaluation(records(60), catalog_path, config(judge_model=JUDGE_MODEL), factory(), now=lambda: NOW))


def test_an_openrouter_judge_is_called_there_and_reported_as_not_metered(catalog_path):  # noqa: F811
    seen = []

    async def judge(provider, model, request):
        seen.append((provider, model, request.parameters.temperature))
        return ReplayResult('{"label": "correct", "reason": "ok"}', None, 100, 10, 1.0, None)

    cfg = config(cost_cap_usd=5.0, judge_model="qwen/qwen3-235b-a22b", judge_provider="openrouter")
    report = asyncio.run(run_evaluation(records(60), catalog_path, cfg, factory(), now=lambda: NOW, judge_complete=judge))
    assert set(seen) == {("openrouter", "qwen/qwen3-235b-a22b", 0.0)}
    assert (report.judge.provider, report.judge.temperature, report.judge.metered) == ("openrouter", 0.0, False)
