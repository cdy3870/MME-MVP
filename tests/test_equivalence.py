"""EVL-5: agreement decided by an LLM judge, asked in both orders, a disagreement between orders a tie."""

from __future__ import annotations

import asyncio
import json

import pytest

from migration_eval.equivalence import PROMPT_VERSION, EquivalenceJudge, combine, equivalence_request, parse_verdict
from migration_eval.replay import ReplayResult
from migration_eval.run import run_evaluation

# tests/ has no __init__.py files, so pytest puts this directory on sys.path (prepend mode).
from test_correctness import REQUEST, out
from test_run import NOW, catalog_path, config, factory, records  # noqa: F401 - catalog_path is a fixture


@pytest.mark.parametrize(
    "forward, backward, expected",
    [
        ("equivalent", "equivalent", (True, "equivalent")),
        ("first", "second", (False, "first")),  # the same output won in both orders: a real preference
        ("first", "first", (True, "tie")),  # each order preferred whichever came first: position, not substance
        ("equivalent", "second", (True, "tie")),
        (None, "equivalent", (False, "judge failed")),
    ],
)
def test_both_orders_combine_and_a_disagreement_is_a_tie(forward, backward, expected):
    assert combine(forward, backward) == expected


def test_the_judge_sees_the_request_both_outputs_and_the_rubric():
    asked = equivalence_request(REQUEST, out("Approve."), out("Request changes: null check."), "Findings matter, not tone.", "openrouter")
    system, user = asked.messages[0].content, asked.messages[1].content
    assert '"verdict"' in system and "Findings matter, not tone." in system
    assert "<first_output>\nApprove.\n</first_output>" in user and "<second_output>\nRequest changes: null check.\n</second_output>" in user
    assert "Review this diff" in user and asked.parameters.temperature == 0.0
    assert parse_verdict('```json\n{"verdict": "second", "reason": "catches the bug"}\n```') == "second"
    assert parse_verdict('{"verdict": "both"}') is None


def test_identical_or_failed_outputs_need_no_judge_and_others_are_asked_both_ways():
    asked = []

    async def judge(provider, model, request):
        first = request.messages[1].content.split("<first_output>\n")[1].split("\n</first_output>")[0]
        asked.append(first)
        return out(json.dumps({"verdict": "equivalent", "reason": "same findings"}))

    j = EquivalenceJudge(judge, model="qwen/qwen3-235b-a22b", provider="openrouter")
    same, failed, worded = (out("LGTM"), out("LGTM ")), (out("LGTM"), out(error="HTTP 500")), (out("LGTM"), out("Looks good to me"))
    asyncio.run(j.judge_pairs([(REQUEST, *same), (REQUEST, *failed), (REQUEST, *worded)]))
    assert sorted(asked) == ["LGTM", "Looks good to me"]  # one call per order, for the reworded pair only
    assert j.comparator(*same) and not j.comparator(*failed) and j.comparator(*worded) and j.comparator(worded[1], worded[0])
    assert j.counts([same, failed, worded]) == {"same output": 1, "a call failed": 1, "equivalent": 1}


def test_a_preference_is_named_for_the_side_that_won_whichever_order_was_asked():
    async def prefers_the_fix(provider, model, request):
        first = request.messages[1].content.split("<first_output>\n")[1]
        return out(json.dumps({"verdict": "first" if first.startswith("Fix") else "second", "reason": "r"}))

    j = EquivalenceJudge(prefers_the_fix, model="m", provider="openrouter")
    candidate, current = out("Fix the null check."), out("LGTM")
    asyncio.run(j.judge_pairs([(REQUEST, current, candidate)]))  # asked with the current model first
    assert not j.comparator(candidate, current)
    assert j.counts([(candidate, current)], better=("candidate better", "current model better")) == {"candidate better": 1}


def reworded():
    """Replays that never repeat word for word, as free text doesn't: exact matching would score 0%."""
    asked: dict[str, int] = {}

    def answer(question: str) -> str:
        asked[question] = asked.get(question, 0) + 1  # each time this question is asked, other words
        return f"{['Sure.', 'OK.', 'Here you go.', 'Right.'][asked[question] % 4]} answer to {question}"

    return answer


def judge_by_substance(provider, model, request):
    """A fake judge model: answers to the question are equivalent; bad-model's "something else" is worse.
    It also answers the correctness prompt, since one model does both."""

    async def call():
        system, user = request.messages[0].content, request.messages[1].content
        if '"verdict"' not in system:
            return ReplayResult(json.dumps({"label": "correct", "reason": "ok"}), None, 100, 10, 1.0, None)
        first = user.split("<first_output>")[1].split("</first_output>")[0]
        second = user.split("<second_output>")[1].split("</second_output>")[0]
        good = ["answer to" in first, "answer to" in second]
        verdict = "equivalent" if good[0] == good[1] else ("first" if good[0] else "second")
        return ReplayResult(json.dumps({"verdict": verdict, "reason": "r"}), None, 300, 10, 1.0, None)

    return call()


def test_with_the_judge_reworded_answers_agree_and_the_noise_floor_means_something(catalog_path):  # noqa: F811
    stages: list[str] = []
    cfg = config(cost_cap_usd=5.0, judge_model="qwen/qwen3-235b-a22b", judge_provider="openrouter")
    report = asyncio.run(run_evaluation(
        records(120), catalog_path, cfg, factory(answer=reworded()), on_stage=stages.append, now=lambda: NOW, judge_complete=judge_by_substance,
    ))  # fmt: skip
    assert "agreement baseline" in stages
    assert report.noise_floor.value == 1.0 and report.noise_floor.comparisons["equivalent"] > 0
    models = {c.model: c for c in report.candidates}
    assert models["good-model"].agreement.rate == 1.0  # reworded, but the same answer
    assert models["bad-model"].agreement.rate == 0.0 and models["bad-model"].comparisons == {"current model better": 3 * models["bad-model"].requests_run}
    assert report.judge.agreement_prompt_version == PROMPT_VERSION

    exact = asyncio.run(run_evaluation(
        records(120), catalog_path, config(cost_cap_usd=5.0, judge_model="qwen/qwen3-235b-a22b", judge_provider="openrouter", judge_agreement=False),
        factory(answer=reworded()), now=lambda: NOW, judge_complete=judge_by_substance,
    ))  # fmt: skip
    assert exact.noise_floor.value == 0.0 and exact.noise_floor.comparisons is None  # what exact matching makes of free text
    assert exact.judge.agreement_prompt_version is None


def test_a_judge_that_always_prefers_the_first_output_only_produces_ties(catalog_path):  # noqa: F811
    async def position_biased(provider, model, request):
        if '"verdict"' in request.messages[0].content:
            return ReplayResult('{"verdict": "first", "reason": "r"}', None, 10, 5, 1.0, None)
        return ReplayResult('{"label": "correct", "reason": "ok"}', None, 10, 5, 1.0, None)

    cfg = config(cost_cap_usd=5.0, judge_model="m", judge_provider="openrouter")
    report = asyncio.run(run_evaluation(records(60), catalog_path, cfg, factory(answer=reworded()), now=lambda: NOW, judge_complete=position_biased))
    assert set(report.noise_floor.comparisons) == {"tie"}  # swapping the order flips its verdict, so every pair is a tie


def test_a_judge_that_mostly_fails_leaves_the_noise_floor_unmeasured_and_says_why(catalog_path):  # noqa: F811
    async def out_of_credits(provider, model, request):
        if '"verdict"' in request.messages[0].content:
            return ReplayResult(None, None, None, None, 1.0, "HTTP 402: This request would exceed your available credits")
        return ReplayResult("<think>Hmm.", None, 10, 5, 1.0, None)  # ran out of room while thinking

    cfg = config(cost_cap_usd=5.0, judge_model="m", judge_provider="openrouter")
    report = asyncio.run(run_evaluation(records(60), catalog_path, cfg, factory(answer=reworded()), now=lambda: NOW, judge_complete=out_of_credits))
    assert report.noise_floor.value is None  # not a 0% that looks like a measurement
    assert all(c.verdict.root == "insufficient_data" and "agreement judge's comparisons failed" in c.explanation for c in report.candidates)
    failures = {(e.where, e.message) for e in report.errors}
    assert ("agreement judge", "the judge call failed: HTTP 402: This request would exceed your available credits") in failures
    assert any(where == "correctness judge" and message.startswith("the judge's reply was empty") for where, message in failures)
    assert "Hmm" not in json.dumps(report.model_dump(mode="json"))  # the reply itself stays out of the report
