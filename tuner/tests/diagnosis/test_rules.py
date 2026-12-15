"""MME (MOD-137): rulebook format, conditions, symptoms and diagnosis."""

from __future__ import annotations

import optuna
import pytest

from auto_tune_vllm.diagnosis import conditions, load_rulebook, parse_diagnosis
from auto_tune_vllm.diagnosis.facts import FACTS
from auto_tune_vllm.diagnosis.planner import diagnose, diagnose_metrics
from auto_tune_vllm.diagnosis.rules import check_against_space, parse_rule, parse_rulebook
from auto_tune_vllm.diagnosis.symptoms import SYMPTOMS, read_symptoms, trial_symptoms
from auto_tune_vllm.reporting import decision_trail

# What the A6000 smoke run's baseline measured, roughly.
SMOKE_BASELINE = {
    "vllm_kv_cache_usage_perc_max": 0.08,
    "vllm_num_preemptions_total_max": 0.0,
    "vllm_num_requests_waiting_max": 0.0,
    "vllm_num_requests_running_max": 64.0,
    "output_tokens_per_second_mean": 2044.0,
    "time_to_first_token_ms_p95": 430.0,
    "inter_token_latency_ms_median": 30.8,
    "inter_token_latency_ms_p99": 40.0,
    "request_latency_p95": 8.13,
    "gpu_util_mean": 81.0,
    "gpu_throttle_fraction": 0.0,
}


def _fired(diagnoses):
    return sorted(d.rule.id for d in diagnoses if d.fired)


def test_default_rulebook_loads_and_is_valid():
    book = load_rulebook()
    assert len(book.rules) >= 5
    assert book.get("kv-pressure").then == "change"
    assert book.get("kv-pressure").settings() == ["gpu_memory_utilization", "kv_cache_dtype", "max_model_len"]
    for rule in book:
        assert all(name in SYMPTOMS or name in FACTS for name in rule.symptoms_used())


@pytest.mark.parametrize(
    "expression, values, expected",
    [
        ("preemptions > 0 or kv_cache_max >= 0.9", {"preemptions": 0, "kv_cache_max": 0.95}, True),
        ("preemptions > 0 or kv_cache_max >= 0.9", {"preemptions": 0, "kv_cache_max": 0.5}, False),
        ("itl_p99_ms > 3 * itl_p50_ms", {"itl_p99_ms": 100, "itl_p50_ms": 30}, True),
        ("0.4 < kv_cache_max < 0.7", {"kv_cache_max": 0.5}, True),
        ("not waiting_max", {"waiting_max": 0}, True),
    ],
)
def test_conditions(expression, values, expected):
    assert conditions.evaluate(expression, values) is expected


def test_or_short_circuits_past_a_missing_symptom():
    assert conditions.evaluate("preemptions > 0 or kv_cache_max > 0.9", {"preemptions": 3}) is True
    with pytest.raises(conditions.MissingSymptom):
        conditions.evaluate("preemptions > 0 and kv_cache_max > 0.9", {"preemptions": 3})


@pytest.mark.parametrize("bad", ["__import__('os')", "x.y > 1", "a[0] > 1", "'s' == 's'", "True", "lambda: 1"])
def test_conditions_reject_anything_but_arithmetic_and_comparisons(bad):
    with pytest.raises(ValueError):
        conditions.parse(bad)


def test_symptoms_from_metrics_and_histograms():
    metrics = {
        **SMOKE_BASELINE,
        "vllm_prefix_cache_hits_total_max": 30.0,
        "vllm_prefix_cache_queries_total_max": 120.0,
        "vllm_request_queue_time_seconds_sum_max": 12.0,
        "vllm_request_queue_time_seconds_count_max": 400.0,
        "vllm_request_prefill_time_seconds_sum_max": 8.0,
        "vllm_request_prefill_time_seconds_count_max": 0.0,  # no requests: no mean
    }
    s = read_symptoms(metrics, {"quality_token_agreement": 0.54})
    assert s["prefix_hit_rate"] == 0.25
    assert s["queue_time_mean_s"] == pytest.approx(0.03)
    assert "prefill_time_mean_s" not in s and "decode_time_mean_s" not in s
    assert s["agreement"] == 0.54 and s["throughput_tok_s"] == 2044.0


def test_smoke_baseline_diagnosis():
    """Under the smoke run's light load, the memory budget is flagged as irrelevant and
    nothing asks for a change."""
    fired = _fired(diagnose_metrics(load_rulebook(), SMOKE_BASELINE))
    assert fired == ["memory-budget-irrelevant"]


def test_kv_pressure_and_queue():
    book = load_rulebook()
    pressured = {**SMOKE_BASELINE, "vllm_kv_cache_usage_perc_max": 0.97, "vllm_num_preemptions_total_max": 12}
    assert "kv-pressure" in _fired(diagnose_metrics(book, pressured))
    queued = {**SMOKE_BASELINE, "vllm_kv_cache_usage_perc_max": 0.5, "vllm_num_requests_waiting_max": 20}
    assert _fired(diagnose_metrics(book, queued)) == ["queue-with-room"]


def test_unmeasured_symptom_is_unknown_not_false():
    results = {d.rule.id: d for d in diagnose(load_rulebook(), {"kv_cache_max": 0.2})}
    unknown = results["answers-changed"]
    assert unknown.fired is None and unknown.missing == "agreement"


@pytest.mark.parametrize(
    "raw, message",
    [
        ({"id": "x", "when": "nope > 1", "then": "finding"}, "unknown names"),
        ({"id": "x", "when": "new_value > 1", "then": "finding"}, "only in 'if' and 'gain'"),
        ({"id": "x", "when": "preemptions > 0", "then": "change",
          "try": [{"setting": "max_num_seqs", "action": "raise", "if": "bogus > 1"}],
          "expect": [{"symptom": "preemptions", "goes": "zero"}]}, "unknown names"),
        ({"id": "x", "when": "preemptions > 0", "then": "change",
          "try": [{"setting": "max_num_seqs", "action": "raise", "steps": 0}],
          "expect": [{"symptom": "preemptions", "goes": "zero"}]}, "steps"),
        ({"id": "x", "when": "preemptions > 0", "then": "change",
          "try": [{"setting": "max_num_seqs", "action": "raise"}],
          "expect": [{"symptom": "gpu_memory_gib", "goes": "up"}]}, "measured symptoms"),
        ({"id": "x", "when": "preemptions > 0", "then": "change"}, "needs at least one"),
        ({"id": "x", "when": "preemptions > 0", "then": "change",
          "try": [{"setting": "max_num_seqs", "action": "raise"}]}, "needs an 'expect'"),
        ({"id": "x", "when": "preemptions > 0", "then": "change",
          "try": [{"setting": "kv_cache_dtype", "action": "set"}],
          "expect": [{"symptom": "preemptions", "goes": "zero"}]}, "needs 'to'"),
        ({"id": "x", "when": "preemptions > 0", "then": "maybe"}, "'then' must be"),
        ({"id": "x", "when": "preemptions > 0", "then": "finding", "extra": 1}, "unknown keys"),
    ],
)
def test_bad_rules_are_rejected_with_the_reason(raw, message):
    with pytest.raises(ValueError, match=message):
        parse_rule(raw)


def test_duplicate_ids_rejected():
    rule = {"id": "a", "when": "preemptions > 0", "then": "finding"}
    with pytest.raises(ValueError, match="duplicate"):
        parse_rulebook({"rules": [rule, rule]})


def test_settings_outside_the_search_space_are_reported():
    missing = check_against_space(load_rulebook(), ["max_num_seqs", "gpu_memory_utilization"])
    assert "kv_cache_dtype" in missing and "max_num_seqs" not in missing


def test_diagnosis_config(tmp_path):
    assert parse_diagnosis(None).enabled is False
    config = parse_diagnosis({"enabled": True, "max_rule_trials": 10})
    assert config.loaded is not None and config.max_rule_trials == 10
    bad = tmp_path / "rules.yaml"
    bad.write_text("rules:\n  - {id: x, when: 'nope > 1', then: finding}\n")
    with pytest.raises(ValueError, match="unknown names"):
        parse_diagnosis({"enabled": True, "rulebook": str(bad)})
    with pytest.raises(ValueError):
        parse_diagnosis({"enabled": True, "budget": 3})


def test_trail_and_scorecard_from_user_attrs():
    study = optuna.create_study(direction="maximize")
    for number, (rule, kept) in enumerate([("kv-pressure", True), ("kv-pressure", False), ("queue-with-room", None)]):
        t = study.ask()
        t.set_user_attr("metrics", SMOKE_BASELINE)
        t.set_user_attr("rule", rule)
        t.set_user_attr("rule_change", "raise gpu_memory_utilization")
        t.set_user_attr("rule_parent", 0)
        if kept is not None:
            t.set_user_attr("rule_verdict", {"kept": kept, "reasons": []})
            study.tell(t, 1.0)
    rows = decision_trail.trail(study)
    assert [r.kept for r in rows] == [True, False, None]
    assert decision_trail.scorecard(rows)["kv-pressure"] == {"trials": 2, "kept": 1, "reverted": 1, "not_judged": 0}
    assert trial_symptoms(study.trials[0])["kv_cache_max"] == 0.08
