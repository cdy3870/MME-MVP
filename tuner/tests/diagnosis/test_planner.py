"""MME (MOD-137): facts, guards and gains, apply_change and propose."""

from __future__ import annotations

import json

import optuna
import pytest

from auto_tune_vllm.core.parameters import BooleanParameter, ListParameter, RangeParameter
from auto_tune_vllm.diagnosis import conditions, load_rulebook, parse_diagnosis
from auto_tune_vllm.diagnosis.facts import load_context, parse_context
from auto_tune_vllm.diagnosis.planner import FINDINGS, FROZEN, Planner, apply_change, noise_from_baselines
from auto_tune_vllm.diagnosis.rules import Change, parse_rulebook
from auto_tune_vllm.metrics_scraping.vllm_metrics import parse_info_labels

optuna.logging.set_verbosity(optuna.logging.WARNING)

SPACE = {
    "gpu_memory_utilization": RangeParameter(name="gpu_memory_utilization", min=0.85, max=0.95, step=0.01),
    "max_num_seqs": ListParameter(name="max_num_seqs", options=[32, 64, 128, 256]),
    "kv_cache_dtype": ListParameter(name="kv_cache_dtype", options=["auto", "fp8"]),
    "max_model_len": ListParameter(name="max_model_len", options=[4096, 8192, 40960]),
    "max_num_batched_tokens": ListParameter(name="max_num_batched_tokens", options=[2048, 4096, 8192, 16384]),
    "enable_prefix_caching": ListParameter(name="enable_prefix_caching", options=[None, False]),
}
START = {
    "gpu_memory_utilization": 0.9, "max_num_seqs": 64, "kv_cache_dtype": "auto",
    "max_model_len": 8192, "max_num_batched_tokens": 8192, "enable_prefix_caching": None,
}  # fmt: skip
# Qwen3-8B on an L40, Alpaca-like traffic.
FACTS = parse_context({"facts": {
    "gpu_memory_gib": 48, "gpu_count": 1, "compute_capability": 8.9,
    "kv_bytes_per_token": 147456, "longest_request_tokens": 1500,
    "prompt_tokens_p50": 60, "output_tokens_p50": 200, "peak_concurrency": 64,
}})  # fmt: skip
QUIET = {
    "vllm_kv_cache_usage_perc_max": 0.5, "vllm_num_preemptions_total_max": 0,
    "vllm_num_requests_waiting_max": 0, "vllm_num_requests_running_max": 64,
    "vllm_kv_cache_size_tokens": 150000, "output_tokens_per_second_mean": 2000.0,
    "inter_token_latency_ms_median": 30, "inter_token_latency_ms_p99": 40,
}  # fmt: skip


def _study(metrics, params=START, value=2000.0, attrs=None):
    """A study whose only full-params trial is a starting point with these measurements."""
    study = optuna.create_study(direction="maximize")
    study.enqueue_trial(params, user_attrs={"starting_point": "gpu15", **(attrs or {})})
    t = study.ask()
    for name, p in SPACE.items():
        t.suggest_categorical(name, p.options) if isinstance(p, ListParameter) else t.suggest_float(name, 0.85, 0.95, step=0.01)
    t.set_user_attr("metrics", metrics)
    study.tell(t, value)
    return study


def _planner(facts=FACTS, rulebook=None):
    return Planner(rulebook or load_rulebook(), SPACE, facts=facts)


# --- facts and expressions -------------------------------------------------------------------


def test_context_file_and_derived_facts(tmp_path):
    path = tmp_path / "context.json"
    path.write_text(json.dumps({"version": 1, "facts": {"kv_bytes_per_token": 147456, "prompt_tokens_p50": 60, "output_tokens_p50": 200}}))
    facts = load_context(path)
    assert facts["kv_tokens_per_gib"] == pytest.approx(1024**3 / 147456)
    assert facts["typical_seq_tokens"] == 260
    assert load_context(None) == {}
    with pytest.raises(ValueError, match="unknown fact"):
        parse_context({"facts": {"vram": 48}})
    with pytest.raises(ValueError, match="must be a number"):
        parse_context({"facts": {"gpu_count": "one"}})
    with pytest.raises(ValueError, match="unknown fact"):
        parse_context({"facts": {"typical_seq_tokens": 5}})  # derived: not given


def test_diagnosis_config_loads_the_context(tmp_path):
    path = tmp_path / "context.json"
    path.write_text(json.dumps({"facts": {"gpu_count": 2}}))
    assert parse_diagnosis({"enabled": True, "context": str(path)}).facts == {"gpu_count": 2.0}


def test_min_max_and_values():
    assert conditions.value("min(new_value - old_value, waiting_max) / max(running_max, 1)",
                            {"new_value": 128, "old_value": 64, "waiting_max": 20, "running_max": 64}) == pytest.approx(20 / 64)
    assert conditions.names("min(a, b) > c") == ["a", "b", "c"]
    for bad in ["abs(a)", "min()", "min(a, key=b)", "print(a)"]:
        with pytest.raises(ValueError):
            conditions.parse(bad)


def test_info_labels_from_vllm_cache_config():
    text = (
        "# HELP vllm:cache_config_info Information of the LLMEngine CacheConfig\n"
        "# TYPE vllm:cache_config_info gauge\n"
        'vllm:cache_config_info{block_size="16",kv_cache_size_tokens="153856",'
        'kv_cache_max_concurrency="37.5625",num_gpu_blocks="9616",num_cpu_blocks="None"} 1.0\n'
    )
    wanted = {"cache_config_info": ("kv_cache_size_tokens", "kv_cache_max_concurrency", "num_cpu_blocks")}
    assert parse_info_labels(text, wanted) == {"vllm_kv_cache_size_tokens": 153856.0, "vllm_kv_cache_max_concurrency": 37.5625}


# --- apply_change ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "change, current, expected",
    [
        (Change("gpu_memory_utilization", "raise"), 0.9, 0.91),
        (Change("gpu_memory_utilization", "raise", steps=2), 0.9, 0.92),
        (Change("gpu_memory_utilization", "raise", steps=10), 0.9, 0.95),  # clamped
        (Change("gpu_memory_utilization", "raise"), 0.95, None),  # at the end
        (Change("max_num_seqs", "raise"), 64, 128),
        (Change("max_num_seqs", "lower", steps=5), 128, 32),
        (Change("max_num_seqs", "lower"), 32, None),
        (Change("kv_cache_dtype", "set", to="fp8"), "auto", "fp8"),
        (Change("kv_cache_dtype", "set", to="fp8"), "fp8", None),  # already there
        (Change("kv_cache_dtype", "raise"), "auto", None),  # no order
        (Change("enable_prefix_caching", "lower"), None, None),  # vLLM's default: position unknown
    ],
)
def test_apply_change(change, current, expected):
    result = apply_change(change, current, SPACE[change.setting])
    assert result == (pytest.approx(expected) if isinstance(expected, float) else expected)


def test_apply_change_on_a_flag():
    flag = BooleanParameter(name="enforce_eager")
    assert apply_change(Change("enforce_eager", "set", to="true"), False, flag) is True
    assert apply_change(Change("enforce_eager", "raise"), False, flag) is None


# --- propose ---------------------------------------------------------------------------------


def test_light_traffic_proposes_nothing_and_freezes_the_memory_budget():
    """The smoke run's situation: a quiet KV cache. Nothing to change; the memory budget is
    frozen and the light traffic recorded as a finding."""
    study = _study({**QUIET, "vllm_kv_cache_usage_perc_max": 0.08, "gpu_util_mean": 30})
    assert _planner().propose(study) is None
    assert study.user_attrs[FROZEN] == {"gpu_memory_utilization": 0.9}
    assert [f["rule"] for f in study.user_attrs[FINDINGS]] == ["traffic-too-light"]


def test_kv_pressure_ranks_fp8_first_on_ada():
    study = _study({**QUIET, "vllm_kv_cache_usage_perc_max": 0.98, "vllm_num_preemptions_total_max": 40})
    proposal = _planner().propose(study)
    assert proposal.rule.id == "kv-pressure"
    assert proposal.change.describe() == "kv_cache_dtype = 'fp8'"  # gain 1.0 beats ~0.06 from memory
    assert proposal.params == {**START, "kv_cache_dtype": "fp8"}
    assert proposal.parent_trial == 0 and proposal.gain == 1.0
    assert proposal.user_attrs()["rule_parent"] == 0


def test_no_fp8_below_compute_capability_8_9():
    study = _study({**QUIET, "vllm_kv_cache_usage_perc_max": 0.98, "vllm_num_preemptions_total_max": 40})
    proposal = _planner(facts={**FACTS, "compute_capability": 8.6}).propose(study)
    assert proposal.change.describe() == "raise gpu_memory_utilization"
    assert proposal.params["gpu_memory_utilization"] == pytest.approx(0.92)
    # 0.02 x 48 GiB of extra KV cache over 150k tokens of capacity
    assert proposal.gain == pytest.approx(0.02 * 48 * FACTS["kv_tokens_per_gib"] / 150000)
    assert any("guard" in note and "fp8" in note for note in proposal.passed_over)


def test_guards_without_facts_skip_the_alternative():
    study = _study({**QUIET, "vllm_kv_cache_usage_perc_max": 0.98, "vllm_num_preemptions_total_max": 40})
    proposal = _planner(facts={}).propose(study)
    # fp8 needs compute_capability; the memory gain needs gpu_memory_gib: ranked after...
    assert proposal.change.describe() == "raise gpu_memory_utilization"
    assert proposal.gain is None
    assert any("compute_capability, which is unknown" in n for n in proposal.passed_over)


def test_context_window_never_below_the_longest_request():
    study = _study(
        {**QUIET, "vllm_kv_cache_usage_perc_max": 0.98, "vllm_num_preemptions_total_max": 40},
        params={**START, "gpu_memory_utilization": 0.95, "kv_cache_dtype": "fp8"},
    )
    facts = {**FACTS, "longest_request_tokens": 5000}
    assert _planner(facts=facts).propose(study) is None  # 8192 -> 4096 would reject requests
    proposal = _planner().propose(study)  # longest request 1500: 4096 is fine
    assert proposal.params["max_model_len"] == 4096


def test_queue_with_room_raises_max_num_seqs_while_the_cache_holds_it():
    queued = {**QUIET, "vllm_num_requests_waiting_max": 30}
    proposal = _planner().propose(_study(queued))
    assert proposal.change.describe() == "raise max_num_seqs" and proposal.params["max_num_seqs"] == 128
    assert proposal.gain == pytest.approx(30 / 64)
    # 128 typical requests (260 tokens) need 33k tokens; a 20k-token cache can't hold them.
    assert _planner().propose(_study({**queued, "vllm_kv_cache_size_tokens": 20000})) is None


def test_tried_changes_from_the_same_parent_are_skipped():
    study = _study({**QUIET, "vllm_num_requests_waiting_max": 30})
    planner = _planner()
    first = planner.propose(study)
    study.enqueue_trial(first.params, user_attrs=first.user_attrs())
    t = study.ask()
    for name, p in SPACE.items():
        t.suggest_categorical(name, p.options) if isinstance(p, ListParameter) else t.suggest_float(name, 0.85, 0.95, step=0.01)
    t.set_user_attr("metrics", QUIET)
    t.set_user_attr("rule_verdict", {"kept": False, "reasons": ["no gain"]})
    study.tell(t, 1990.0)
    assert planner.incumbent(study).number == 0  # the reverted child isn't an incumbent
    assert planner.propose(study) is None  # raise max_num_seqs from trial 0 already tried


def test_a_kept_change_becomes_the_incumbent_and_the_loop_climbs():
    study = _study({**QUIET, "vllm_num_requests_waiting_max": 30})
    planner = _planner()
    first = planner.propose(study)
    study.enqueue_trial(first.params, user_attrs=first.user_attrs())
    t = study.ask()
    for name, p in SPACE.items():
        t.suggest_categorical(name, p.options) if isinstance(p, ListParameter) else t.suggest_float(name, 0.85, 0.95, step=0.01)
    t.set_user_attr("metrics", {**QUIET, "vllm_num_requests_waiting_max": 10, "vllm_num_requests_running_max": 128})
    t.set_user_attr("rule_verdict", {"kept": True, "reasons": []})
    study.tell(t, 2600.0)
    second = planner.propose(study)
    assert second.parent_trial == 1 and second.params["max_num_seqs"] == 256


def test_infeasible_trials_are_incumbents_only_when_nothing_is_feasible():
    study = _study(QUIET, value=3000.0)
    planner = _planner()
    assert planner.incumbent(study).number == 0
    study2 = optuna.create_study(direction="maximize")
    for value, violation in [(3000.0, 0.5), (2000.0, -0.1)]:
        study2.enqueue_trial(START if value == 3000 else {**START, "max_num_seqs": 128}, user_attrs={"starting_point": f"p{value}"})
        t = study2.ask()
        for name, p in SPACE.items():
            t.suggest_categorical(name, p.options) if isinstance(p, ListParameter) else t.suggest_float(name, 0.85, 0.95, step=0.01)
        t.set_constraint("ttft", violation)
        study2.tell(t, value)
    assert planner.incumbent(study2).number == 1  # the feasible one, though slower


def test_no_incumbent_without_search_space_parameters():
    study = optuna.create_study(direction="maximize")
    t = study.ask()
    t.set_user_attr("is_baseline", True)
    study.tell(t, 1.0)
    assert _planner().propose(study) is None


def test_gain_ordering_across_rules():
    book = parse_rulebook({"rules": [
        {"id": "small", "when": "preemptions > 0", "then": "change",
         "try": [{"setting": "max_num_seqs", "action": "raise", "gain": "0.1"}],
         "expect": [{"symptom": "preemptions", "goes": "zero"}]},
        {"id": "none", "when": "preemptions > 0", "then": "change",
         "try": [{"setting": "max_num_batched_tokens", "action": "lower"}],
         "expect": [{"symptom": "preemptions", "goes": "zero"}]},
        {"id": "big", "when": "preemptions > 0", "then": "change",
         "try": [{"setting": "gpu_memory_utilization", "action": "raise", "gain": "0.5"}],
         "expect": [{"symptom": "preemptions", "goes": "zero"}]},
        {"id": "negative", "when": "preemptions > 0", "then": "change",
         "try": [{"setting": "max_model_len", "action": "lower", "gain": "-0.2"}],
         "expect": [{"symptom": "preemptions", "goes": "zero"}]},
    ]})  # fmt: skip
    study = _study({**QUIET, "vllm_num_preemptions_total_max": 3})
    ranked, passed = _planner(rulebook=book).candidates(study, study.trials[0])
    assert [c.rule.id for c in ranked] == ["big", "small", "none"]
    assert any(n.startswith("negative") and "predicted gain" in n for n in passed)


# --- judge -----------------------------------------------------------------------------------


def _told(study, params, metrics, value, constraints=None, attrs=None):
    study.enqueue_trial(params, user_attrs=attrs or {})
    t = study.ask()
    for name, p in SPACE.items():
        t.suggest_categorical(name, p.options) if isinstance(p, ListParameter) else t.suggest_float(name, 0.85, 0.95, step=0.01)
    t.set_user_attr("metrics", metrics)
    for name, v in (constraints or {}).items():
        t.set_constraint(name, v)
    study.tell(t, value)
    return study.trials[-1]


PRESSURED = {**QUIET, "vllm_kv_cache_usage_perc_max": 0.98, "vllm_num_preemptions_total_max": 40, "request_latency_p95": 9.1}
KV_RULE = load_rulebook().get("kv-pressure")  # expects preemptions -> 0 and latency_p95_s down


def test_judge_keeps_a_change_that_did_what_the_rule_said():
    study = optuna.create_study(direction="maximize")
    parent = _told(study, START, PRESSURED, 2000.0)
    child = _told(study, {**START, "kv_cache_dtype": "fp8"}, {**PRESSURED, "vllm_num_preemptions_total_max": 0, "request_latency_p95": 7.8}, 2300.0)
    verdict = _planner().judge(parent, child, KV_RULE)
    assert verdict.kept and verdict.reasons == []
    assert verdict.moved == {"preemptions": (40, 0), "latency_p95_s": (9.1, 7.8)}


def test_judge_lists_every_reason_to_revert():
    study = optuna.create_study(direction="maximize")
    parent = _told(study, START, PRESSURED, 2000.0)
    # Preemptions stayed, latency moved within 5% noise, throughput fell, answers changed.
    child = _told(study, {**START, "kv_cache_dtype": "fp8"}, {**PRESSURED, "vllm_num_preemptions_total_max": 12, "request_latency_p95": 9.0},
                  1700.0, constraints={"quality": 0.3})
    verdict = _planner().judge(parent, child, KV_RULE)
    assert not verdict.kept
    assert len(verdict.reasons) == 4
    assert "broke quality" in verdict.reasons
    assert any(r.startswith("preemptions is 12") for r in verdict.reasons)
    assert any(r.startswith("latency_p95_s went 9.1 -> 9") for r in verdict.reasons)
    assert any(r.startswith("objective went 2000 -> 1700") for r in verdict.reasons)


def test_judge_uses_the_measured_noise_and_reports_failures():
    study = optuna.create_study(direction="maximize")
    parent = _told(study, START, PRESSURED, 2000.0)
    child = _told(study, {**START, "kv_cache_dtype": "fp8"}, {**PRESSURED, "vllm_num_preemptions_total_max": 0, "request_latency_p95": 8.5}, 2000.0)
    assert _planner().judge(parent, child, KV_RULE).kept  # 0.6 s beats 5% of 9.1 (0.455)
    noisy = Planner(load_rulebook(), SPACE, facts=FACTS, noise={"latency_p95_s": 1.0})
    assert not noisy.judge(parent, child, KV_RULE).kept  # ... but not a measured 1.0 s spread
    failed = _told(study, {**START, "max_num_seqs": 256}, {}, 0.0, constraints={"trial_failed": 1.0},
                   attrs={"failure_reason": "CUDA out of memory"})
    reasons = _planner().judge(parent, failed, KV_RULE).reasons
    assert reasons[0] == "failed: CUDA out of memory" and "broke trial_failed" not in reasons


def test_judge_respects_a_minimized_objective():
    study = optuna.create_study(direction="minimize")
    parent = _told(study, START, PRESSURED, 9.1)
    child = _told(study, {**START, "kv_cache_dtype": "fp8"}, {**PRESSURED, "vllm_num_preemptions_total_max": 0, "request_latency_p95": 7.8}, 7.8)
    assert Planner(load_rulebook(), SPACE, facts=FACTS, maximize=False).judge(parent, child, KV_RULE).kept


def test_noise_from_baselines():
    study = optuna.create_study(direction="maximize")
    for v, lat in [(2044.0, 8.13), (2054.0, 8.07)]:
        t = study.ask()
        t.set_user_attr("is_baseline", True)
        t.set_user_attr("metrics", {**QUIET, "request_latency_p95": lat})
        study.tell(t, v)
    noise = noise_from_baselines(study)
    assert noise["objective"] == 10.0 and noise["latency_p95_s"] == pytest.approx(0.06)
    assert noise["preemptions"] == 0.0
