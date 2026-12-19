"""MME (MOD-137): the rule phase inside StudyController, end to end on a simulated GPU."""

from __future__ import annotations

import json

import optuna
import yaml

from auto_tune_vllm.core.config import StudyConfig
from auto_tune_vllm.core.study_controller import StudyController
from auto_tune_vllm.core.trial import TrialResult

optuna.logging.set_verbosity(optuna.logging.WARNING)

PEAK = 100  # requests the traffic would keep in flight
TOKENS_PER_REQUEST = 500  # what a request really holds in KV cache


class SimulatedGpu:
    """Runs a 'trial' instantly. KV capacity grows with gpu_memory_utilization; demand with
    max_num_seqs (up to the traffic's peak). Too little capacity preempts; too few seqs queue."""

    def __init__(self):
        self.submitted = []

    def shutdown(self):
        pass

    def cleanup_all_trials(self):
        pass

    def submit_trial(self, trial_config):
        self.submitted.append(trial_config)
        return trial_config

    def poll_trials(self, handles):
        results = []
        for tc in handles:
            p = tc.parameters
            seqs = p.get("max_num_seqs") or 256
            mem = p.get("gpu_memory_utilization") or 0.9
            capacity = max((mem - 0.85) * 1_000_000, 1000.0)  # a sliver of cache at 0.85
            running = min(seqs, PEAK)
            demand = running * TOKENS_PER_REQUEST
            preemptions = max(0.0, demand - 0.95 * capacity) / TOKENS_PER_REQUEST
            tok_s = 10.0 * running - 20.0 * preemptions
            metrics = {
                "output_tokens_per_second_mean": tok_s,
                "request_latency_p95": 5.0 + 0.1 * preemptions,
                "time_to_first_token_ms_p95": 300.0,
                "vllm_kv_cache_usage_perc_max": min(1.0, demand / capacity),
                "vllm_num_preemptions_total_max": preemptions,
                "vllm_num_requests_waiting_max": float(max(0, PEAK - seqs)),
                "vllm_num_requests_running_max": float(running),
                "vllm_kv_cache_size_tokens": capacity,
            }
            results.append(TrialResult(
                trial_id=tc.trial_id, trial_number=tc.trial_number, trial_type=tc.trial_type,
                objective_values=[tok_s], detailed_metrics=metrics,
            ))  # fmt: skip
        return results, []


def _config(tmp_path, then_search=True, max_rule_trials=10):
    context = tmp_path / "context.json"
    context.write_text(json.dumps({"version": 1, "facts": {
        "gpu_memory_gib": 48, "gpu_count": 1, "kv_bytes_per_token": 147456,
        "prompt_tokens_p50": 100, "output_tokens_p50": 200, "peak_concurrency": PEAK,
    }}))  # fmt: skip
    raw = {
        "study": {"name": "rules", "storage_file": str(tmp_path / "study.db")},
        "optimization": {
            "objective": {"metric": "output_tokens_per_second_mean", "direction": "maximize"},
            "sampler": "tpe", "n_trials": 8,  # upstream counts the 2 baselines too
        },
        "benchmark": {"model": "m", "dataset": "hf://x/y", "max_seconds": 10},
        "parameters": {
            "max_num_seqs": {"options": [32, 64, 128, 256]},
            "gpu_memory_utilization": {"min": 0.85, "max": 0.95, "step": 0.01},
        },
        "baseline": {"enabled": True, "repeats": 2},
        "starting_points": [{"name": "sized", "parameters": {"max_num_seqs": 64, "gpu_memory_utilization": 0.9}}],
        "diagnosis": {"enabled": True, "context": str(context), "max_rule_trials": max_rule_trials, "then_search": then_search},
    }  # fmt: skip
    path = tmp_path / "study.yaml"
    path.write_text(yaml.safe_dump(raw))
    return StudyConfig.from_file(str(path))


def _run(tmp_path, **kwargs):
    config = _config(tmp_path, **kwargs)
    controller = StudyController(backend=SimulatedGpu(), study=optuna.create_study(direction="maximize"), config=config)
    controller.run_optimization(max_concurrent_trials=1, poll_interval=0)
    return controller.study


def test_rules_climb_then_the_sampler_takes_over_with_frozen_settings(tmp_path):
    study = _run(tmp_path)
    rule_trials = [t for t in study.trials if "rule" in t.user_attrs]
    trail = [(t.user_attrs["rule"], t.user_attrs["rule_change"], t.user_attrs["rule_verdict"]["kept"]) for t in rule_trials]
    # 1. 64 seqs queue 36 requests with room in the cache: raise max_num_seqs (kept: queue gone, faster).
    # 2. 128 seqs fill the 50k-token cache and preempt: raise the memory budget by 2 steps (kept).
    assert trail == [
        ("queue-with-room", "raise max_num_seqs", True),
        ("kv-pressure", "raise gpu_memory_utilization", True),
    ]
    assert rule_trials[1].params == {"max_num_seqs": 128, "gpu_memory_utilization": 0.92}
    assert rule_trials[1].user_attrs["rule_parent"] == rule_trials[0].number
    # 3. At 0.92 the cache holds twice the peak: the memory budget is frozen, the rules are done.
    assert study.user_attrs["diagnosis_frozen"] == {"gpu_memory_utilization": 0.92}
    # The sampler fills the rest of the 8 (2 baselines, 1 start, 2 rules: 3 left), with the frozen setting fixed.
    searched = [t for t in study.trials if not t.user_attrs.get("is_baseline") and "rule" not in t.user_attrs
                and "starting_point" not in t.user_attrs and "confirmation_of" not in t.user_attrs]  # fmt: skip
    assert len(searched) == 3
    assert all(t.params["gpu_memory_utilization"] == 0.92 for t in searched)


def test_without_a_search_the_study_stops_after_the_rules(tmp_path):
    study = _run(tmp_path, then_search=False)
    kinds = [("baseline" if t.user_attrs.get("is_baseline") else "rule" if "rule" in t.user_attrs else "start")
             for t in study.trials]  # fmt: skip
    assert kinds == ["baseline", "baseline", "start", "rule", "rule"]


def test_the_rule_budget_is_respected(tmp_path):
    study = _run(tmp_path, max_rule_trials=1)
    assert sum("rule" in t.user_attrs for t in study.trials) == 1
    assert "diagnosis_frozen" not in study.user_attrs  # the phase ended before reaching the freeze


def test_reports_show_the_trail_scorecard_findings_and_today(tmp_path):
    from auto_tune_vllm.reporting import html_report, results_table

    config = _config(tmp_path)
    context = json.loads(open(config.diagnosis.context).read())
    context["incumbent"] = {"provider": "openai", "model": "gpt-4o", "latency_p95_s": 2.1, "target_verdict": "safe_to_swap"}
    context["sizing"] = {"gpu": "L40 48GB", "count": 1, "monthly_cost": {"low": 584, "high": 876},
                         "incumbent_monthly_cost": {"low": 1500, "high": 1500}}  # fmt: skip
    open(config.diagnosis.context, "w").write(json.dumps(context))
    controller = StudyController(backend=SimulatedGpu(), study=optuna.create_study(direction="maximize"), config=config)
    controller.run_optimization(max_concurrent_trials=1, poll_interval=0)

    md = results_table.write(controller.study, tmp_path / "out", config).read_text()
    assert "## Decision trail" in md and "## Rule scorecard" in md
    assert "| queue-with-room | 1 | 1 | 0 | 0 |" in md
    assert "waiting_max 36 → 0" in md
    assert "**gpu_memory_utilization** frozen at 0.92" in md
    assert "## Against today: openai/gpt-4o" in md and "2.10 s" in md and "$584–876 on 1 x L40 48GB" in md
    results = json.loads((tmp_path / "out" / "results.json").read_text())
    assert [r["rule"] for r in results["decision_trail"]] == ["queue-with-room", "kv-pressure"]
    assert results["frozen"] == {"gpu_memory_utilization": 0.92}

    page = html_report.render(controller.study, config)
    assert "<h2>Decision trail</h2>" in page and "Rule scorecard" in page and "Against today" in page


def test_tuning_report_for_the_ui(tmp_path):
    """MME (MOD-139): tuning_report.json, written with results.md, has what the report screen shows."""
    from auto_tune_vllm.reporting import results_table, tuning_report

    config = _config(tmp_path)
    context = json.loads(open(config.diagnosis.context).read())
    context["sizing"] = {"gpu": "L40 48GB", "count": 1, "monthly_cost": {"low": 584, "high": 876},
                         "settings": {"max_num_seqs": 64, "gpu_memory_utilization": 0.9},
                         "reasons": {"max_num_seqs": "peak concurrency in the logs (64)"}}  # fmt: skip
    open(config.diagnosis.context, "w").write(json.dumps(context))
    controller = StudyController(backend=SimulatedGpu(), study=optuna.create_study(direction="maximize"), config=config)
    controller.run_optimization(max_concurrent_trials=1, poll_interval=0)
    results_table.write(controller.study, tmp_path / "out", config)
    doc = json.loads((tmp_path / "out" / "tuning_report.json").read_text())

    assert doc["schema_version"] == tuning_report.SCHEMA_VERSION
    assert doc["study"]["model"] == "m" and doc["study"]["gpu"] == "1 x L40 48GB"
    assert doc["costs"]["self_hosted_monthly"] == {"low": 584, "high": 876}
    rec = doc["recommendation"]
    settings = {s["name"]: s for s in rec["settings"]}
    # The rules raised both settings from the sized starting point.
    assert settings["max_num_seqs"]["started"] == 64 and settings["max_num_seqs"]["changed"]
    assert settings["gpu_memory_utilization"]["value"] == 0.92
    assert settings["gpu_memory_utilization"]["source"] in ("rule", "search")
    assert all(f.startswith("--") for f in rec["flags"])
    assert rec["has_current"] is False and settings["max_num_seqs"]["current"] is None  # no GPU report in this plan
    assert [r["rule"] for r in doc["decision_trail"]] == ["queue-with-room", "kv-pressure"]
    assert doc["frozen"] == {"gpu_memory_utilization": 0.92}
    assert {p["kind"] for p in doc["points"]} >= {"baseline", "starting point", "search"}
    assert all(isinstance(n, int) for n in doc["front"])


def test_flags():
    from auto_tune_vllm.reporting.tuning_report import _flag

    assert _flag("max_num_seqs", 128) == "--max-num-seqs 128"
    assert _flag("enable_chunked_prefill", False) == "--no-enable-chunked-prefill"
    assert _flag("enable_prefix_caching", None) is None


def test_the_bundled_example_matches_what_build_writes(tmp_path):
    """The frontend's example (schema/examples/tuning) must have the same shape as a fresh report:
    regenerate it with scripts/make_example_tuning_report.py when tuning_report.py changes."""
    from pathlib import Path

    from auto_tune_vllm.reporting import tuning_report

    example = Path(__file__).resolve().parents[3] / "schema" / "examples" / "tuning" / "simulated_rule_phase.json"
    bundled = json.loads(example.read_text())
    config = _config(tmp_path)
    controller = StudyController(backend=SimulatedGpu(), study=optuna.create_study(direction="maximize"), config=config)
    controller.run_optimization(max_concurrent_trials=1, poll_interval=0)
    fresh = tuning_report.build(controller.study, config)
    assert set(bundled) == set(fresh)
    assert bundled["schema_version"] == fresh["schema_version"]
    assert set(bundled["recommendation"]) == set(fresh["recommendation"])
    assert set(bundled["recommendation"]["settings"][0]) == set(fresh["recommendation"]["settings"][0])


def test_progress_file_follows_the_study(tmp_path, monkeypatch):
    """MME (MOD-139): with AUTO_TUNE_PROGRESS_FILE, the study keeps a progress file current."""
    from auto_tune_vllm.reporting import progress

    path = tmp_path / "progress.json"
    monkeypatch.setenv(progress.ENV, str(path))
    seen = []
    original = progress.write

    def spy(p, doc):
        seen.append((doc["phase"], doc["trials_done"], [c["kind"] for c in doc["current"]], len(doc["trail"])))
        original(p, doc)

    monkeypatch.setattr(progress, "write", spy)
    config = _config(tmp_path)
    StudyController(backend=SimulatedGpu(), study=optuna.create_study(direction="maximize"), config=config).run_optimization(
        max_concurrent_trials=1, poll_interval=0
    )
    phases = [s[0] for s in seen]
    assert phases[0] == "baselines" and phases[-1] == "done"
    assert "starting points" in phases and "rules" in phases and "search" in phases
    assert phases.index("starting points") < phases.index("rules") < phases.index("search")
    assert any("rule" in kinds for _, _, kinds, _ in seen)  # a rule trial seen running
    final = json.loads(path.read_text())
    assert final["phase"] == "done" and final["trials_total"] == 8 and len(final["trail"]) == 2
    assert {t["kind"] for t in final["trials"]} >= {"baseline", "starting point", "search"}
    assert all(t["output_tok_per_s"] is not None and t["status"] not in ("running", "waiting") for t in final["trials"])
    assert final["updated_at"]


def test_no_progress_file_without_the_setting(tmp_path, monkeypatch):
    from auto_tune_vllm.reporting import progress

    monkeypatch.delenv(progress.ENV, raising=False)
    calls = []
    monkeypatch.setattr(progress, "write", lambda *a: calls.append(a))
    StudyController(backend=SimulatedGpu(), study=optuna.create_study(direction="maximize"), config=_config(tmp_path)).run_optimization(
        max_concurrent_trials=1, poll_interval=0
    )
    assert calls == []


def test_tuning_report_compares_with_the_partners_current_settings(tmp_path):
    """MOD-139 follow-up: with a "current" starting point (from their GPU report), every
    recommended setting carries what they run today."""
    from auto_tune_vllm.core.starting_points import StartingPoint
    from auto_tune_vllm.reporting import tuning_report

    config = _config(tmp_path)
    config.starting_points = [*config.starting_points, StartingPoint("current", {"max_num_seqs": 256, "gpu_memory_utilization": 0.86})]
    controller = StudyController(backend=SimulatedGpu(), study=optuna.create_study(direction="maximize"), config=config)
    controller.run_optimization(max_concurrent_trials=1, poll_interval=0)
    rec = tuning_report.build(controller.study, config)["recommendation"]
    assert rec["has_current"] and rec["from"] == "sized"  # compared with the plan, and with what they run
    settings = {s["name"]: s for s in rec["settings"]}
    assert settings["max_num_seqs"]["current"] == 256 and settings["gpu_memory_utilization"]["current"] == 0.86
