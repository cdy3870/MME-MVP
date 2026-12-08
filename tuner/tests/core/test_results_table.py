"""MME (MOD-136): the results table built from a study."""

from __future__ import annotations

import json
from types import SimpleNamespace

import optuna
import pytest

from auto_tune_vllm.core.outcomes import ResultConstraint
from auto_tune_vllm.core.study_controller import StudyController
from auto_tune_vllm.core.trial import TrialResult
from auto_tune_vllm.reporting import results_table

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _metrics(tok_s, p95, kv=0.5, preempt=0, hits=40, queries=100, gpu=80, refused=2):
    return {
        "output_tokens_per_second_mean": tok_s,
        "requests_per_second_mean": tok_s / 100,
        "request_latency_p95": p95,
        "request_latency_p99": p95 * 1.5,
        "time_to_first_token_ms_median": 120.0,
        "time_to_first_token_ms_p95": 400.0,
        "inter_token_latency_ms_median": 25.0,
        "vllm_kv_cache_usage_perc_max": kv,
        "vllm_num_preemptions_total_max": preempt,
        "vllm_prefix_cache_hits_total_max": hits,
        "vllm_prefix_cache_queries_total_max": queries,
        "gpu_util_mean": gpu,
        "requests_errored": refused,
        "benchmark_results_file": "/tmp/x.json",  # a string: not kept
        "machine_readings": {"numa_nodes": 1},
    }


def _study():
    study = optuna.create_study(direction="maximize", study_name="demo")
    config = SimpleNamespace(
        optimization=SimpleNamespace(
            result_constraints=[ResultConstraint(metric="request_latency_p95", max=2.0)],
            log_metrics=[],
        ),
    )
    controller = StudyController(backend=None, study=study, config=config)

    def run(value, metrics, params=None, user_attrs=None, success=True, error=None):
        if params:
            study.enqueue_trial(params, user_attrs=user_attrs)
        trial = study.ask()
        for name, setting in (params or {}).items():
            trial.suggest_categorical(name, [128, 256, 512, 1024])
        for k, v in ({} if params else (user_attrs or {})).items():
            trial.set_user_attr(k, v)
        controller.trial_objects[trial.number] = trial
        result = TrialResult(
            trial_id=str(trial.number), trial_number=trial.number,
            objective_values=[value] if success else [], detailed_metrics=metrics,
            success=success, error_message=error,
        )
        controller._set_trial_user_attributes(trial.number, result)
        controller._report_result(trial.number, result)

    run(1000, _metrics(1000, 1.5), user_attrs={"is_baseline": True, "baseline_repeat": 0})
    run(1010, _metrics(1010, 1.4), user_attrs={"is_baseline": True, "baseline_repeat": 1})
    run(1200, _metrics(1200, 1.2), {"max_num_seqs": 128}, {"starting_point": "gpu15"})
    run(1500, _metrics(1500, 1.0, preempt=3), {"max_num_seqs": 256})
    run(2000, _metrics(2000, 3.0), {"max_num_seqs": 512})  # fastest, but too slow at p95
    run(0, {}, {"max_num_seqs": 1024}, success=False, error="CUDA out of memory")
    return study


def test_rows_and_best_feasible():
    rows = results_table.build_rows(_study())
    assert [r.label for r in rows] == ["baseline", "baseline (repeat 2)", "gpu15", "best found"]
    best = rows[-1]
    assert best.params == {"max_num_seqs": 256}  # not 512, which breaks the p95 limit
    assert best.values["preemptions"] == 3.0
    assert best.values["prefix_hit_rate"] == 0.4
    assert best.values["requests_refused"] == 2.0
    assert best.gains["output_tok_per_s"] == 50.0
    assert best.gains["latency_p95_s"] == pytest.approx(-100 / 3)


def test_counts():
    assert results_table.counts(_study()) == {
        "trials": 4, "feasible": 2, "failed": 1, "pruned": 0, "infeasible": 1,
    }


def test_markdown_and_json(tmp_path):
    study = _study()
    path = results_table.write(study, tmp_path)
    text = path.read_text()
    assert "4 trials after the baselines: 2 feasible, 1 broke a constraint, 1 failed" in text
    assert "| best found | 3 |" in text
    assert "| gpu15 | +20% | -20% |" in text
    assert "`max_num_seqs=256`" in text and "vLLM defaults" in text
    data = json.loads((tmp_path / "results.json").read_text())
    assert data["rows"][-1]["values"]["output_tok_per_s"] == 1500.0


def test_metrics_kept_on_trials_are_numbers_only():
    trial = next(t for t in _study().trials if t.params == {"max_num_seqs": 256})
    assert "benchmark_results_file" not in trial.user_attrs["metrics"]
    assert trial.user_attrs["machine_readings"] == {"numa_nodes": 1}


def test_no_feasible_trials():
    study = optuna.create_study(direction="maximize")
    assert results_table.best_trial(study) is None
    assert results_table.build_rows(study) == []


def test_command_line_reads_the_study_from_its_config(tmp_path):
    db = tmp_path / "study.db"
    config = tmp_path / "study.yaml"
    config.write_text(
        f"""
study: {{name: cli_demo, storage_file: "{db}"}}
optimization:
  objective: {{metric: output_tokens_per_second_mean, direction: maximize}}
  sampler: tpe
  n_trials: 3
benchmark: {{benchmark_type: guidellm, model: Qwen/Qwen3-8B}}
logging: {{file_path: {tmp_path / "logs"}}}
parameters:
  max_num_seqs: {{enabled: true, options: [64, 128]}}
"""
    )
    study = optuna.create_study(study_name="cli_demo", storage=f"sqlite:///{db}", direction="maximize")
    trial = study.ask()
    trial.set_user_attr("is_baseline", True)
    trial.set_user_attr("metrics", {"output_tokens_per_second_mean": 900.0})
    study.tell(trial, 900.0)

    results_table.main(["--config", str(config)])
    assert "| baseline | 0 |" in (tmp_path / "results.md").read_text()
