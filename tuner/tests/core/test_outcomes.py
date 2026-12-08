"""MME (MOD-136): result constraints and failures reported as infeasible trials."""

from __future__ import annotations

import math
from types import SimpleNamespace

import optuna
import pytest

from auto_tune_vllm.core.config import ObjectiveConfig, OptimizationConfig, StudyConfig
from auto_tune_vllm.core.outcomes import (
    FAILED_CONSTRAINT,
    MISSING_METRIC_VIOLATION,
    ResultConstraint,
    constraint_values,
    evaluate,
    failure_stand_in_values,
    lookup_values,
    metric_names,
    parse_result_constraints,
)
from auto_tune_vllm.core.study_controller import StudyController
from auto_tune_vllm.core.trial import TrialResult

optuna.logging.set_verbosity(optuna.logging.WARNING)


# --- expressions -------------------------------------------------------------------------


def test_metric_names_accepts_guidellm_and_vllm_ids():
    names = metric_names(
        "output_tokens_per_second_mean / request_latency_p95 + vllm_num_preemptions_max"
    )
    assert names == [
        "output_tokens_per_second_mean",
        "request_latency_p95",
        "vllm_num_preemptions_max",
    ]


@pytest.mark.parametrize(
    "expression, message",
    [
        ("made_up_metric", "Unknown metric"),
        ("vllm_kv_cache_usage_perc_bogus", "Unknown metric"),
        ("request_latency_p95 +", "Invalid metric expression"),
        ("__import__('os')", "Unsupported construct"),
        ("request_latency_p95 > 2", "Unsupported construct"),
    ],
)
def test_metric_names_rejects_bad_expressions(expression, message):
    with pytest.raises(ValueError, match=message):
        metric_names(expression)


def test_evaluate_and_missing_metric():
    assert evaluate("a / b - 1", {"a": 6.0, "b": 2.0}) == 2.0
    assert evaluate("-a ** 2", {"a": 3.0}) == -9.0
    with pytest.raises(KeyError):
        evaluate("a + b", {"a": 1.0})


def test_lookup_values_accepts_guidellm_bare_median_and_skips_bad_values():
    metrics = {"request_latency": 1.5, "request_latency_p95": "2.5", "x_mean": "n/a"}
    assert lookup_values(
        ["request_latency_median", "request_latency_p95", "x_mean", "missing_p99"], metrics
    ) == {"request_latency_median": 1.5, "request_latency_p95": 2.5}


# --- result constraints ----------------------------------------------------------------


def test_violation_is_relative_and_signed():
    p95 = ResultConstraint(metric="request_latency_p95", max=2.0)
    assert p95.name == "request_latency_p95"
    assert p95.violation({"request_latency_p95": 3.0}) == pytest.approx(0.5)
    assert p95.violation({"request_latency_p95": 1.0}) == pytest.approx(-0.5)

    floor = ResultConstraint(metric="output_tokens_per_second_mean", min=100.0, name="tput")
    assert floor.violation({"output_tokens_per_second_mean": 80.0}) == pytest.approx(0.2)
    assert floor.violation({"output_tokens_per_second_mean": 150.0}) < 0

    band = ResultConstraint(metric="vllm_kv_cache_usage_perc_max", min=0.2, max=0.9)
    assert band.violation({"vllm_kv_cache_usage_perc_max": 0.95}) > 0
    assert band.violation({"vllm_kv_cache_usage_perc_max": 0.5}) < 0


def test_violation_when_metric_missing_or_division_by_zero():
    c = ResultConstraint(metric="request_latency_p95 / requests_per_second_mean", max=1.0)
    assert c.violation({"request_latency_p95": 1.0}) == MISSING_METRIC_VIOLATION
    assert (
        c.violation({"request_latency_p95": 1.0, "requests_per_second_mean": 0.0})
        == MISSING_METRIC_VIOLATION
    )


def test_constraint_needs_a_bound_and_consistent_bounds():
    with pytest.raises(ValueError, match="needs a max, a min or both"):
        ResultConstraint(metric="request_latency_p95")
    with pytest.raises(ValueError, match="min is above max"):
        ResultConstraint(metric="request_latency_p95", min=3, max=2)


def test_parse_result_constraints():
    parsed = parse_result_constraints(
        [
            {"metric": "request_latency_p95", "max": 2.0},
            {"metric": "vllm_num_preemptions_max", "max": 0, "name": "no_preemptions"},
        ]
    )
    assert [c.name for c in parsed] == ["request_latency_p95", "no_preemptions"]
    assert parse_result_constraints(None) == []
    with pytest.raises(ValueError, match="unknown keys"):
        parse_result_constraints([{"metric": "request_latency_p95", "maximum": 2}])
    with pytest.raises(ValueError, match="must be unique"):
        parse_result_constraints(
            [
                {"metric": "request_latency_p95", "max": 2},
                {"metric": "request_latency_p95", "max": 3},
            ]
        )
    with pytest.raises(TypeError):
        parse_result_constraints({"metric": "request_latency_p95"})


def test_constraint_values_for_success_and_failure():
    constraints = [ResultConstraint(metric="request_latency_p95", max=2.0)]
    ok = constraint_values(constraints, {"request_latency_p95": 1.0}, success=True)
    assert ok == {FAILED_CONSTRAINT: 0.0, "request_latency_p95": pytest.approx(-0.5)}
    failed = constraint_values(constraints, None, success=False)
    assert failed == {FAILED_CONSTRAINT: 1.0, "request_latency_p95": 1.0}


def test_failure_stand_in_values_are_the_worst_seen():
    values = [[10.0, 2.0], [30.0, 1.0], [20.0, math.inf]]
    assert failure_stand_in_values(values, ["maximize", "minimize"]) == [10.0, 2.0]
    assert failure_stand_in_values([], ["maximize"]) == [0.0]


# --- config ----------------------------------------------------------------------------


def test_objectives_may_use_vllm_metrics_and_they_get_scraped():
    opt = OptimizationConfig(
        approach="single_objective",
        objectives=[
            ObjectiveConfig(
                metric="output_tokens_per_second_mean - 10 * vllm_num_preemptions_max",
                direction="maximize",
            )
        ],
        result_constraints=[
            {"metric": "vllm_kv_cache_usage_perc_p95", "max": 0.95},
            {"metric": "request_latency_p95", "max": 2.0},
        ],
    )
    assert opt.resolve_required_vllm_metrics() == {
        "num_preemptions": {"max"},
        "kv_cache_usage_perc": {"p95"},
    }
    # vLLM ids keep their stat suffix, even "median".
    opt2 = OptimizationConfig(
        approach="single_objective",
        objectives=[ObjectiveConfig(metric="vllm_kv_cache_usage_perc_median", direction="minimize")],
    )
    assert opt2.get_metrics_keys(0) == ["vllm_kv_cache_usage_perc_median"]


def test_result_constraints_from_yaml(tmp_path):
    path = tmp_path / "study.yaml"
    path.write_text(
        """
study: {name: rc_study}
optimization:
  objective: {metric: output_tokens_per_second_mean, direction: maximize}
  sampler: tpe
  n_trials: 3
  result_constraints:
    - {metric: request_latency_p95, max: 2.0}
    - {metric: vllm_num_preemptions_max, max: 0, name: no_preemptions}
benchmark: {benchmark_type: guidellm, model: Qwen/Qwen3-8B}
logging: {file_path: /tmp/auto-tune-vllm-test-logs}
parameters:
  max_num_seqs: {enabled: true, options: [64, 128]}
"""
    )
    config = StudyConfig.from_file(str(path))
    names = [c.name for c in config.optimization.result_constraints]
    assert names == ["request_latency_p95", "no_preemptions"]


# --- reporting to Optuna -----------------------------------------------------------------


def _controller(directions=("maximize",), constraints=()):
    study = optuna.create_study(directions=list(directions))
    config = SimpleNamespace(
        optimization=SimpleNamespace(result_constraints=list(constraints), log_metrics=[])
    )
    return StudyController(backend=None, study=study, config=config)


def _run(controller, value=None, success=True, metrics=None, error=None):
    trial = controller.study.ask({"x": optuna.distributions.FloatDistribution(0, 1)})
    controller.trial_objects[trial.number] = trial
    result = TrialResult(
        trial_id=f"trial_{trial.number}",
        trial_number=trial.number,
        objective_values=[value] if value is not None else [],
        detailed_metrics=metrics or {},
        success=success,
        error_message=error,
        error_type="OOM" if error else None,
    )
    return controller._report_result(trial.number, result), trial.number


def test_success_is_told_with_constraints():
    controller = _controller(
        constraints=[ResultConstraint(metric="request_latency_p95", max=2.0)]
    )
    ok, number = _run(controller, 100.0, metrics={"request_latency_p95": 3.0})
    assert ok
    frozen = controller.study.trials[number]
    assert frozen.state == optuna.trial.TrialState.COMPLETE
    assert frozen.values == [100.0]
    assert frozen.constraints == {FAILED_CONSTRAINT: 0.0, "request_latency_p95": 0.5}


def test_failure_is_complete_infeasible_with_reason():
    controller = _controller(directions=("maximize", "minimize"))
    controller.study.tell(
        controller.study.ask(), [50.0, 1.0]
    )  # an earlier completed trial without constraints
    trial = controller.study.ask()
    controller.trial_objects[trial.number] = trial
    controller._report_result(
        trial.number,
        TrialResult(
            trial_id="t",
            trial_number=trial.number,
            success=False,
            error_message="CUDA out of memory",
            error_type="OOM",
        ),
    )
    frozen = controller.study.trials[trial.number]
    assert frozen.state == optuna.trial.TrialState.COMPLETE
    assert frozen.values == [50.0, 1.0]  # worst seen per objective
    assert frozen.constraints[FAILED_CONSTRAINT] == 1.0
    assert frozen.user_attrs["failure_reason"] == "CUDA out of memory"
    assert frozen.user_attrs["error_type"] == "OOM"


def test_best_trial_ignores_failures_and_constraint_violations():
    controller = _controller(
        constraints=[ResultConstraint(metric="request_latency_p95", max=2.0)]
    )
    _run(controller, 100.0, metrics={"request_latency_p95": 3.0})  # too slow
    _, good = _run(controller, 80.0, metrics={"request_latency_p95": 1.0})
    _run(controller, success=False, error="health check failed")
    assert controller.study.best_trial.number == good


def test_success_without_objectives_counts_as_failure():
    controller = _controller()
    ok, number = _run(controller, value=None, success=True)
    assert not ok
    assert controller.study.trials[number].user_attrs["failure_reason"] == "no objective values"


def test_failures_count_as_duplicates_for_the_skip_check():
    controller = _controller()
    trial = controller.study.ask({"x": optuna.distributions.FloatDistribution(0, 1)})
    controller.trial_objects[trial.number] = trial
    controller._report_failure(trial.number, "OOM")
    params = controller.study.trials[trial.number].params
    assert controller._is_duplicate_trial(params)


def _late_samples_in_failing_region(report_failures_as_infeasible: bool, seed: int) -> int:
    """Run TPE on a toy where x > 0.6 "runs out of memory" and the optimum is x = 0.25;
    count how many of the last 30 of 60 trials land in the failing region."""
    sampler = optuna.samplers.TPESampler(n_startup_trials=10, seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    config = SimpleNamespace(optimization=SimpleNamespace(result_constraints=[], log_metrics=[]))
    controller = StudyController(backend=None, study=study, config=config)
    late_failures = 0
    for i in range(60):
        trial = study.ask()
        x = trial.suggest_float("x", 0, 1)
        controller.trial_objects[trial.number] = trial
        if x > 0.6:
            if report_failures_as_infeasible:
                controller._report_failure(trial.number, "OOM")
            else:  # upstream behaviour
                study.tell(trial, state=optuna.trial.TrialState.FAIL)
            late_failures += i >= 30
        else:
            controller._report_result(
                trial.number,
                TrialResult(
                    trial_id=str(i), trial_number=trial.number, objective_values=[-((x - 0.25) ** 2)]
                ),
            )
    return late_failures


def test_tpe_steers_away_from_failures_only_when_they_are_infeasible():
    # Upstream marks failures FAIL; TPE never sees them and keeps sampling there.
    assert sum(_late_samples_in_failing_region(False, seed) for seed in range(3)) > 45
    # Reported as infeasible, TPE learns the region is bad.
    assert sum(_late_samples_in_failing_region(True, seed) for seed in range(3)) <= 6
