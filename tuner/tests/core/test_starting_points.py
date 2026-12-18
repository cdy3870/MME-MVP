"""MME (MOD-136): starting points fitted into the search space, repeated baselines, and resume."""

from __future__ import annotations

import optuna
import pytest

from auto_tune_vllm.core.config import StudyConfig
from auto_tune_vllm.core.parameters import (
    BooleanParameter,
    EnvironmentParameter,
    ListParameter,
    RangeParameter,
)
from auto_tune_vllm.core.starting_points import (
    StartingPoint,
    enqueue_starting_points,
    fit_starting_point,
    fit_value,
    parse_starting_points,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)

SPACE = {
    "max_num_seqs": ListParameter(name="max_num_seqs", options=[32, 64, 128, 256]),
    "gpu_memory_utilization": RangeParameter(
        name="gpu_memory_utilization", min=0.85, max=0.95, step=0.01, data_type=float
    ),
    "max_num_batched_tokens": RangeParameter(
        name="max_num_batched_tokens", min=1024, max=16384, step=1024, data_type=int
    ),
    "enable_prefix_caching": BooleanParameter(name="enable_prefix_caching"),
    "kv_cache_dtype": ListParameter(name="kv_cache_dtype", options=["auto", "fp8"]),
    "VLLM_ATTENTION_BACKEND": EnvironmentParameter(
        name="VLLM_ATTENTION_BACKEND", options=["FLASH_ATTN", "FLASHINFER"]
    ),
    "block_size": ListParameter(name="block_size", options=[16, 32], enabled=False),
}


@pytest.mark.parametrize(
    "name, asked, expected",
    [
        ("max_num_seqs", 64, 64),
        ("max_num_seqs", "128", 128),  # string from a flag value
        ("max_num_seqs", 100, 128),  # nearest option
        ("gpu_memory_utilization", 0.934, 0.93),  # snapped to the step
        ("gpu_memory_utilization", 0.99, 0.95),  # clamped
        ("max_num_batched_tokens", 3000, 3072),
        ("max_num_batched_tokens", 100000, 16384),
        ("enable_prefix_caching", "false", False),
        ("enable_prefix_caching", True, True),
        ("kv_cache_dtype", "fp8", "fp8"),
        ("VLLM_ATTENTION_BACKEND", "FLASHINFER", "FLASHINFER"),
    ],
)
def test_fit_value(name, asked, expected):
    ok, value = fit_value(SPACE[name], asked)
    assert ok and value == expected and type(value) is type(expected)


@pytest.mark.parametrize(
    "name, asked",
    [
        ("kv_cache_dtype", "int8"),  # not an option, not numeric
        ("enable_prefix_caching", "maybe"),
        ("gpu_memory_utilization", "lots"),
    ],
)
def test_fit_value_rejects_what_cannot_fit(name, asked):
    ok, _ = fit_value(SPACE[name], asked)
    assert not ok


def test_fit_starting_point_reports_what_changed_and_what_was_lost():
    point = StartingPoint(
        name="gpu15",
        parameters={
            "max_num_seqs": 100,
            "gpu_memory_utilization": 0.93,
            "enable_prefix_caching": "true",
            "block_size": 32,  # in the config but disabled
            "swap_space": 4,  # not in the search space at all
            "kv_cache_dtype": "int8",  # can't fit
            "spec_enabled": False,  # speculative decoding's own parameter
        },
    )
    fitted = fit_starting_point(point, SPACE)
    assert fitted.params == {
        "max_num_seqs": 128,
        "gpu_memory_utilization": 0.93,
        "enable_prefix_caching": True,
        "spec_enabled": False,
        "kv_cache_dtype": "auto",  # "int8" couldn't fit; vLLM's default ("auto") is used
    }
    assert fitted.adjusted == {"max_num_seqs": (100, 128), "enable_prefix_caching": ("true", True)}
    assert fitted.not_in_search_space == {"block_size": 32, "swap_space": 4, "kv_cache_dtype": "int8"}
    assert fitted.defaulted == ["kv_cache_dtype"]
    # No "default" option for these: the sampler chooses them.
    assert fitted.left_to_sampler == ["VLLM_ATTENTION_BACKEND", "max_num_batched_tokens"]
    notes = fitted.notes()
    assert "max_num_seqs: 100 -> 128" in notes
    assert "swap_space=4 not applied (not in the search space)" in notes
    assert "vLLM default (not specified): kv_cache_dtype" in notes
    assert "chosen by the sampler: VLLM_ATTENTION_BACKEND, max_num_batched_tokens" in notes


def test_parse_starting_points():
    points = parse_starting_points([{"name": "gpu15", "parameters": {"max_num_seqs": 64}}])
    assert points[0].name == "gpu15" and points[0].parameters == {"max_num_seqs": 64}
    assert parse_starting_points(None) == []
    with pytest.raises(ValueError, match="unique"):
        parse_starting_points(
            [{"name": "a", "parameters": {"x": 1}}, {"name": "a", "parameters": {"x": 2}}]
        )
    with pytest.raises(ValueError, match="needs a mapping"):
        parse_starting_points([{"name": "a", "parameters": {}}])
    with pytest.raises(ValueError, match="'name' and 'parameters'"):
        parse_starting_points([{"name": "a", "params": {"x": 1}}])


def test_enqueued_starting_point_is_what_the_trial_suggests():
    study = optuna.create_study(direction="maximize")
    point = StartingPoint(
        name="gpu15",
        parameters={
            "max_num_seqs": 100,
            "gpu_memory_utilization": 0.934,
            "max_num_batched_tokens": 3000,
            "enable_prefix_caching": False,
            "kv_cache_dtype": "fp8",
            "VLLM_ATTENTION_BACKEND": "FLASHINFER",
        },
    )
    enqueue_starting_points(study, [point], SPACE)
    enqueue_starting_points(study, [point], SPACE)  # resuming: not queued twice

    trial = study.ask()
    suggested = {
        name: param.generate_optuna_suggest(trial)
        for name, param in SPACE.items()
        if param.enabled
    }
    assert suggested == {
        "max_num_seqs": 128,
        "gpu_memory_utilization": 0.93,
        "max_num_batched_tokens": 3072,
        "enable_prefix_caching": False,
        "kv_cache_dtype": "fp8",
        "VLLM_ATTENTION_BACKEND": "FLASHINFER",
    }
    assert trial.user_attrs["starting_point"] == "gpu15"
    assert "max_num_seqs: 100 -> 128" in trial.user_attrs["starting_point_notes"]
    study.tell(trial, 1.0)
    # The next trial is the sampler's own, not a second copy.
    assert "starting_point" not in study.ask().user_attrs


def test_starting_points_and_baseline_repeats_from_yaml(tmp_path):
    path = tmp_path / "study.yaml"
    path.write_text(
        """
study: {name: sp_study}
optimization:
  objective: {metric: output_tokens_per_second_mean, direction: maximize}
  sampler: tpe
  n_trials: 3
benchmark: {benchmark_type: guidellm, model: Qwen/Qwen3-8B}
logging: {file_path: /tmp/auto-tune-vllm-test-logs}
parameters:
  max_num_seqs: {enabled: true, options: [64, 128]}
baseline:
  repeats: 2
starting_points:
  - name: gpu15
    parameters: {max_num_seqs: 128}
"""
    )
    config = StudyConfig.from_file(str(path))
    assert config.baseline.repeats == 2
    assert [p.name for p in config.starting_points] == ["gpu15"]


def test_baseline_repeats_must_be_positive():
    from auto_tune_vllm.core.config import BaselineConfig

    with pytest.raises(ValueError, match="repeats"):
        BaselineConfig(repeats=0)


def test_baseline_repeats_submit_one_trial_per_repeat():
    from auto_tune_vllm.core.study_controller import StudyController
    from tests.core.test_study_controller_baseline_behavior import (
        _make_config,
        _StubBackend,
        _StubStudy,
    )

    backend, study = _StubBackend(), _StubStudy()
    config = _make_config(concurrency_levels=[4])
    config.baseline.repeats = 2
    StudyController(backend=backend, study=study, config=config)._run_baseline_trials()

    assert [c.trial_id for c in backend.submitted_trial_configs] == [
        "baseline_concurrency_4_repeat_0",
        "baseline_concurrency_4_repeat_1",
    ]
    assert len(study.tell_calls) == 2


def test_resume_skips_completed_baseline_runs():
    """MME: a resumed study keeps its baselines (and the quality reference they hold)."""
    from types import SimpleNamespace

    import optuna

    from auto_tune_vllm.core.study_controller import StudyController
    from tests.core.test_study_controller_baseline_behavior import (
        _make_config,
        _StubBackend,
        _StubStudy,
    )

    backend, study = _StubBackend(), _StubStudy()
    study.existing_trials = [
        SimpleNamespace(
            state=optuna.trial.TrialState.COMPLETE,
            user_attrs={"is_baseline": True, "baseline_concurrency": 4, "baseline_repeat": 0},
        )
    ]
    config = _make_config(concurrency_levels=[4])
    config.baseline.repeats = 2
    StudyController(backend=backend, study=study, config=config)._run_baseline_trials()

    assert [c.trial_id for c in backend.submitted_trial_configs] == [
        "baseline_concurrency_4_repeat_1",
    ]
