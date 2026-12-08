"""MME (MOD-136): the example study for Qwen3-8B on an L40 loads, and its pieces fit."""

from __future__ import annotations

from pathlib import Path

import optuna
import pytest

from auto_tune_vllm.core.config import StudyConfig
from auto_tune_vllm.core.constraint import Constraint
from auto_tune_vllm.core.starting_points import fit_starting_point
from auto_tune_vllm.core.trial import TrialConfig

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "mme_qwen3_8b_l40.yaml"


@pytest.fixture
def config(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # storage and logs paths are relative
    return StudyConfig.from_file(str(EXAMPLE))


def test_example_loads_with_every_mme_feature(config):
    assert config.benchmark.quality_check and config.benchmark.max_tokens == 256
    assert config.quality.enabled and config.confirmation.repeats == 3
    assert config.baseline.repeats == 2
    assert config.speculative_decoding.synthetic is False
    assert [m.method for m in config.speculative_decoding.methods] == ["ngram", "eagle3"]
    assert config.metrics_scraping.gpu_capture.enabled
    assert [c.name for c in config.optimization.result_constraints] == ["ttft_p95_under_2s"]


def test_gpu15_starting_point_fits_entirely(config):
    fitted = fit_starting_point(config.starting_points[0], config.parameters)
    # What GPU-15 said, plus vLLM's default wherever the space can say "default".
    assert fitted.params == {
        "max_num_seqs": 128,
        "gpu_memory_utilization": 0.92,
        "max_num_batched_tokens": 8192,
        "attention_backend": None,
        "enable_chunked_prefill": None,
        "enable_prefix_caching": None,
        "enforce_eager": None,
        "quantization": None,
        "kv_cache_dtype": "auto",
    }
    assert not fitted.not_in_search_space and not fitted.adjusted
    # Only the context window has no "default" option: the sampler picks it.
    assert fitted.left_to_sampler == ["max_model_len"]


def test_null_options_leave_flags_off():
    tc = TrialConfig(
        study_name="s", trial_id="t",
        parameters={"quantization": None, "enable_prefix_caching": False, "enforce_eager": True,
                    "attention_backend": "FLASHINFER", "max_num_seqs": 64},
    )
    assert tc.vllm_args == [
        "--no-enable-prefix-caching", "--enforce-eager",
        "--attention-backend", "FLASHINFER", "--max-num-seqs", "64",
    ]


@pytest.mark.parametrize(
    "params, violated",
    [
        ({"max_model_len": 40960, "max_num_batched_tokens": 8192, "enable_chunked_prefill": False}, True),
        ({"max_model_len": 4096, "max_num_batched_tokens": 8192, "enable_chunked_prefill": False}, False),
        ({"max_model_len": 40960, "max_num_batched_tokens": 2048, "enable_chunked_prefill": None}, False),
    ],
)
def test_chunked_prefill_constraint(config, params, violated):
    (expression,) = [c.expression for c in config.constraints]
    assert (Constraint(expression).evaluate_constraint(params) > 0) is violated


def test_search_space_is_suggestible(config):
    """Every parameter, including null options and speculative decoding, works in Optuna."""
    study = optuna.create_study(direction="maximize")
    for _ in range(5):
        trial = study.ask()
        values = {n: p.generate_optuna_suggest(trial) for n, p in config.parameters.items()}
        config.speculative_decoding.suggest(trial)
        assert values["quantization"] in (None, "fp8")
        study.tell(trial, 1.0)


def test_example_objective_is_kept(config):
    """Regression (upstream): `objective:` without `approach:` was replaced by the default."""
    assert config.optimization.approach == "single_objective"
    assert [(o.metric, o.direction) for o in config.optimization.objectives] == [
        ("output_tokens_per_second_mean / request_latency_p95", "maximize")
    ]


def test_objectives_without_approach_are_kept():
    from auto_tune_vllm.core.config import ObjectiveConfig, OptimizationConfig

    multi = OptimizationConfig(
        objectives=[
            ObjectiveConfig(metric="output_tokens_per_second_mean", direction="maximize"),
            ObjectiveConfig(metric="request_latency_p95", direction="minimize"),
        ]
    )
    assert multi.approach == "multi_objective" and len(multi.objectives) == 2
