"""MME (MOD-136): quality check against the baseline trial's answers."""

from __future__ import annotations

import json
from types import SimpleNamespace

import optuna
import pytest

from auto_tune_vllm.benchmarks.config import BenchmarkConfig
from auto_tune_vllm.benchmarks.providers import GuideLLMBenchmark
from auto_tune_vllm.core import quality as q
from auto_tune_vllm.core.config import StudyConfig
from auto_tune_vllm.core.study_controller import StudyController
from auto_tune_vllm.core.trial import TrialResult

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _request(prompt, output, chat=False):
    body = {"messages": [{"role": "user", "content": prompt}]} if chat else {"prompt": prompt}
    body.update({"model": "m", "temperature": 0, "max_tokens": 256})
    return {"request_args": json.dumps({"method": "POST", "body": body}), "output": output}


def _results(pairs, chat=False):
    """A GuideLLM results JSON with these (prompt, answer) pairs as successful requests."""
    return {
        "benchmarks": [
            {
                "metrics": {},
                "requests": {
                    "successful": [_request(p, a, chat) for p, a in pairs],
                    "errored": [{"request_args": None, "output": None}],
                },
            }
        ]
    }


# --- answers -----------------------------------------------------------------------------


def test_prompt_key_ignores_everything_but_the_prompt():
    a = json.dumps({"body": {"prompt": "hi", "temperature": 0, "model": "x"}})
    b = {"body": {"prompt": "hi", "max_tokens": 9}}
    assert q.prompt_key(a) == q.prompt_key(b) is not None
    assert q.prompt_key({"body": {"prompt": "other"}}) != q.prompt_key(b)
    chat = {"body": {"messages": [{"role": "user", "content": "hi"}]}}
    assert q.prompt_key(chat) != q.prompt_key(b)
    assert q.prompt_key("not json") is None and q.prompt_key(None) is None
    assert q.prompt_key({"body": {"model": "x"}}) is None


def test_extract_answers_keeps_first_answer_per_prompt():
    answers = q.extract_answers(_results([("a", "1"), ("b", "2"), ("a", "changed")], chat=True))
    assert sorted(answers.values()) == ["1", "2"]
    assert q.extract_answers({}) == {}


def test_load_answers_from_disk(tmp_path):
    path = tmp_path / "r.json"
    path.write_text(json.dumps(_results([("a", "1")])))
    assert list(q.load_answers(str(path)).values()) == ["1"]
    assert q.load_answers(str(tmp_path / "missing.json")) is None
    assert q.load_answers(None) is None


# --- comparison ----------------------------------------------------------------------------


def test_compare_pairs_shared_prompts_only():
    ref = {"p1": "the cat sat on the mat", "p2": "yes", "p3": "only in reference"}
    cand = {"p1": "the cat sat on a mat", "p2": "yes", "p4": "only in candidate"}
    agreement = q.compare(ref, cand)
    assert agreement.pairs == 2
    assert agreement.exact_match == 0.5
    # p1: 4 of 6 tokens before the divergence; p2: identical.
    assert agreement.token_agreement == pytest.approx((4 / 6 + 1) / 2)
    assert q.compare(ref, {"other": "x"}) == q.Agreement(0, None, None)


def test_prefix_agreement_uses_the_longer_answer():
    assert q._prefix_agreement("a b c", "a b c d e") == pytest.approx(3 / 5)
    assert q._prefix_agreement("", "") == 1.0


def test_threshold_follows_the_noise_floor():
    config = q.QualityConfig(enabled=True, min_agreement=0.95, noise_margin=0.02)
    assert q.threshold(config, None) == 0.95
    assert q.threshold(config, 0.99) == 0.95  # identical runs agree more than required
    assert q.threshold(config, 0.90) == pytest.approx(0.88)  # never stricter than noise


def test_constraint_value():
    config = q.QualityConfig(enabled=True, min_pairs=10)
    assert q.constraint_value(config, q.Agreement(50, 0.8, 0.95), 0.9) < 0
    assert q.constraint_value(config, q.Agreement(50, 0.2, 0.45), 0.9) == pytest.approx(0.5)
    assert q.constraint_value(config, q.Agreement(5, 1.0, 1.0), 0.9) == 1.0  # too few pairs


def test_answer_changing_settings():
    config = q.QualityConfig(enabled=True)
    assert config.changes_answers({"quantization": "fp8"})
    assert config.changes_answers({"kv_cache_dtype": "fp8"})
    assert config.changes_answers({"spec_enabled": True})
    assert not config.changes_answers({"kv_cache_dtype": "auto", "max_num_seqs": 64})
    diverged = q.Agreement(50, 0.5, 0.9)
    assert q.unexpected_divergence(config, diverged, {"max_num_seqs": 64})
    assert not q.unexpected_divergence(config, diverged, {"quantization": "fp8"})
    assert not q.unexpected_divergence(config, q.Agreement(50, 1.0, 0.995), {})


def test_parse_quality():
    assert q.parse_quality(None).enabled is False
    assert q.parse_quality({"enabled": True, "min_agreement": 0.8}).min_agreement == 0.8
    with pytest.raises(ValueError, match="unknown keys"):
        q.parse_quality({"enabled": True, "threshold": 0.8})
    with pytest.raises(ValueError, match="min_agreement"):
        q.parse_quality({"min_agreement": 1.5})


# --- GuideLLM command ------------------------------------------------------------------------


def _cmd(**kwargs):
    config = BenchmarkConfig(model="test-model", dataset="hf://tatsu-lab/alpaca", **kwargs)
    return GuideLLMBenchmark()._build_guidellm_command(
        "http://localhost:8000/v1", config, "/tmp/results.json"
    )


def test_quality_check_keeps_answers_and_decodes_greedily():
    cmd = _cmd(quality_check=True, max_tokens=256)
    backend = cmd[cmd.index("--backend") + 1]
    assert "extras.body.temperature=0" in backend.split(",")
    assert "max_tokens=256" in backend.split(",")
    assert cmd[cmd.index("--metrics") + 1] == "kind=generative"  # no sampling: keep all


def test_without_quality_check_the_command_is_upstreams():
    cmd = _cmd()
    assert "temperature" not in cmd[cmd.index("--backend") + 1]
    assert cmd[cmd.index("--metrics") + 1] == "kind=generative,sample_size=0"


def test_parse_results_reports_the_results_file(tmp_path):
    provider = GuideLLMBenchmark()
    provider._results_file = str(tmp_path / "r.json")
    (tmp_path / "r.json").write_text("{}")
    provider._parse_guidellm_results = lambda data: {"output_tokens_per_second": 1.0}
    assert provider.parse_results()["benchmark_results_file"] == str(tmp_path / "r.json")


# --- config ----------------------------------------------------------------------------------

_YAML = """
study: {{name: q_study}}
optimization:
  objective: {{metric: output_tokens_per_second_mean, direction: maximize}}
  sampler: tpe
  n_trials: 3
benchmark: {{benchmark_type: guidellm, model: Qwen/Qwen3-8B{dataset}}}
logging: {{file_path: /tmp/auto-tune-vllm-test-logs}}
parameters:
  max_num_seqs: {{enabled: true, options: [64, 128]}}
quality: {{enabled: true, min_agreement: 0.9}}
{extra}
"""


def test_quality_block_switches_the_benchmark(tmp_path):
    path = tmp_path / "s.yaml"
    path.write_text(_YAML.format(dataset=", dataset: 'hf://tatsu-lab/alpaca'", extra=""))
    config = StudyConfig.from_file(str(path))
    assert config.quality.enabled and config.quality.min_agreement == 0.9
    assert config.benchmark.quality_check is True
    assert config.benchmark.max_tokens == 256


def test_quality_needs_real_text(tmp_path):
    path = tmp_path / "s.yaml"
    path.write_text(_YAML.format(dataset="", extra=""))
    with pytest.raises(ValueError, match="dataset of real text"):
        StudyConfig.from_file(str(path))


def test_quality_rejects_synthetic_speculative_acceptance(tmp_path):
    path = tmp_path / "s.yaml"
    spec = """speculative_decoding:
  enabled: true
  methods: [{method: eagle3, model: org/draft}]
  synthetic_acceptance_rates: [0.8, 0.7]
"""
    path.write_text(_YAML.format(dataset=", dataset: 'hf://tatsu-lab/alpaca'", extra=spec))
    with pytest.raises(ValueError, match="synthetic speculative acceptance"):
        StudyConfig.from_file(str(path))


# --- controller ------------------------------------------------------------------------------

PROMPTS = [f"question {i}" for i in range(30)]


def _write(tmp_path, name, answers):
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(_results(list(zip(PROMPTS, answers)))))
    return str(path)


def _controller(tmp_path, **quality):
    study = optuna.create_study(direction="maximize")
    config = SimpleNamespace(
        optimization=SimpleNamespace(result_constraints=[], log_metrics=[]),
        quality=q.QualityConfig(enabled=True, min_pairs=10, **quality),
        static_parameters={},
    )
    return StudyController(backend=None, study=study, config=config)


def _report(controller, results_file, trial_type="optimization", params=None, value=1.0):
    trial = controller.study.ask()
    for name, setting in (params or {}).items():
        trial.suggest_categorical(name, [setting])
    controller.trial_objects[trial.number] = trial
    controller._report_result(
        trial.number,
        TrialResult(
            trial_id=str(trial.number),
            trial_number=trial.number,
            trial_type=trial_type,
            objective_values=[value],
            detailed_metrics={"benchmark_results_file": results_file},
        ),
    )
    return controller.study.trials[trial.number]


def test_reference_noise_floor_and_trial_check(tmp_path):
    controller = _controller(tmp_path, min_agreement=0.95, noise_margin=0.02)
    reference = [f"answer {i} is long and stable" for i in range(30)]
    first = _report(controller, _write(tmp_path, "b0", reference), "baseline")
    assert first.user_attrs["quality_reference"] is True
    assert first.constraints == {"trial_failed": 0.0}

    # The repeat differs on 3 of 30 answers at the last of 6 tokens: noise floor ~0.983.
    repeat = list(reference)
    for i in range(3):
        repeat[i] = f"answer {i} is long and wobbly"
    second = _report(controller, _write(tmp_path, "b1", repeat), "baseline")
    assert controller.study.user_attrs["quality_noise_floor"] == pytest.approx(1 - 3 * (1 / 6) / 30)
    assert "quality" not in second.constraints

    # Threshold = min(0.95, 0.983 - 0.02) = 0.95. Identical answers pass...
    same = _report(controller, _write(tmp_path, "t_same", reference), params={"max_num_seqs": 64})
    assert same.user_attrs["quality_token_agreement"] == 1.0
    assert same.constraints["quality"] < 0
    # ...a trial that rewrites half the answers fails and is not the best trial.
    changed = reference[:15] + [f"different {i}" for i in range(15)]
    fp8 = _report(
        controller,
        _write(tmp_path, "t_fp8", changed),
        params={"kv_cache_dtype": "fp8"},
        value=9.0,  # the fastest trial, but it fails the quality check
    )
    assert fp8.user_attrs["quality_exact_match"] == 0.5
    assert fp8.constraints["quality"] > 0
    assert "quality_unexpected_divergence" not in fp8.user_attrs  # FP8 may change answers
    assert controller.study.best_trial.number != fp8.number


def test_unexpected_divergence_is_flagged(tmp_path):
    controller = _controller(tmp_path, min_agreement=0.5)
    reference = [f"answer {i} stays" for i in range(30)]
    _report(controller, _write(tmp_path, "b0", reference), "baseline")
    drift = reference[:25] + [f"other {i}" for i in range(5)]
    trial = _report(controller, _write(tmp_path, "t", drift), params={"max_num_seqs": 64})
    assert trial.constraints["quality"] < 0  # passes the (low) threshold
    assert trial.user_attrs["quality_unexpected_divergence"] is True


def test_missing_answers_or_reference_is_recorded_not_fatal(tmp_path):
    controller = _controller(tmp_path)
    no_ref = _report(controller, _write(tmp_path, "t", ["x"] * 30))
    assert no_ref.user_attrs["quality_unchecked"] == "no baseline answers to compare with"
    no_answers = _report(controller, str(tmp_path / "missing.json"))
    assert no_answers.user_attrs["quality_unchecked"] == "no answers in the benchmark results"


def test_reference_reloads_after_resume(tmp_path):
    controller = _controller(tmp_path)
    reference = [f"a {i}" for i in range(30)]
    _report(controller, _write(tmp_path, "b0", reference), "baseline")
    resumed = StudyController(backend=None, study=controller.study, config=controller.config)
    trial = _report(resumed, _write(tmp_path, "t", reference))
    assert trial.user_attrs["quality_token_agreement"] == 1.0


def test_compare_tokens_judges_only_the_start_of_each_answer():
    """MME (MOD-137): answers that agree for 3 words, then drift (as batching makes them)."""
    from auto_tune_vllm.core.quality import QualityConfig, compare

    reference = {"a": "the answer is 42 because of x", "b": "yes it is"}
    candidate = {"a": "the answer is 42 since y said so", "b": "yes it is"}
    whole = compare(reference, candidate)
    assert whole.exact_match == 0.5 and whole.token_agreement < 0.9
    head = compare(reference, candidate, compare_tokens=4)
    assert head.exact_match == 1.0 and head.token_agreement == 1.0
    with pytest.raises(ValueError):
        QualityConfig(compare_tokens=0)
