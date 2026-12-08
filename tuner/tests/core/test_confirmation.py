"""MME (MOD-136): confirmation reruns after the search."""

from __future__ import annotations

import json
from types import SimpleNamespace

import optuna
import pytest

from auto_tune_vllm.core.confirmation import ConfirmationConfig, parse_confirmation, plan
from auto_tune_vllm.core.parameters import ListParameter
from auto_tune_vllm.core.study_controller import StudyController
from auto_tune_vllm.core.trial import TrialResult
from auto_tune_vllm.reporting import results_table

optuna.logging.set_verbosity(optuna.logging.WARNING)
CHOICES = [64, 128, 256]


def _config(repeats=2):
    return SimpleNamespace(
        study_name="confirm",
        static_parameters={"max_model_len": 8192},
        parameters={"max_num_seqs": ListParameter(name="max_num_seqs", options=CHOICES)},
        baseline=SimpleNamespace(parameters={"enable_prefix_caching": True}),
        speculative_decoding=None,
        static_environment_variables={},
        benchmark=SimpleNamespace(max_seconds=10),
        optimization=SimpleNamespace(result_constraints=[], log_metrics=[]),
        logging_config=None,
        confirmation=ConfirmationConfig(enabled=True, repeats=repeats),
    )


class _Backend:
    """Runs a 'trial' instantly: throughput depends on max_num_seqs, plus a small wobble."""

    def __init__(self):
        self.submitted = []
        self._wobble = iter([0, 5, -5, 3, -3, 1, -1, 2, -2] * 4)

    def submit_trial(self, trial_config):
        self.submitted.append(trial_config)
        return trial_config

    def poll_trials(self, handles):
        tc = handles[0]
        seqs = tc.parameters.get("max_num_seqs", 64)
        tok_s = 1000 + 2 * seqs + next(self._wobble)
        result = TrialResult(
            trial_id=tc.trial_id, trial_number=tc.trial_number, trial_type=tc.trial_type,
            objective_values=[tok_s],
            detailed_metrics={"output_tokens_per_second_mean": tok_s, "request_latency_p95": 1.0},
        )
        return [result], []


def _study_with_search(controller):
    study = controller.study
    # baseline
    t = study.ask()
    t.set_user_attr("is_baseline", True)
    t.set_user_attr("baseline_repeat", 0)
    study.tell(t, 1100)
    # starting point and two search trials
    for seqs, value, attrs in [(128, 1250, {"starting_point": "gpu15"}), (256, 1500, {}), (64, 1120, {})]:
        study.enqueue_trial({"max_num_seqs": seqs}, user_attrs=attrs)
        t = study.ask()
        t.suggest_categorical("max_num_seqs", CHOICES)
        if seqs == 256:
            t.set_user_attr("speculative_config", json.dumps({"method": "ngram", "num_speculative_tokens": 2}))
        study.tell(t, value)
    return study


def test_plan_targets_and_interleaving():
    config = _config(repeats=2)
    controller = StudyController(backend=None, study=optuna.create_study(direction="maximize"), config=config)
    study = _study_with_search(controller)
    reruns = plan(study, config, results_table.best_trial(study))
    assert [r.label for r in reruns] == ["baseline", "gpu15", "best found"] * 2
    baseline, gpu15, best = reruns[:3]
    # The baseline reruns vLLM defaults: static + baseline parameters, nothing from the search.
    assert baseline.parameters == {"max_model_len": 8192, "enable_prefix_caching": True}
    assert baseline.trial_type == "baseline"
    assert gpu15.parameters == {"max_model_len": 8192, "max_num_seqs": 128}
    assert best.parameters["max_num_seqs"] == 256
    assert json.loads(best.parameters["speculative_config"])["method"] == "ngram"


def test_plan_skips_best_when_it_is_a_starting_point():
    config = _config(repeats=1)
    study = optuna.create_study(direction="maximize")
    study.enqueue_trial({"max_num_seqs": 128}, user_attrs={"starting_point": "gpu15"})
    t = study.ask()
    t.suggest_categorical("max_num_seqs", CHOICES)
    study.tell(t, 9.0)
    reruns = plan(study, config, results_table.best_trial(study))
    assert [r.label for r in reruns] == ["gpu15"]


def test_run_confirmation_and_summary(tmp_path):
    config = _config(repeats=3)
    backend = _Backend()
    controller = StudyController(backend=backend, study=optuna.create_study(direction="maximize"), config=config)
    study = _study_with_search(controller)
    controller._run_confirmation()

    assert len(backend.submitted) == 9
    assert all(tc.trial_type == "confirmation" for tc in backend.submitted)
    reruns = [t for t in study.trials if "confirmation_of" in t.user_attrs]
    assert len(reruns) == 9 and all(t.state == optuna.trial.TrialState.COMPLETE for t in reruns)

    # Reruns don't count as search trials, and never become "best found".
    assert results_table.counts(study)["trials"] == 3
    assert results_table.best_trial(study).params == {"max_num_seqs": 256}

    summary = {e["label"]: e for e in results_table.confirmation_summary(study)}
    base = summary["baseline"]["metrics"]["output_tok_per_s"]
    assert base["n"] == 3 and base["max"] - base["min"] <= 10
    best_gain = summary["best found"]["gains"]["output_tok_per_s"]
    assert best_gain["real"] is True and best_gain["gain_pct"] > 30
    text = results_table.write(study, tmp_path).read_text()
    assert "## Confirmation reruns" in text and "(real)" in text


def test_gain_within_baseline_spread_is_noise():
    study = optuna.create_study(direction="maximize")
    for label, values in {"baseline": [1000, 1100], "best found": [1050, 1060]}.items():
        for v in values:
            t = study.ask()
            t.set_user_attr("confirmation_of", label)
            t.set_user_attr("metrics", {"output_tokens_per_second_mean": v})
            study.tell(t, v)
    gains = {e["label"]: e["gains"] for e in results_table.confirmation_summary(study)}
    assert gains["best found"]["output_tok_per_s"]["real"] is False


def test_parse_confirmation():
    assert parse_confirmation(None).enabled is False
    assert parse_confirmation({"enabled": True, "repeats": 2}).repeats == 2
    with pytest.raises(ValueError):
        parse_confirmation({"enabled": True, "runs": 2})
    with pytest.raises(ValueError):
        ConfirmationConfig(repeats=0)


def test_baseline_that_breaks_a_constraint_is_still_the_reference():
    """vLLM's defaults missing the latency target is a finding: the baseline is still rerun
    and still what gains are measured against (it just can't be "best found")."""
    config = _config(repeats=1)
    study = optuna.create_study(direction="maximize")
    base = study.ask()
    base.set_user_attr("is_baseline", True)
    base.set_user_attr("baseline_repeat", 0)
    base.set_user_attr("metrics", {"output_tokens_per_second_mean": 1000.0})
    base.set_constraint("ttft_p95_under_2s", 0.5)  # too slow
    study.tell(base, 1000.0)
    study.enqueue_trial({"max_num_seqs": 128})
    t = study.ask()
    t.suggest_categorical("max_num_seqs", CHOICES)
    t.set_user_attr("metrics", {"output_tokens_per_second_mean": 1500.0})
    t.set_constraint("ttft_p95_under_2s", -0.2)
    study.tell(t, 1500.0)

    reruns = plan(study, config, results_table.best_trial(study))
    assert [r.label for r in reruns] == ["baseline", "best found"]
    rows = {r.label: r for r in results_table.build_rows(study)}
    assert rows["baseline"].feasible is False
    assert rows["best found"].gains["output_tok_per_s"] == 50.0
