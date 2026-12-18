"""MME (MOD-137): the partner study example loads with diagnosis, replay and compare_tokens."""

from __future__ import annotations

import json
from pathlib import Path

from auto_tune_vllm.core.config import StudyConfig
from auto_tune_vllm.core.starting_points import fit_starting_point
from auto_tune_vllm.diagnosis.rules import check_against_space

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "mme_mod137_partner_study.yaml"


def test_example_loads(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # its paths are relative: serving_plan/ from `migration-eval gpu size`
    (tmp_path / "serving_plan").mkdir()
    (tmp_path / "serving_plan" / "context.json").write_text(json.dumps({"version": 1, "facts": {"gpu_memory_gib": 48}}))
    (tmp_path / "serving_plan" / "workload.jsonl").write_text("")
    config = StudyConfig.from_file(str(EXAMPLE))
    assert config.benchmark.benchmark_type == "replay" and not config.benchmark.use_synthetic_data
    assert config.benchmark.quality_check and config.quality.compare_tokens == 64
    assert config.diagnosis.enabled and config.diagnosis.facts["gpu_memory_gib"] == 48
    assert config.optimization.result_constraints[0].metric == "request_latency_p95"
    # Every setting the rulebook changes is searchable here except speculative decoding's.
    assert check_against_space(config.diagnosis.loaded, config.parameters) == []
    fitted = fit_starting_point(config.starting_points[0], config.parameters)
    assert fitted.params["max_num_seqs"] == 128 and "dtype" in fitted.not_in_search_space
