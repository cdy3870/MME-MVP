"""MR-8: which synced variants a self-hosting plan may pick, sized by their own precision."""

from __future__ import annotations

from pathlib import Path

import pytest

from migration_eval.capture.file_checks import FileRejected
from migration_eval.repository.extract import extract_all
from migration_eval.repository.offer import DEFAULT_ARCHITECTURES_PATH, bytes_per_parameter, load_architectures, load_entries, offer
from migration_eval.repository.rules import DEFAULT_RULES_PATH, load_rules

# tests/ has no __init__.py files, so pytest puts this directory on sys.path (prepend mode).
from test_facts_and_variants import repo_dir  # noqa: F401 - the fixture: MR-1 sync + MR-2 extract on recordings

ROOT = Path(__file__).resolve().parents[2]
RULES = load_rules(ROOT / DEFAULT_RULES_PATH)
ARCHITECTURES = load_architectures(ROOT / DEFAULT_ARCHITECTURES_PATH)


@pytest.fixture
def offered(repo_dir):  # noqa: F811
    extract_all(repo_dir)
    return offer(load_entries(repo_dir), RULES, ARCHITECTURES)


def test_variants_with_every_sizing_fact_are_offered(offered):
    names = [m.model for m in offered.models]
    assert names[:2] == ["Qwen/Qwen3-8B-Base", "Qwen/Qwen3-8B"]  # by model, base first
    assert {"Qwen/Qwen3-8B-AWQ", "Qwen/Qwen3-8B-FP8", "RedHatAI/Qwen3-8B-FP8-dynamic"} <= set(names)
    fp8 = offered.find("Qwen/Qwen3-8B-FP8")
    assert (fp8.precision, fp8.bytes_per_parameter, fp8.license, fp8.family, fp8.name) == ("fp8", 1.0, "apache-2.0", "Qwen/Qwen3-8B-Base", "Qwen3-8B")
    facts = fp8.facts()
    assert (facts.bytes_per_parameter, facts.layers, facts.kv_heads, facts.head_dim, facts.max_context) == (1.0, 36, 8, 128, 40960)
    assert offered.find("Qwen/Qwen3-8B-AWQ").bytes_per_parameter == 0.5  # int4
    # A plan for the FP8 copy needs half the weight memory of the bf16 one.
    assert fp8.facts().weights_gib() == pytest.approx(offered.find("Qwen/Qwen3-8B").facts().weights_gib() / 2)


def test_a_gated_repo_without_its_config_is_withheld_with_the_reason(offered):
    withheld = {w.model: w.reasons for w in offered.withheld}
    assert "meta-llama/Llama-3.1-8B" in withheld and offered.find("meta-llama/Llama-3.1-8B") is None
    assert any("no layers" in r and "gated" in r for r in withheld["meta-llama/Llama-3.1-8B"])


def test_names_match_a_runs_candidates(offered):
    assert offered.find("together/Qwen/Qwen3-8B").model == "Qwen/Qwen3-8B"  # a provider's name: the model itself first
    awq = offered.find("Qwen/Qwen3-8B-AWQ")
    assert "qwen3-8b" in awq.names()  # a quantized copy answers to its parent's name: the run's verdict applies


def test_blocked_licenses_and_unknown_architectures_are_withheld(repo_dir):  # noqa: F811
    extract_all(repo_dir)
    entries = load_entries(repo_dir)
    strict = offer(entries, RULES.model_copy(update={"blocked_licenses": ["apache-2.0"]}), ARCHITECTURES)
    assert strict.models == [] and all(any("is blocked" in r for r in w.reasons) for w in strict.withheld if w.model.startswith("Qwen/"))
    no_qwen = offer(entries, RULES, ARCHITECTURES - {"Qwen3ForCausalLM"})
    reasons = {w.model: w.reasons for w in no_qwen.withheld}
    assert any("Qwen3ForCausalLM isn't in catalog/vllm_architectures.yaml" in r for r in reasons["Qwen/Qwen3-8B"])


@pytest.mark.parametrize(
    "label, size",
    [("bf16", 2.0), ("fp16", 2.0), ("fp8", 1.0), ("awq-int4", 0.5), ("gptq-int8", 1.0), ("bnb-4bit", 0.5), ("compressed-tensors", None), (None, None)],
)
def test_bytes_per_parameter(label, size):
    assert bytes_per_parameter(label) == size


def test_the_architecture_list_loads_and_bad_ones_are_refused(tmp_path):
    assert "Qwen3ForCausalLM" in ARCHITECTURES and "LlamaForCausalLM" in ARCHITECTURES
    bad = tmp_path / "a.yaml"
    bad.write_text("architectures: LlamaForCausalLM\n")
    with pytest.raises(FileRejected, match="not a list of vLLM architectures"):
        load_architectures(bad)
