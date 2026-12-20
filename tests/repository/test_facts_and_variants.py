"""MR-2: facts from real model files, and real variants grouped into one model."""

from __future__ import annotations

from pathlib import Path

import pytest

from migration_eval.repository.extract import extract_all, load_model, load_queue
from migration_eval.repository.facts import card_figures, context_length, precision, supports_tools
from migration_eval.repository.hub import HubClient
from migration_eval.repository.raw import RawStore
from migration_eval.repository.rules import DEFAULT_RULES_PATH, load_rules
from migration_eval.repository.sync import ModelSnapshot, load_snapshot, sync
from migration_eval.repository.variants import families, stem

# tests/ has no __init__.py files, so pytest puts this directory on sys.path (prepend mode).
from hub_replay import Replay

ROOT = Path(__file__).resolve().parents[2]
QWEN = ["Qwen/Qwen3-8B-Base", "Qwen/Qwen3-8B", "Qwen/Qwen3-8B-AWQ", "Qwen/Qwen3-8B-FP8", "RedHatAI/Qwen3-8B-FP8-dynamic"]
LLAMA = ["meta-llama/Llama-3.1-8B", "meta-llama/Llama-3.1-8B-Instruct"]


@pytest.fixture
def repo_dir(tmp_path):
    """MR-1's sync over the recorded responses, then MR-2's extraction."""
    replay = Replay()
    rules = load_rules(ROOT / DEFAULT_RULES_PATH)
    rules = rules.model_copy(update={"makers": [*rules.makers, "RedHatAI"]})
    listed = {repo: replay.info(repo) for repo in QWEN + LLAMA}
    raw = RawStore(tmp_path / "raw")
    with HubClient(transport=replay.transport(), on_response=raw.save) as hub:
        report = sync(hub, rules, tmp_path, raw=raw, listed=listed)
    assert sorted(report.included) == sorted(QWEN + LLAMA), report.excluded
    return tmp_path


# --- facts --------------------------------------------------------------------------------------


def test_facts_of_a_maker_model_with_its_card_conflict(repo_dir):
    extract_all(repo_dir)
    model = load_model(repo_dir, "Qwen/Qwen3-8B-Base")
    instruct = next(v for v in model.variants if v.repo == "Qwen/Qwen3-8B")
    f = instruct.facts
    assert f["architecture"].value == "Qwen3ForCausalLM" and f["architecture"].confidence == 1.0
    assert f["parameters"].value == 8_190_735_360 and f["parameters"].verification == "extracted"  # card's 8.2B is within 10%
    assert f["precision"].value == "bf16" and f["quantization"].value is None
    assert f["tool_support"].value is True and f["license"].value == "apache-2.0"
    # The card says 32,768; config.json says 40960: the files win, and it goes to the queue.
    assert f["context_length"].value == 40960 and f["context_length"].verification == "conflict"
    assert f["context_length"].source_url.endswith("/Qwen/Qwen3-8B/resolve/" + instruct.sha + "/config.json")
    assert f["context_length"].content_hash and f["context_length"].fetched_at
    conflict = next(i for i in load_queue(repo_dir) if i.kind == "card_vs_files" and i.repo == "Qwen/Qwen3-8B")
    assert conflict.details["file_value"] == 40960 and conflict.details["card_value"] == 32768
    assert "Context Length" in conflict.details["card_text"]


def test_quantized_copies(repo_dir):
    extract_all(repo_dir)
    by_repo = {v.repo: v for v in load_model(repo_dir, "Qwen/Qwen3-8B-Base").variants}
    awq = by_repo["Qwen/Qwen3-8B-AWQ"].facts
    assert awq["precision"].value == "awq-int4" and awq["quantization"].value == "awq"
    # AWQ packs its weights in I32: the count is taken from the model it copies.
    assert awq["parameters"].value == 8_190_735_360 and awq["parameters"].verification == "inferred"
    assert "from Qwen/Qwen3-8B" in awq["parameters"].note
    assert by_repo["Qwen/Qwen3-8B-FP8"].facts["precision"].value == "fp8"
    redhat = by_repo["RedHatAI/Qwen3-8B-FP8-dynamic"].facts
    assert redhat["precision"].value == "fp8" and redhat["quantization"].value == "compressed-tensors"


def test_a_gated_repo_has_what_the_hub_shows_and_the_rest_is_queued(repo_dir):
    extract_all(repo_dir)
    base = next(v for v in load_model(repo_dir, "meta-llama/Llama-3.1-8B").variants if v.repo == "meta-llama/Llama-3.1-8B")
    assert base.facts["architecture"].value == "LlamaForCausalLM" and base.facts["architecture"].confidence == 0.9  # the Hub's copy
    assert base.facts["context_length"].value is None and base.facts["context_length"].verification == "missing"
    assert base.facts["parameters"].value == 8_030_261_248  # from the weight metadata, which the Hub shows
    assert base.facts["tool_support"].value is None  # a base model has no chat template: unknown, not "no"
    low = {(i.repo, i.details["fact"]) for i in load_queue(repo_dir) if i.kind == "low_confidence"}
    assert ("meta-llama/Llama-3.1-8B", "context_length") in low


# --- grouping -----------------------------------------------------------------------------------


def test_one_model_per_family_with_roles(repo_dir):
    report = extract_all(repo_dir)
    assert report.models == 2 and report.variants == 7
    qwen = load_model(repo_dir, "Qwen/Qwen3-8B-Base")
    assert qwen.name == "Qwen3-8B" and qwen.maker == "Qwen" and qwen.root_synced
    roles = {v.repo: (v.role, v.parent, v.linked_by) for v in qwen.variants}
    assert roles["Qwen/Qwen3-8B-Base"] == ("base", None, "none")
    assert roles["Qwen/Qwen3-8B"] == ("instruct", "Qwen/Qwen3-8B-Base", "relation tag")
    assert roles["Qwen/Qwen3-8B-AWQ"][0] == "quantized" and roles["Qwen/Qwen3-8B-AWQ"][1] == "Qwen/Qwen3-8B"
    assert roles["RedHatAI/Qwen3-8B-FP8-dynamic"][0] == "quantized"  # another org's copy, same model
    assert [v.role for v in qwen.variants][:2] == ["base", "instruct"]
    llama = load_model(repo_dir, "meta-llama/Llama-3.1-8B")
    assert {v.repo for v in llama.variants} == set(LLAMA)


def test_without_stated_parents_a_copy_is_grouped_by_name_and_queued(repo_dir):
    awq = load_snapshot(repo_dir, "Qwen/Qwen3-8B-AWQ")
    stripped = awq.model_copy(update={"tags": [t for t in awq.tags if not t.startswith("base_model")], "card_data": {}})
    (repo_dir / "snapshots" / "Qwen__Qwen3-8B-AWQ.json").write_text(stripped.model_dump_json())
    extract_all(repo_dir)
    v = next(v for v in load_model(repo_dir, "Qwen/Qwen3-8B-Base").variants if v.repo == "Qwen/Qwen3-8B-AWQ")
    assert v.linked_by == "name" and v.link_confidence == 0.6 and v.parent == "Qwen/Qwen3-8B-Base"
    item = next(i for i in load_queue(repo_dir) if i.kind == "uncertain_variant")
    assert item.repo == "Qwen/Qwen3-8B-AWQ" and "by name only" in item.summary


def test_ambiguous_names_are_not_guessed():
    def snap(repo: str, quantized: bool = False) -> ModelSnapshot:
        return ModelSnapshot(
            repo=repo, sha="1", last_modified=None, synced_at="t", pipeline_tag="text-generation", library_name=None,
            license=None, gated=False, downloads=0, likes=0, tags=[], parameters=1, parameters_by_dtype={},
            weights_bytes=None, card_data={}, config={"quantization_config": {"quant_method": "awq"}} if quantized else {},
            config_from="file", files={}, info_raw={}, reasons=[],
        )  # fmt: skip

    fams, links = families([snap("a/Foo-7B"), snap("b/Foo-7B"), snap("c/Foo-7B-AWQ", quantized=True)])
    assert links["c/Foo-7B-AWQ"].parent is None and "ambiguous" in links["c/Foo-7B-AWQ"].how
    assert set(fams) == {"a/Foo-7B", "b/Foo-7B", "c/Foo-7B-AWQ"}  # nothing merged on a guess


def test_queue_is_not_duplicated_by_a_rerun(repo_dir):
    first = extract_all(repo_dir)
    second = extract_all(repo_dir)
    assert first.queued > 0 and second.queued == 0 and second.open_items == first.open_items


# --- single rules -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "config, expected",
    [
        ({"max_position_embeddings": 40960}, 40960),
        ({"max_position_embeddings": 131072, "rope_scaling": {"rope_type": "llama3", "factor": 8.0, "original_max_position_embeddings": 8192}}, 131072),
        ({"max_position_embeddings": 32768, "rope_scaling": {"type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}}, 131072),
        ({"max_position_embeddings": 4096, "rope_scaling": {"type": "linear", "factor": 2.0}}, 8192),
        ({"max_position_embeddings": 4096, "rope_scaling": {"type": "dynamic", "factor": 2.0}}, 4096),
        ({}, None),
    ],
)
def test_context_length_follows_rope_scaling(config, expected):
    assert context_length(config)[0] == expected


def test_precision_labels():
    assert precision({"torch_dtype": "bfloat16"}, {})[0] == "bf16"
    assert precision({"quantization_config": {"quant_method": "gptq", "bits": 4}}, {})[0] == "gptq-int4"
    assert precision({"quantization_config": {"quant_method": "bitsandbytes", "load_in_4bit": True}}, {})[0] == "bnb-4bit"
    assert precision({}, {"F8_E4M3": 10, "BF16": 1})[0] == "fp8"


def test_card_figures_and_tools():
    card = "---\nlicense: x\n---\n- Number of Parameters: 8.2B\n- Context Length: 32,768 natively\n"
    assert card_figures(card) == {"parameters": (8.2e9, "- Number of Parameters: 8.2B"), "context_length": (32768.0, "- Context Length: 32,768 natively")}
    assert supports_tools("{% if tools %}...") is True and supports_tools("{{ messages }}") is False and supports_tools(None) is None
    assert stem("Qwen/Qwen3-8B-AWQ") == stem("unsloth/Qwen3-8B-bnb-4bit") == "qwen3-8b"


def test_extract_command(repo_dir):
    from typer.testing import CliRunner

    from migration_eval import cli

    result = CliRunner().invoke(cli.app, ["repository", "extract", "--data-dir", str(repo_dir)])
    assert result.exit_code == 0, result.output
    assert "2 models from 7 repos" in result.output and "[card_vs_files] Qwen/Qwen3-8B" in result.output
    empty = CliRunner().invoke(cli.app, ["repository", "extract", "--data-dir", str(repo_dir / "nothing")])
    assert empty.exit_code == 1 and "run `migration-eval repository sync` first" in empty.output


def test_the_shape_that_sizes_the_kv_cache(repo_dir):
    """MR-8: layers, heads and head size, from config.json; missing for a gated repo."""
    extract_all(repo_dir)
    by_repo = {v.repo: v for m in ("Qwen/Qwen3-8B-Base", "meta-llama/Llama-3.1-8B") for v in load_model(repo_dir, m).variants}
    qwen = by_repo["Qwen/Qwen3-8B"].facts
    assert (qwen["layers"].value, qwen["attention_heads"].value, qwen["kv_heads"].value, qwen["head_dim"].value) == (36, 32, 8, 128)
    gated = by_repo["meta-llama/Llama-3.1-8B"].facts
    assert gated["layers"].value is None and gated["layers"].verification == "missing"


def test_head_size_falls_back_to_hidden_size():
    from migration_eval.repository.facts import shape

    assert shape({"num_hidden_layers": 32, "num_attention_heads": 32, "hidden_size": 4096}) == {
        "layers": 32, "attention_heads": 32, "kv_heads": 32, "head_dim": 128,
    }  # fmt: skip
    assert shape({}) == {"layers": None, "attention_heads": None, "kv_heads": None, "head_dim": None}
