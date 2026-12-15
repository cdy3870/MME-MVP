"""MOD-137: static sizing from recorded traffic."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from migration_eval.cache import ResultCache, cache_key
from migration_eval.gpu.costs import HOURS_PER_MONTH, savings
from migration_eval.gpu.prices import PriceTable
from migration_eval.gpu.sizing import (
    ModelFacts,
    RunCounts,
    build_replay_workload,
    counts_from_cache,
    incumbent_monthly_cost,
    incumbent_targets,
    plan_markdown,
    plan_study,
    replay_benchmark,
    result_constraints,
    Targets,
    block_hashes,
    peak_concurrency,
    prefix_hit_share,
    profile_traffic,
    size_serving,
    starting_point_parameters,
    study_context,
    study_inputs,
)
from migration_eval.models import CallRecord
from migration_eval.models.record import Usage
from migration_eval.models.report import Report
from migration_eval.replay import ReplayResult

# tests/ has no __init__.py files, so pytest puts this directory on sys.path (prepend mode).
from test_gpu_prices import H100

T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)

# Qwen3-8B's config.json, the fields sizing reads.
QWEN3_8B = ModelFacts.from_hf_config(
    "Qwen/Qwen3-8B",
    {"num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "hidden_size": 4096,
     "num_hidden_layers": 36, "max_position_embeddings": 40960},
    parameters_b=8.2,
)  # fmt: skip
L40 = H100.model_copy(update={"gpu": "L40 48GB", "match": ["L40"], "memory_gib": 48, "hourly_usd_low": 0.8, "hourly_usd_high": 1.2})


class WordTokenizer:
    """One token per whitespace-separated word, the same id for the same word."""

    def __init__(self):
        self.vocab: dict[str, int] = {}

    def encode(self, text: str) -> list[int]:
        return [self.vocab.setdefault(word, len(self.vocab)) for word in text.split()]


def record(i: int, start_s: float, end_s: float | None, prompt: str = "hello there", answer: str | None = "hi", max_out: int | None = None) -> CallRecord:
    data = {
        "schema_version": "v0", "id": f"r{i}", "component": "c", "provider": "openai", "model": "m",
        "started_at": (T0 + timedelta(seconds=start_s)).isoformat(),
        "request": {"messages": [{"role": "user", "content": prompt}],
                    **({"parameters": {"max_output_tokens": max_out}} if max_out else {})},
    }  # fmt: skip
    if end_s is not None:
        data["completed_at"] = (T0 + timedelta(seconds=end_s)).isoformat()
    if answer is not None:
        data["response"] = {"status": "success", "text": answer}
    return CallRecord.model_validate(data)


def test_peak_concurrency_sweep():
    # A 0-5, B 2-6, C 5-8: A and C touch at 5 but don't overlap.
    assert peak_concurrency([record(0, 0, 5), record(1, 2, 6), record(2, 5, 8)]) == 2
    assert peak_concurrency([record(0, 0, 10), record(1, 1, 9), record(2, 2, 8)]) == 3
    assert peak_concurrency([record(0, 0, None)]) == 0  # no end time: left out
    assert peak_concurrency([]) == 0


def test_block_hashes_are_chained_and_skip_the_partial_block():
    a = block_hashes(list(range(40)), block_size=16)
    assert len(a) == 2  # 40 tokens: two full blocks, 8 left over
    b = block_hashes([99] + list(range(1, 40)), block_size=16)
    assert a[0] != b[0] and a[1] != b[1]  # second block identical, but its prefix differs


def test_prefix_hit_share():
    system = list(range(32))  # two shared blocks
    prompts = [system + [100 + i] * 16 for i in range(4)]  # plus one unique block each
    # first prompt: 0 of 3 hit; the other three: 2 of 3 each
    assert prefix_hit_share(prompts, block_size=16) == pytest.approx(6 / 12)
    assert prefix_hit_share([[1, 2, 3]], block_size=16) == 0.0


def test_profile_traffic_recounts_with_the_target_tokenizer():
    shared = " ".join(["sys"] * 40)
    records = [
        record(0, 0, 4, prompt=shared + " one", answer="a b c", max_out=200),
        record(1, 1, 3, prompt=shared + " two", answer="a b c d e", max_out=500),
        record(2, 2, 6, prompt="short", answer=None),
    ]
    traffic = profile_traffic(records, WordTokenizer())
    # Without a chat template, "user: " prefixes the text: 1 + 41 tokens.
    assert traffic.prompt_tokens_max == 42
    assert traffic.output_tokens_max == 5 and traffic.output_tokens_requested_max == 500
    assert traffic.peak_concurrency == 3
    assert traffic.prefix_hit_share > 0
    assert any("have no output length" in m for m in traffic.missing)
    assert traffic.length_sources == {"tokenizer": 3}


def test_chat_template_is_used_when_the_tokenizer_has_one():
    class Templated(WordTokenizer):
        def apply_chat_template(self, messages, tools=None, tokenize=True, add_generation_prompt=True):
            return [0, 0, 0] + self.encode(" ".join(m["content"] for m in messages))

    traffic = profile_traffic([record(0, 0, 1, prompt="a b")], Templated())
    assert traffic.prompt_tokens_max == 5


def _traffic(concurrency: int, prompt_max: int = 1000, out_req: int = 512):
    records = [record(i, 0, 10, prompt=" ".join(["w"] * prompt_max), max_out=out_req) for i in range(concurrency)]
    return profile_traffic(records, WordTokenizer())


def test_size_serving_picks_the_cheapest_fit():
    sizing = size_serving(_traffic(64), QWEN3_8B, PriceTable(prices=[H100, L40]))
    assert sizing.gpu.gpu == "L40 48GB" and sizing.count == 1
    s = sizing.settings
    assert s.source == "sized" and s.max_model_len == 1536  # 1001 + 512 = 1513, rounded up to 256
    assert s.max_num_seqs == 64 and s.tensor_parallel_size is None
    assert s.enable_prefix_caching is True  # identical prompts
    assert sizing.kv_cache_gib.low <= sizing.kv_cache_gib.high
    assert sizing.monthly_cost.unit == "USD/month"
    assert set(sizing.reasons) >= {"max_model_len", "gpu", "max_num_seqs", "enable_prefix_caching"}


def test_size_serving_goes_to_more_gpus_or_reports_no_fit():
    heavy = _traffic(128, prompt_max=8000, out_req=2000)  # ~176 GiB of KV cache: 8 L40s
    sizing = size_serving(heavy, QWEN3_8B, PriceTable(prices=[L40]))
    assert sizing.count > 1 and sizing.settings.tensor_parallel_size == sizing.count
    none = size_serving(heavy, QWEN3_8B, PriceTable(prices=[L40]), tp_sizes=(1,))
    assert none.gpu is None and any("no priced GPU type fits" in m for m in none.missing)
    capped = size_serving(_traffic(64), QWEN3_8B, PriceTable(prices=[L40]), Targets(max_monthly_cost_usd=100))
    assert capped.gpu is None and any("within $100/month" in m for m in capped.missing)


def test_starting_point_parameters_leave_defaults_out():
    params = starting_point_parameters(size_serving(_traffic(8), QWEN3_8B, PriceTable(prices=[L40])).settings)
    assert params["max_num_seqs"] == 8 and params["dtype"] == "bfloat16"
    assert "enable_chunked_prefill" not in params and "tensor_parallel_size" not in params


def test_study_context_has_the_facts_the_tuner_reads():
    context = study_context(_traffic(8), QWEN3_8B, gpu_memory_gib=48, compute_capability=8.9)
    facts = context["facts"]
    assert facts["kv_bytes_per_token"] == 2 * 36 * 8 * 128 * 2
    assert facts["longest_request_tokens"] == 1001 + 512 and facts["peak_concurrency"] == 8
    assert facts["compute_capability"] == 8.9
    assert "compute_capability" not in study_context(_traffic(8), QWEN3_8B, gpu_memory_gib=48)["facts"]


# --- lengths from a migration-eval run ---------------------------------------------------------


def _with_usage(r: CallRecord, input_tokens: int, output_tokens: int) -> CallRecord:
    return r.model_copy(update={"usage": Usage(input_tokens=input_tokens, output_tokens=output_tokens)})


def test_run_counts_come_first_and_scale_the_rest():
    """The run replayed two of three records on the target model. Its counts are used for
    those; the third (the longest) is the source's usage x the measured ratio (1.2)."""
    records = [
        _with_usage(record(0, 0, 4, prompt="a b"), 100, 50),
        _with_usage(record(1, 1, 3, prompt="c d"), 200, 80),
        _with_usage(record(2, 2, 6, prompt="e f"), 1000, 300),
    ]
    run = {"r0": RunCounts(input_tokens=120, output_tokens=60), "r1": RunCounts(input_tokens=240, output_tokens=96)}
    traffic = profile_traffic(records, run_counts=run)
    assert traffic.length_sources == {"run": 2, "scaled usage": 1}
    assert traffic.prompt_tokens_max == 1200  # 1000 x 1.2: the longest request wasn't in the sample
    assert traffic.output_tokens_max == 360
    assert traffic.prefix_hit_share is None and any("no tokenizer" in m for m in traffic.missing)
    sizing = size_serving(traffic, QWEN3_8B, PriceTable(prices=[L40]))
    assert sizing.settings.enable_prefix_caching is None
    assert "unknown" in sizing.reasons["enable_prefix_caching"]
    assert "prefix_share" not in study_context(traffic, QWEN3_8B, gpu_memory_gib=48)["facts"]


def test_tokenizer_fills_in_where_the_run_has_no_count():
    records = [record(0, 0, 4, prompt="a b c"), record(1, 1, 3, prompt="d e f g")]
    traffic = profile_traffic(records, WordTokenizer(), run_counts={"r0": RunCounts(input_tokens=500)})
    assert traffic.length_sources == {"run": 1, "tokenizer": 1}
    assert traffic.prompt_tokens_max == 500 and traffic.prefix_hit_share is not None


def test_nothing_to_count():
    with pytest.raises(ValueError, match="no prompt length"):
        profile_traffic([record(0, 0, 1)])  # no usage, no run counts, no tokenizer


def test_counts_from_the_runs_result_cache(tmp_path):
    records = [record(0, 0, 1, prompt="hello"), record(1, 0, 1, prompt="other")]
    cache = ResultCache(tmp_path)
    cache.put(
        cache_key("together", "Qwen/Qwen3-8B", records[0].request),
        ReplayResult(text="hi", tool_calls=None, input_tokens=42, output_tokens=7, latency_ms=100.0, error=None),
    )
    counts = counts_from_cache(records, cache, "together", "Qwen/Qwen3-8B")
    assert counts == {"r0": RunCounts(input_tokens=42, output_tokens=7)}
    assert counts_from_cache(records, cache, "openai", "gpt-4o") == {}


# --- the incumbent, from the migration-eval report ---------------------------------------------

EXAMPLE_REPORT = Path(__file__).resolve().parents[2] / "schema" / "examples" / "report" / "valid" / "support_bot_all_verdicts.json"


def _report(target_verdict: str = "safe_to_swap") -> Report:
    data = json.loads(EXAMPLE_REPORT.read_text())  # incumbent: openai/gpt-4o, p95 2100 ms, $0.0075
    data["candidates"][0].update({"provider": "together", "model": "Qwen/Qwen3-8B", "verdict": target_verdict})
    return Report.model_validate(data)


def test_incumbent_targets_and_latency_limit():
    inc = incumbent_targets(_report(), target_model="Qwen/Qwen3-8B")
    assert (inc.provider, inc.model, inc.latency_p95_s) == ("openai", "gpt-4o", 2.1)
    assert inc.target == "together/Qwen/Qwen3-8B" and inc.target_verdict == "safe_to_swap"
    assert result_constraints(inc) == [{"metric": "request_latency_p95", "max": 2.1, "name": "latency_p95_vs_incumbent"}]
    assert result_constraints(inc, slack=1.1)[0]["max"] == 2.31


def test_target_missing_or_unsafe_is_noted():
    assert any("didn't include" in n for n in incumbent_targets(_report(), target_model="Llama-3-8B").notes)
    unsafe = incumbent_targets(_report("do_not_swap"), target_model="qwen3-8b")
    assert any("tuning can't fix the model choice" in n for n in unsafe.notes)


def test_incumbent_monthly_cost_and_savings():
    records = [record(i, i * 360, i * 360) for i in range(101)]  # 101 requests over exactly 10 hours
    cost = incumbent_monthly_cost(incumbent_targets(_report()), records)
    assert cost.low == pytest.approx(101 / 10 * HOURS_PER_MONTH * 0.0075)
    sizing = size_serving(_traffic(8), QWEN3_8B, PriceTable(prices=[L40]))
    monthly, annual = savings(cost, sizing.monthly_cost)
    assert monthly.high == pytest.approx(cost.low - sizing.monthly_cost.low)
    assert incumbent_monthly_cost(incumbent_targets(_report()), records[:2]) is None  # under 10 minutes


def test_study_inputs_for_the_tuner():
    sizing = size_serving(_traffic(8), QWEN3_8B, PriceTable(prices=[L40]))
    inc = incumbent_targets(_report(), target_model="Qwen/Qwen3-8B")
    inputs = study_inputs(sizing, inc, context_path="context.json")
    assert inputs["starting_points"][0]["name"] == "sized"
    assert inputs["starting_points"][0]["parameters"]["max_num_seqs"] == 8
    assert inputs["optimization"]["result_constraints"][0]["max"] == 2.1
    assert inputs["diagnosis"] == {"enabled": True, "context": "context.json"}
    context = study_context(_traffic(8), QWEN3_8B, gpu_memory_gib=48, incumbent=inc)
    assert context["incumbent"]["latency_p95_s"] == 2.1
    assert set(study_inputs(sizing)) == {"starting_points"}


# --- `migration-eval gpu size` -------------------------------------------------------------------

QWEN3_CONFIG = {"num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "hidden_size": 4096,
                "num_hidden_layers": 36, "max_position_embeddings": 40960}  # fmt: skip


def _records_file(tmp_path, n=40):
    records = [_with_usage(record(i, i * 60, i * 60 + 30, prompt="w " * 50, max_out=400), 900, 200) for i in range(n)]
    path = tmp_path / "records.jsonl"
    path.write_text("".join(r.model_dump_json(by_alias=True, exclude_none=True) + "\n" for r in records))
    return path


def test_plan_study_without_a_report_or_profile():
    records = [_with_usage(record(i, i * 60, i * 60 + 30, prompt="w " * 50, max_out=400), 900, 200) for i in range(40)]
    plan = plan_study(records, "c", QWEN3_8B, PriceTable(prices=[H100, L40]), tokenizer=WordTokenizer())
    assert plan.sizing.gpu.gpu == "L40 48GB" and plan.incumbent is None and plan.monthly_savings is None
    assert [p["name"] for p in plan.study_inputs["starting_points"]] == ["sized"]
    assert "optimization" not in plan.study_inputs  # no incumbent: no latency limit
    text = plan_markdown(plan)
    assert "1 x L40 48GB" in text and "estimates" in text


def test_gpu_size_command(tmp_path):
    from typer.testing import CliRunner

    from migration_eval.cli import app

    (tmp_path / "config.json").write_text(json.dumps(QWEN3_CONFIG))
    report = tmp_path / "report.json"
    report.write_text(_report().model_dump_json(by_alias=True))
    out = tmp_path / "plan"
    result = CliRunner().invoke(app, [
        "gpu", "size", str(_records_file(tmp_path)), "--component", "c",
        "--model-config", str(tmp_path / "config.json"), "--model", "Qwen/Qwen3-8B", "--parameters-b", "8.2",
        "--report", str(report), "--out", str(out),
    ])  # fmt: skip
    assert result.exit_code == 0, result.output
    study = yaml.safe_load((out / "study_inputs.yaml").read_text())
    assert study["optimization"]["result_constraints"][0]["max"] == 2.1  # the incumbent's p95
    assert study["diagnosis"]["context"] == str((out / "context.json").resolve())
    context = json.loads((out / "context.json").read_text())
    assert context["incumbent"]["model"] == "gpt-4o" and "kv_bytes_per_token" in context["facts"]
    plan = json.loads((out / "sizing.json").read_text())
    assert plan["traffic"]["length_sources"] == {"usage (unscaled)": 40}  # no run counts, no tokenizer
    assert any("not the target's" in m for m in plan["traffic"]["missing"])
    assert "Against today: openai/gpt-4o" in (out / "plan.md").read_text()


def test_gpu_size_needs_cache_dir_and_provider_together(tmp_path):
    from typer.testing import CliRunner

    from migration_eval.cli import app

    (tmp_path / "config.json").write_text(json.dumps(QWEN3_CONFIG))
    result = CliRunner().invoke(app, [
        "gpu", "size", str(_records_file(tmp_path)), "-c", "c", "--model-config", str(tmp_path / "config.json"),
        "--model", "Qwen/Qwen3-8B", "--parameters-b", "8.2", "--cache-dir", str(tmp_path),
    ])  # fmt: skip
    assert result.exit_code != 0 and "--cache-dir" in result.output


# --- the replay workload -------------------------------------------------------------------------


def test_replay_workload_samples_once_and_keeps_the_pacing():
    records = [record(i, i * 60, i * 60 + 5, prompt=f"q{i}", max_out=100) for i in range(30)]
    work = build_replay_workload(records, "Qwen/Qwen3-8B", sample=10, seed=1)
    assert len(work.items) == 10
    assert work.items[0]["offset_s"] == 0 and all(a["offset_s"] <= b["offset_s"] for a, b in zip(work.items, work.items[1:]))
    assert work.items[0]["body"]["model"] == "Qwen/Qwen3-8B" and work.items[0]["body"]["messages"][0]["role"] == "user"
    # The span (up to 29 minutes) is sped up to fit in 5 minutes.
    assert work.speed == pytest.approx(max(1.0, work.span_s / 300))
    again = build_replay_workload(records, "Qwen/Qwen3-8B", sample=10, seed=1)
    assert again.items == work.items  # same seed, same sample
    assert build_replay_workload(records, "m", sample=10, speed=2.0).speed == 2.0
    bench = replay_benchmark("Qwen/Qwen3-8B", "/w.jsonl", work)
    assert bench["benchmark_type"] == "replay" and bench["max_seconds"] >= 60


def test_gpu_size_writes_the_replay_workload(tmp_path):
    from typer.testing import CliRunner

    from migration_eval.cli import app

    (tmp_path / "config.json").write_text(json.dumps(QWEN3_CONFIG))
    out = tmp_path / "plan"
    result = CliRunner().invoke(app, [
        "gpu", "size", str(_records_file(tmp_path)), "-c", "c", "--model-config", str(tmp_path / "config.json"),
        "--model", "Qwen/Qwen3-8B", "--parameters-b", "8.2", "--replay-sample", "20", "--out", str(out),
    ])  # fmt: skip
    assert result.exit_code == 0, result.output
    lines = (out / "workload.jsonl").read_text().splitlines()
    assert len(lines) == 20 and "offset_s" in json.loads(lines[0])
    assert (out / "workload.jsonl").stat().st_mode & 0o077 == 0  # owner only: partner data
    bench = yaml.safe_load((out / "study_inputs.yaml").read_text())["benchmark"]
    assert bench["replay_workload"] == str((out / "workload.jsonl").resolve())
    assert "workload" not in json.loads((out / "sizing.json").read_text())  # not copied into sizing.json
