"""GPU-free tests for the MOD-136 benchmark harness (scripts/gpu_serve_sim.py, scripts/vllm_bench.py):
the workload, request status handling, and the numbers that end up in the summary."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import gpu_serve_sim as sim  # noqa: E402
import vllm_bench as bench  # noqa: E402
import vllm_profile as prof  # noqa: E402
import vllm_quality_check as quality  # noqa: E402
import vllm_trace_p99 as trace  # noqa: E402

MIX = (0.7, 0.2, 0.1)


# --- workload --------------------------------------------------------------------------------


def test_scaled_workload_unchanged():
    """The default (scaled) workload draws exactly what it did before --unscaled existed."""
    reqs = sim.make_workload(40, 0, 1.0, MIX, 8192)
    head = [(r.cls, round(r.t_arrive, 6), r.ctx, r.cached, r.out) for r in reqs[:6]]
    assert head == [
        ("chat", 0.679932, 1433, 368, 189),
        ("chat", 1.699529, 594, 160, 172),
        ("chat", 1.719336, 813, 224, 212),
        ("agent", 1.721605, 2245, 1104, 89),
        ("chat", 2.271948, 2161, 624, 197),
        ("chat", 3.901888, 902, 128, 203),
    ]
    assert (sum(r.ctx for r in reqs), sum(r.cached for r in reqs), sum(r.out for r in reqs)) == (95908, 24928, 8156)


def test_unscaled_workload_is_full_size():
    reqs = sim.make_workload(3000, 0, 4.0, MIX, 8192, unscaled=True)
    assert reqs == sim.make_workload(3000, 0, 4.0, MIX, 0, unscaled=True)  # max_len plays no part
    for r in reqs:
        cap = sim.CLASS_SPEC[r.cls][2]
        assert sim.UNSCALED_MIN_CTX <= r.ctx <= cap
        assert r.cached % sim.BLOCK == 0 and 0 <= r.cached < r.ctx  # at least one token to prefill
        assert r.out >= 1
    by_cls = {c: [r for r in reqs if r.cls == c] for c in sim.CLASS_SPEC}
    assert abs(len(by_cls["chat"]) / len(reqs) - 0.7) < 0.03
    # Nearly every doc and about half the agents are longer than Qwen3-8B's 40,960 window.
    assert sum(r.ctx + r.out > 40960 for r in by_cls["doc"]) / len(by_cls["doc"]) > 0.95
    assert 0.35 < sum(r.ctx + r.out > 40960 for r in by_cls["agent"]) / len(by_cls["agent"]) < 0.65
    assert not any(r.ctx + r.out > 40960 for r in by_cls["chat"])
    assert max(r.ctx for r in by_cls["doc"]) > 131072  # some exceed even the YaRN window


def test_window_workload_fills_the_window():
    reqs = sim.make_window_workload(0, 4.0, MIX, 180)
    assert reqs == sim.make_window_workload(0, 4.0, MIX, 180)
    assert all(r.t_arrive <= 180 for r in reqs)
    assert abs(len(reqs) - 4.0 * 180) < 0.15 * 4.0 * 180
    assert reqs[-1].t_arrive > 170  # didn't run out of drawn requests before the window ended


# --- serve(): statuses, gaps, drain ----------------------------------------------------------


def _chunk(tokens: int) -> bytes:
    return f"data: {json.dumps({'choices': [{'token_ids': list(range(tokens))}]})}\n".encode()


class FakeResponse:
    def __init__(self, status: int = 200, chunks=(), delay: float = 0.0, body: str = ""):
        self.status, self.chunks, self.delay, self.body = status, list(chunks), delay, body

    async def text(self) -> str:
        return self.body

    @property
    def content(self):
        async def stream():
            for c in self.chunks:
                await asyncio.sleep(self.delay)
                yield c
        return stream()


class FakeSession:
    def __init__(self, plan: dict[int, FakeResponse]):
        self.plan, self.headers = plan, []

    def post(self, url, json, headers):
        self.headers.append(headers)
        response = self.plan[int(headers["X-Request-Id"].split("-")[1])]

        class Ctx:
            async def __aenter__(self):
                return response

            async def __aexit__(self, *exc):
                return False

        return Ctx()


def test_serve_marks_ok_rejected_and_unfinished():
    reqs = [sim.Request(i, "chat", 0.0, 64, 16, 3) for i in range(3)]
    done = [_chunk(1), _chunk(1), _chunk(1), b"data: [DONE]\n"]
    session = FakeSession({
        0: FakeResponse(chunks=done, delay=0.05),
        1: FakeResponse(status=400, body="This model's maximum context length is 40960 tokens"),
        2: FakeResponse(chunks=done, delay=5.0),  # still going at the drain timeout
    })
    wall = asyncio.run(sim.serve(session, "http://x", "m", reqs, vocab=1000, seed=0, drain_timeout=0.5))

    ok, rejected, unfinished = reqs
    assert ok.status == "ok" and ok.generated == 3 and ok.t_first is not None and ok.t_done is not None
    assert 0.03 < ok.max_gap < 0.5
    assert rejected.status == "rejected" and "maximum context length" in rejected.error
    assert unfinished.status == "unfinished" and unfinished.t_done is None
    assert wall < 2.0
    assert [h["X-Request-Id"] for h in session.headers] == ["req-0", "req-1", "req-2"]


def test_serve_other_http_errors_are_errors():
    reqs = [sim.Request(0, "chat", 0.0, 64, 0, 3)]
    asyncio.run(sim.serve(FakeSession({0: FakeResponse(status=500, body="boom")}), "http://x", "m", reqs, 1000, 0))
    assert reqs[0].status == "error"


# --- client metrics --------------------------------------------------------------------------


def _done(i, ttft, tpot_ms, out=11, gap=0.2, cls="chat"):
    r = sim.Request(i, cls, 0.0, 100, 0, out)
    r.t_first, r.generated, r.status, r.max_gap = ttft, out, "ok", gap
    r.t_done = ttft + tpot_ms / 1000 * (out - 1)
    return r


def test_bench_metrics_counts_and_goodput():
    reqs = [
        _done(0, 1.0, 50),  # good
        _done(1, 6.0, 50),  # TTFT over 5 s
        _done(2, 1.0, 150),  # TPOT over 100 ms
        _done(3, 2.0, 80, cls="agent"),  # good
    ]
    rejected = sim.Request(4, "doc", 0.0, 150000, 0, 500)
    rejected.status, rejected.error = "rejected", "HTTP 400: too long"
    unfinished = sim.Request(5, "agent", 0.0, 40000, 0, 150)
    unfinished.status, unfinished.generated = "unfinished", 7
    m = bench.bench_metrics([*reqs, rejected, unfinished], wall=10.0, cache=(30, 100))

    assert (m["requests"], m["completed"], m["rejected"], m["unfinished"], m["error"]) == (6, 4, 1, 1, 0)
    assert m["goodput_req_per_s"] == pytest.approx(0.2)
    assert m["req_per_s"] == pytest.approx(0.4)
    assert m["output_tok_per_s"] == pytest.approx((4 * 11 + 7) / 10)  # partial output counts as work
    assert m["ttft_ms"]["p50"] == pytest.approx(1500)
    assert m["tpot_ms"]["p99"] == pytest.approx(150, rel=0.05)
    assert m["max_gap_ms"]["p99"] == pytest.approx(200)
    assert m["prefix_cache_hit_rate"] == pytest.approx(0.3)
    assert m["by_class"]["doc"] == {"sent": 1, "completed": 0, "rejected": 1, "unfinished": 0, "ttft_ms_p95": pytest.approx(math.nan, nan_ok=True)}
    assert m["by_class"]["agent"]["completed"] == 1 and m["by_class"]["agent"]["unfinished"] == 1


def test_request_row_for_each_status():
    row = bench.request_row(_done(0, 1.0, 50))
    assert row["status"] == "ok" and row["ttft_ms"] == 1000.0 and row["tpot_ms"] == 50.0 and row["max_gap_ms"] == 200.0
    rej = sim.Request(1, "doc", 0.0, 150000, 0, 500)
    rej.status, rej.error = "rejected", "HTTP 400"
    row = bench.request_row(rej)
    assert row["ttft_ms"] is None and row["e2e_s"] is None and row["error"] == "HTTP 400"


# --- vLLM /metrics and server log -------------------------------------------------------------

METRICS_TEXT = """\
# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="Qwen/Qwen3-8B"} 12.0
vllm:num_requests_waiting{engine="0",model_name="Qwen/Qwen3-8B"} 30.0
vllm:kv_cache_usage_perc{engine="0",model_name="Qwen/Qwen3-8B"} 0.875
vllm:num_preemptions_total{engine="0",model_name="Qwen/Qwen3-8B"} 4.0
vllm:prefix_cache_hits_total{engine="0",model_name="Qwen/Qwen3-8B"} 300.0
vllm:prefix_cache_queries_total{engine="0",model_name="Qwen/Qwen3-8B"} 1000.0
vllm:request_queue_time_seconds_bucket{engine="0",le="0.5",model_name="Qwen/Qwen3-8B"} 3.0
vllm:request_queue_time_seconds_sum{engine="0",model_name="Qwen/Qwen3-8B"} 40.0
vllm:request_queue_time_seconds_count{engine="0",model_name="Qwen/Qwen3-8B"} 10.0
vllm:request_queue_time_seconds_created{engine="0",model_name="Qwen/Qwen3-8B"} 1.7e9
vllm:generation_tokens_total{engine="0",model_name="Qwen/Qwen3-8B"} 5e3
vllm:generation_tokens_total{engine="1",model_name="Qwen/Qwen3-8B"} 1e3
"""


def test_parse_prometheus():
    m = bench.parse_prometheus(METRICS_TEXT)
    assert bench.metric(m, "vllm:num_requests_running") == 12
    assert bench.metric(m, "vllm:num_preemptions") == 4  # _total suffix found
    assert bench.metric(m, "vllm:generation_tokens") == 6000  # summed over label sets
    assert "vllm:request_queue_time_seconds_bucket" not in m and "vllm:request_queue_time_seconds_created" not in m
    assert bench.metric(m, "vllm:missing") is None and bench.metric(None, "x") is None


def test_server_metrics_deltas_and_series():
    before = bench.parse_prometheus(METRICS_TEXT)
    after = dict(before)
    after.update({
        "vllm:num_preemptions_total": 10.0,
        "vllm:prefix_cache_hits_total": 800.0,
        "vllm:prefix_cache_queries_total": 2000.0,
        "vllm:request_queue_time_seconds_sum": 100.0,
        "vllm:request_queue_time_seconds_count": 30.0,
    })
    series = [bench.timeseries_row(t, before) for t in (1.0, 2.0)]
    series[1]["kv_cache_usage"], series[1]["waiting"] = 0.99, 55.0
    s = bench.server_metrics(before, after, series)
    assert s["preemptions"] == 6
    assert s["prefix_cache_hit_rate"] == pytest.approx(0.5)
    assert s["queue_s_mean"] == pytest.approx(3.0)
    assert s["prefill_s_mean"] is None  # histogram not exposed
    assert s["kv_cache_usage_max"] == pytest.approx(0.99) and s["waiting_max"] == 55
    assert bench.server_metrics(None, None, [])["preemptions"] is None


def test_parse_server_log():
    log = """\
(EngineCore pid=12141) INFO 11-17 04:20:54 [model_runner.py:428] Model loading took 15.27 GiB memory and 13.948443 seconds
(EngineCore pid=1117) INFO 11-17 04:17:37 [gpu_worker.py:772] Available KV cache memory: 27.1 GiB
(EngineCore pid=12141) INFO 11-17 04:21:03 [kv_cache_utils.py:1147] GPU KV cache size: 197,728 tokens, Maximum concurrency for 8,192 tokens per request: 24.14x
(EngineCore pid=12141) INFO 11-17 04:21:11 [core.py:405] init engine (profile, create kv cache, warmup model) took 16.06 s (compilation: 0.44 s)
"""
    assert bench.parse_server_log(log) == {
        "weights_gib": 15.27, "weight_load_s": pytest.approx(13.948443), "kv_cache_gib": 27.1,
        "kv_cache_tokens": 197728, "engine_init_s": 16.06,
    }
    assert set(bench.parse_server_log("nothing here").values()) == {None}


# --- gains and noise --------------------------------------------------------------------------


def test_compare_direction_and_noise():
    up = bench.compare(1.5, [1.0, 1.1, 0.9], higher_is_better=True)
    assert up["before"] == pytest.approx(1.0) and up["gain_pct"] == pytest.approx(50) and up["beats_noise"] is True
    small = bench.compare(1.05, [1.0, 1.1, 0.9], higher_is_better=True)
    assert small["beats_noise"] is False  # within the 0.2 spread
    down = bench.compare(800, [1000, 1000], higher_is_better=False)  # latency fell: a gain
    assert down["gain_pct"] == pytest.approx(20) and down["beats_noise"] is True
    assert bench.compare(800, [1000], higher_is_better=False)["beats_noise"] is None  # one baseline: unknown
    assert bench.compare(None, [1.0], True) is None and bench.compare(1.0, [math.nan], True) is None


def _result(name, config, rate, goodput, ttft_p99, flags=()):
    return {
        "name": name, "config": config, "description": "", "flags": list(flags), "rate": rate, "repeat": 1,
        "expected_rejected": 2,
        "bench": {
            "requests": 10, "completed": 8, "rejected": 2, "unfinished": 0, "goodput_req_per_s": goodput,
            "output_tok_per_s": 100.0, "ttft_ms": {"p50": 100.0, "p99": ttft_p99},
            "tpot_ms": {"p50": 40.0, "p99": 60.0}, "max_gap_ms": {"p50": 50.0, "p99": 300.0},
        },
        "server": {"preemptions": 0},
    }


def test_summary_compares_with_baselines_at_the_same_rate(tmp_path):
    args = bench.parse_args(["--group", "row3", "--rate", "4"])
    reference = {"results": [
        _result("baseline-r1", "baseline", 4.0, 1.0, 9000),
        _result("baseline-r2", "baseline", 4.0, 1.1, 9500),
        _result("baseline@2", "baseline", 2.0, 5.0, 100),  # other rate: ignored
    ]}
    ref_path = tmp_path / "ref.json"
    ref_path.write_text(json.dumps(reference))
    results = [_result("seqs-64", "seqs-64", 4.0, 1.6, 4000, ["--max-num-seqs", "64"])]
    text = bench.write_summary(results, tmp_path, args, bench.load_references([ref_path]))

    g = results[0]["gains"]
    assert g["goodput_req_per_s"]["before"] == pytest.approx(1.05) and g["goodput_req_per_s"]["beats_noise"] is True
    assert g["ttft_ms.p99"]["gain_pct"] > 0  # lower TTFT = positive gain
    assert g["tpot_ms.p99"]["beats_noise"] is False  # identical to the baselines
    assert "## Against the baseline" in text and "1.05 → 1.60 (+52%, real)" in text
    assert results[0]["rejected_change"] == {"before": 2.0, "after": 2}
    assert "| seqs-64 | `--max-num-seqs 64` | 2 → 2 | 1.05 → 1.60" in text  # same window: no change shown
    assert json.loads((tmp_path / "summary.json").read_text())["results"][0]["gains"]


def test_gains_table_shows_the_change_in_rejections(tmp_path):
    args = bench.parse_args(["--group", "row1", "--rate", "4"])
    base = [_result(f"baseline-r{i}", "baseline", 4.0, 1.0, 9000) for i in (1, 2)]
    for b in base:
        b["bench"]["rejected"] = 143
    small = _result("maxlen-8k", "maxlen-8k", 4.0, 1.4, 5000, ["--max-model-len", "8192"])
    small["bench"]["rejected"] = 210
    big = _result("maxlen-131k-yarn", "maxlen-131k-yarn", 4.0, 0.8, 12000, ["--max-model-len", "131072"])
    big["bench"]["rejected"] = 45
    text = bench.write_summary([small, big], tmp_path, args, base)
    assert "| run | setting | rejected | goodput/s |" in text
    assert "| 143 → 210 (+67) | 1.00 → 1.40" in text and "| 143 → 45 (-98) |" in text
    saved = json.loads((tmp_path / "summary.json").read_text())["results"]
    assert saved[0]["rejected_change"] == {"before": 143.0, "after": 210}
    assert bench.rejected_change({"bench": {"rejected": 3}}, []) is None and bench._rejected_cell(None) == "–"


def test_summary_survives_failed_runs(tmp_path):
    args = bench.parse_args(["--group", "row2"])
    text = bench.write_summary([{"name": "mem-0.95", "config": "mem-0.95", "description": "", "flags": [],
                                 "rate": 2.0, "repeat": 1, "error": "vLLM server exited during startup"}],
                               tmp_path, args, [])
    assert "error: vLLM server exited during startup" in text


def _profile_and_assess(mig="N/A", mps=None):
    gpu = {"max_sm_clock_mhz": 2490, "power_limit_w": 300.0, "max_power_limit_w": 300.0, "persistence_mode": True,
           "compute_mode": "Default", "mig_mode": None if mig == "N/A" else mig == "on",
           "mig_mode_pending": None if mig == "N/A" else mig == "on", "mig_devices": None if mig == "N/A" else 0}
    profile = {"snapshot": {"gpus": [gpu]},
               "host": {"numa": {"nodes": [{"id": 0, "cpus": [0, 1]}, {"id": 1, "cpus": [2, 3]}]}, "mps_processes": mps}}
    assess = {"usage": [{"sm_clock_mhz": {"mean": 2400.0, "min": 2200.0, "max": 2490.0, "p50": 2410.0}}],
              "topology": {"gpus_by_numa_node": {"0": [0]}, "serving_cpus_outside_gpu_numa": [4242]}}
    return profile, assess


def test_machine_readings_records_rows_8_10_12():
    m = bench.machine_readings(*_profile_and_assess(mps=["nvidia-cuda-mps-control"]))
    assert m["sm_clock_mhz"] == {"mean": 2400.0, "min": 2200.0, "max": 2490.0}
    assert m["power_limit_w"] == [300.0] and m["persistence_mode"] == [True]
    assert m["numa_nodes"] == 2 and m["gpus_by_numa_node"] == {"0": [0]} and m["serving_pids_outside_gpu_numa"] == [4242]
    assert m["compute_mode"] == ["Default"] and m["mps_processes"] == ["nvidia-cuda-mps-control"]
    assert m["mig_mode"] == [None] and m["mig_devices"] == [None]


def test_machine_readings_without_host_or_topology():
    m = bench.machine_readings({"snapshot": {"gpus": [{}]}}, {"usage": []})
    assert m["numa_nodes"] is None and m["mps_processes"] is None and m["gpus_by_numa_node"] is None
    assert m["sm_clock_mhz"] == {"mean": None, "min": None, "max": None}


def test_summary_has_machine_table(tmp_path):
    args = bench.parse_args(["--group", "baseline"])
    r = _result("baseline", "baseline", 2.0, 1.0, 1000)
    profile, assess = _profile_and_assess(mig="off", mps=[])
    r["capture"] = {"machine": bench.machine_readings(profile, assess), "gpu_util_pct": {"mean": 90.0},
                    "memory_used_mib_max": 1, "memory_headroom_pct": 1, "power_w": {"mean": 1, "p95": 1},
                    "sm_clock_mhz_mean": 2400.0, "throttle_fraction": None, "findings": [],
                    "serving": {"max_num_seqs": 256, "gpu_memory_utilization": 0.9, "quantization": None,
                                "enable_prefix_caching": True}}
    text = bench.write_summary([r], tmp_path, args, [])
    assert "## machine readings (rows 8, 10, 12" in text
    row = next(line for line in text.splitlines() if line.startswith("| baseline | 2400 / 2200 / 2490"))
    assert "| 300 / 300 | on | 2 | 0: [0] | 4242 | Default | none | off | 0 |" in row


def test_machine_table_skips_runs_without_capture():
    assert bench.machine_table([{"name": "x", "error": "boom"}]) == []


# --- configs and runs -------------------------------------------------------------------------


def test_build_runs_names_rates_and_repeats():
    runs = bench.build_runs(bench.parse_args(["--group", "baseline", "--rate", "1", "4", "--repeat", "2"]))
    assert [r["name"] for r in runs] == ["baseline@1-r1", "baseline@1-r2", "baseline@4-r1", "baseline@4-r2"]
    assert {r["config"] for r in runs} == {"baseline"}

    runs = bench.build_runs(bench.parse_args(
        ["--group", "row4", "--with-baseline", "--config", 'combined=--max-num-seqs 64 --quantization fp8']))
    assert [r["name"] for r in runs] == ["baseline", "no-prefix-cache", "combined"]
    assert runs[2]["flags"] == ["--max-num-seqs", "64", "--quantization", "fp8"] and runs[0]["rate"] == 2.0

    assert bench.build_runs(bench.parse_args([]))[0]["rate"] == 1.2  # quick group keeps its old default
    with pytest.raises(SystemExit):
        bench.build_runs(bench.parse_args(["--group", "row3", "--only", "seqs-999"]))


def test_flag_value_takes_the_last():
    flags = ["--port", "8000", *bench.MOD136_FLAGS, "--max-model-len", "8192"]
    assert bench.flag_value(flags, "--max-model-len") == "8192"
    assert bench.flag_value(bench.MOD136_FLAGS, "--max-model-len") == "40960"
    assert bench.flag_value(["--max-model-len=131072"], "--max-model-len") == "131072"
    assert bench.flag_value([], "--max-model-len") is None


def test_mod136_groups_are_one_change_from_the_baseline():
    for group, configs in bench.GROUPS.items():
        if group in ("quick", "baseline"):
            continue
        for name, (_, flags) in configs.items():
            assert flags, f"{group}/{name} changes nothing"
            assert bench.flag_value(["--port", "1", *bench.MOD136_FLAGS, *flags], "--max-model-len") is not None
    overrides = json.loads(bench.YARN_131K)
    yarn = overrides["rope_parameters"]
    assert yarn["factor"] * yarn["original_max_position_embeddings"] == 131072
    assert overrides["max_position_embeddings"] == 131072  # vLLM reads the window from this for YaRN


# --- choosing rates and the combined config ------------------------------------------------------


def _sat(rate, goodput, config="baseline"):
    return {"config": config, "rate": rate, "bench": {"goodput_req_per_s": goodput}}


def test_pick_rates_finds_the_knee():
    results = [_sat(0.5, 0.5), _sat(1, 1.0), _sat(2, 1.9), _sat(4, 2.0), _sat(4, 2.2), _sat(8, 1.4)]
    picked = bench.pick_rates(results)
    assert picked["near"] == 2 and picked["over"] == 4  # 1.9 >= 0.9 * 2.1 (mean of the two 4s)
    assert picked["goodput_by_rate"][4] == pytest.approx(2.1) and picked["note"] is None


def test_pick_rates_warns_when_never_saturated():
    picked = bench.pick_rates([_sat(1, 1.0), _sat(2, 2.0), _sat(4, 4.0)])
    assert picked["near"] == 4 and picked["over"] == 8 and "still rising" in picked["note"]
    with pytest.raises(ValueError):
        bench.pick_rates([_sat(1, None)])


def _row(config, gain_pct, beats_noise):
    return {"config": config, "gains": {"goodput_req_per_s": {"gain_pct": gain_pct, "beats_noise": beats_noise}}}


def test_pick_combined_best_real_gain_per_row():
    results = [
        _row("maxlen-8k", 80, True),  # row 1 never picked
        _row("seqs-32", 10, True), _row("seqs-64", 25, True), _row("seqs-128", 40, False),  # 128 is noise
        _row("no-prefix-cache", -30, True),  # worse
        _row("fp8-weights", 30, True), _row("fp8-both", 50, True),
        _row("batched-8192", 12, True),
    ]
    q = {"baseline": {"accuracy": 0.90}, "fp8-weights": {"accuracy": 0.89, "agree_with_baseline": 0.97},
         "fp8-both": {"accuracy": 0.85, "agree_with_baseline": 0.96}}
    picked = bench.pick_combined(results, q)
    assert picked["picked"] == {"row3": "seqs-64", "row5": "fp8-weights", "row6": "batched-8192"}
    assert picked["flags"] == ["--max-num-seqs", "64", "--quantization", "fp8", "--max-num-batched-tokens", "8192"]
    assert "5.0 points below bf16" in picked["skipped"]["fp8-both"]
    assert "row1" in picked["skipped"] and "row2" in picked["skipped"] and "row4" in picked["skipped"]
    # Without a quality result FP8 stays out.
    assert "row5" not in bench.pick_combined(results, None)["picked"]


def test_quality_failure_needs_accuracy_and_agreement():
    base = {"accuracy": 0.90}
    assert bench.quality_failure({"accuracy": 0.89, "agree_with_baseline": 0.96}, base) is None
    # Same accuracy, but many answers changed: agreement fails it.
    low_agree = bench.quality_failure({"accuracy": 0.90, "agree_with_baseline": 0.91}, base)
    assert "91.0% of questions (min 95%)" in low_agree and "accuracy" not in low_agree
    both = bench.quality_failure({"accuracy": 0.86, "agree_with_baseline": 0.90}, base)
    assert "4.0 points below bf16" in both and "90.0%" in both
    assert bench.quality_failure({"accuracy": 0.90}, base) == "no agreement with bf16 measured"
    assert bench.quality_failure(None, base) == bench.quality_failure({"accuracy": 0.9}, None) == "no quality result"
    # Thresholds can be loosened from the command line.
    assert bench.quality_failure({"accuracy": 0.90, "agree_with_baseline": 0.91}, base, min_agreement=0.9) is None


# --- quality check -------------------------------------------------------------------------------


def test_quality_answer_extraction():
    assert quality.extract_answer("so 3 + 4 = 7\n#### 7") == "7"
    assert quality.extract_answer("#### 5 then later #### $1,234.50") == "1234.5"
    assert quality.extract_answer("The answer is 42.") == "42"  # no marker: last number
    assert quality.extract_answer("no idea") is None
    assert quality.normalize(" 18.00") == "18" and quality.normalize("-3") == "-3"


def test_quality_load_and_score(tmp_path):
    path = tmp_path / "gsm8k.jsonl"
    path.write_text("\n".join(json.dumps({"question": f"q{i}", "answer": f"work...\n#### {i * 10:,}"}) for i in range(150)))
    items = quality.load_gsm8k(3, path)
    assert [it["answer"] for it in items] == ["0", "10", "20"] and items[2]["question"] == "q2"
    base = {0: {"pred": "0", "output_tokens": 100}, 1: {"pred": "10", "output_tokens": 100}, 2: {"pred": "7", "output_tokens": 100}}
    fp8 = {0: {"pred": "0", "output_tokens": 90}, 1: {"pred": "11", "output_tokens": 90}, 2: {"pred": "7", "output_tokens": 90}}
    s = quality.score(items, fp8, base)
    assert (s["correct"], s["accuracy"], s["mean_output_tokens"]) == (1, pytest.approx(1 / 3), 90)
    assert s["agree_with_baseline"] == pytest.approx(2 / 3)
    assert quality.score(items, base, None)["agree_with_baseline"] is None
    assert set(quality.CONFIGS) == {"baseline", "fp8-weights", "fp8-kv", "fp8-both"}


def test_quality_verdicts_and_report(tmp_path):
    results = {
        "baseline": {"n": 500, "correct": 450, "accuracy": 0.90, "agree_with_baseline": None, "mean_output_tokens": 200},
        "fp8-weights": {"n": 500, "correct": 447, "accuracy": 0.894, "agree_with_baseline": 0.97, "mean_output_tokens": 198},
        "fp8-kv": {"n": 500, "correct": 450, "accuracy": 0.90, "agree_with_baseline": 0.92, "mean_output_tokens": 201},
        "fp8-both": {"error": "vLLM server exited during startup"},
    }
    quality.add_verdicts(results)
    assert "verdict" not in results["baseline"] and "verdict" not in results["fp8-both"]
    assert results["fp8-weights"]["verdict"] == "pass"
    assert results["fp8-kv"]["verdict"].startswith("fail: same answer as bf16 on 92.0%")
    text = quality.write_report(results, tmp_path, argparse.Namespace(model="Qwen/Qwen3-8B", n=500))
    assert "| fp8-weights |" in text and "| 97.0% | 198 | pass |" in text
    assert "0.2 points" in text and "**and**" in text


def test_quality_defaults_to_500_questions(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["vllm_quality_check.py"])
    seen = {}
    monkeypatch.setattr(quality, "load_gsm8k", lambda n: seen.setdefault("n", n) and (_ for _ in ()).throw(SystemExit))
    with pytest.raises(SystemExit):
        quality.main()
    assert seen["n"] == 500


# --- kernel profile ------------------------------------------------------------------------------


def test_kernel_categories():
    cases = {
        "flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128, 64>>": "attention",
        "BatchPrefillWithPagedKVCacheKernel": "attention",
        "void vllm::reshape_and_cache_flash_kernel<__nv_bfloat16>": "kv cache write",
        "sm89_xmma_gemm_bf16bf16_bf16f32_f32_tn_n_tilesize128x128x32": "gemm",
        "ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_stages_32x5_tn": "gemm",
        "triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_0": "norm",
        "void vllm::act_and_mul_kernel<silu>": "activation",
        "void vllm::rotary_embedding_kernel": "rotary",
        "triton_poi_fused_cat_1": "triton fused (other)",
        "Memcpy HtoD (Pinned -> Device)": "memory",
        "some_mystery_kernel": "other",
    }
    assert {k: prof.categorize(k) for k in cases} == cases


def test_read_trace_and_breakdown(tmp_path):
    import gzip as gz

    events = [
        {"ph": "X", "cat": "kernel", "name": "sm89_xmma_gemm_bf16", "dur": 600.0},
        {"ph": "X", "cat": "kernel", "name": "sm89_xmma_gemm_bf16", "dur": 400.0},
        {"ph": "X", "cat": "kernel", "name": "flash_fwd_kernel", "dur": 500.0},
        {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy DtoD", "dur": 100.0},
        {"ph": "X", "cat": "cpu_op", "name": "aten::mm", "dur": 9999.0},  # CPU side: ignored
        {"ph": "i", "cat": "kernel", "name": "marker"},
    ]
    path = tmp_path / "worker.pt.trace.json.gz"
    with gz.open(path, "wt") as f:
        json.dump({"traceEvents": events}, f)
    assert prof.trace_files(tmp_path) == [path]
    b = prof.kernel_breakdown(prof.read_trace(path))
    assert b["total_ms"] == pytest.approx(1.6) and b["kernels"] == 4
    assert b["by_category_ms"] == {"gemm": pytest.approx(1.0), "attention": pytest.approx(0.5), "memory": pytest.approx(0.1)}
    assert b["top"][0] == {"name": "sm89_xmma_gemm_bf16", "category": "gemm", "ms": pytest.approx(1.0), "count": 2}
    assert prof.kernel_breakdown([])["total_ms"] == 0


def test_attention_backend_from_log():
    log = "INFO [cuda.py:508] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER']."
    assert prof.attention_backend(log) == "FLASH_ATTN" and prof.attention_backend("") is None


def test_profile_report_renders(tmp_path):
    args = argparse.Namespace(model="Qwen/Qwen3-8B", rate=2.0, profile_seconds=5, profile_start=60)
    report = {"variants": {
        "default": {"flags": [], "attention_backend": "FLASH_ATTN",
                    "metrics": {"output_tok_per_s": 900.0, "goodput_req_per_s": 1.5, "ttft_ms_p99": 4000.0, "tpot_ms_p50": 30.0, "tpot_ms_p99": 80.0},
                    "kernels": prof.kernel_breakdown([("sm89_xmma_gemm", 700.0), ("flash_fwd", 300.0)])},
        "flashinfer": {"flags": ["--attention-backend", "FLASHINFER"], "error": "server died",
                       "metrics": {k: None for k in ("output_tok_per_s", "goodput_req_per_s", "ttft_ms_p99", "tpot_ms_p50", "tpot_ms_p99")},
                       "kernels": prof.kernel_breakdown([]), "trace_note": "no GPU kernels"},
    }}
    text = prof.write_report(report, tmp_path, args)
    assert "| default | 1 | 70% | 30% |" in text and "error: server died" in text and "### Top kernels: default" in text


# --- explaining the p99 --------------------------------------------------------------------------


def _req(i, ttft_ms, e2e_s, t_arrive=10.0, status="ok"):
    return {"id": i, "cls": "chat", "t_arrive": t_arrive, "ctx": 2000, "cached": 512, "out": 300, "status": status,
            "generated": 300, "ttft_ms": ttft_ms, "tpot_ms": 30.0, "max_gap_ms": 200.0, "e2e_s": e2e_s, "error": ""}


def _span(i, queue, prefill, decode):
    return {"name": "llm_request", "attributes": {trace.REQUEST_ID: f"cmpl-req-{i}-0", trace.QUEUE: queue,
                                                  trace.PREFILL: prefill, trace.DECODE: decode}}


def test_request_id_from_span():
    assert trace.request_id(_span(12, 0, 0, 0)) == 12
    assert trace.request_id({"attributes": {trace.REQUEST_ID: "cmpl-3f2a"}}) is None


def test_explain_attributes_each_slow_request_to_a_phase():
    requests = [_req(i, 500, 10.0) for i in range(20)]
    spans = [_span(i, 0.1, 0.3, 9.0) for i in range(20)]
    # Three slow ones: long queue, long prefill, long decode while preemptions happened.
    requests += [_req(20, 30000, 40.0), _req(21, 9000, 20.0), _req(22, 600, 60.0, t_arrive=100.0)]
    spans += [_span(20, 29.0, 0.4, 9.0), _span(21, 0.2, 8.5, 9.0), _span(22, 0.1, 0.3, 58.0)]
    requests.append(_req(23, None, None, status="rejected"))
    series = [{"t": t, "preemptions": 0.0 if t < 120 else 3.0} for t in range(0, 200, 5)]

    result = trace.explain(requests, spans, series, fraction=0.01, min_slow=3)
    assert (result["spans"], result["completed"], result["joined"]) == (23, 23, 23)
    by_ttft = {d["id"]: d["cause"] for d in result["slowest_by_ttft"]}
    assert by_ttft[20] == "queue" and by_ttft[21] == "prefill"
    by_e2e = {d["id"]: d["cause"] for d in result["slowest_by_e2e"]}
    assert by_e2e[22] == "decode+preempted" and by_e2e[20] == "queue"
    assert result["causes_by_e2e"]["decode+preempted"] == 1
    text = trace.render(result, 4.0)
    assert "row 2: preempted" in text and "## Slowest 3 by TTFT" in text


def test_preempted_during_window():
    series = [{"t": float(t), "preemptions": 0.0 if t < 50 else 1.0} for t in range(100)]
    assert trace.preempted_during(series, 40, 60) and not trace.preempted_during(series, 60, 90)
    assert not trace.preempted_during([], 0, 10)


def test_trace_csv_round_trip(tmp_path):
    reqs = [sim.Request(0, "chat", 1.0, 100, 16, 3)]
    reqs[0].status, reqs[0].t_first, reqs[0].t_done, reqs[0].generated, reqs[0].max_gap = "ok", 1.5, 1.6, 3, 0.04
    bench.write_csv(tmp_path / "requests.csv", [bench.request_row(r) for r in reqs], bench.REQUEST_FIELDS)
    rows = trace.read_requests(tmp_path / "requests.csv")
    assert rows[0]["id"] == 0 and rows[0]["ttft_ms"] == pytest.approx(500) and rows[0]["status"] == "ok"
    bench.write_csv(tmp_path / "ts.csv", [{"t": 1.0, "preemptions": 2.0}], ["t", *bench.TIMESERIES_FIELDS])
    assert trace.read_series(tmp_path / "ts.csv")[0]["preemptions"] == 2.0
