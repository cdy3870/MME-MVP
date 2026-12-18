"""Benchmark vLLM across serving settings, with `migration-eval gpu capture` running on each,
so the capture/assess output can be checked against what the settings actually did.

Configs come in groups (--group, --list shows them):

  quick       the original check of `gpu capture`: 8k window, workload scaled to fit, ~1 req/s
  baseline    MOD-136 baseline: vLLM 0.33's defaults on an L40, full-size (unscaled) traffic
  row1..row6  MOD-136 experiments, one setting changed from the baseline per config, numbered
              like the vLLM Tuning Reference rows (1 context window, 2 memory budget,
              3 max concurrent requests, 4 prefix caching, 5 FP8, 6 tokens per step)

For every config (and every --rate, --repeat times):

  1. start `vllm serve` with the group's shared flags plus the config's own, and wait for it
  2. start `migration-eval gpu capture --no-input` for the arrival window of the workload
  3. replay the same seeded workload (same requests for every config at a given rate) while
     polling vLLM's /metrics every second
  4. wait for capture, run `migration-eval gpu assess` on its profile, stop the server

MOD-136 groups send the simulator's full-size traffic (gpu_serve_sim.py --unscaled) for a fixed
--window of arrivals, then give in-flight requests --grace seconds before cancelling them, so a
run past capacity still ends (~6-7 min each with startup). Requests longer than the window are
rejected by vLLM and counted, not hidden.

Everything lands in --out (default bench_results/<timestamp>/):

  <run>/server.log         vLLM's output (startup times are read from it)
  <run>/gpu_profile.json   what capture wrote
  <run>/assess.json        what assess printed
  <run>/bench.json         client metrics, server metrics, startup times
  <run>/requests.csv       one line per request: sizes, status, TTFT, TPOT, longest token gap
  <run>/timeseries.csv     /metrics once per interval: running, waiting, KV use, preemptions
  summary.json, summary.md startup, results, gains against the baseline, capture

Gains: each run is compared with the baseline runs at the same rate (from this invocation, or
from --reference summary.json files). With two or more baselines, a gain counts as real only
if it is larger than the spread between the baselines.

Run it with the vLLM env's Python; capture runs from the repo's .venv (or --migration-eval):

    conda activate vllm
    python scripts/vllm_bench.py                                    # quick group, ~5 min each
    python scripts/vllm_bench.py --group baseline --rate 0.5 1 2 4 8   # where the GPU saturates
    python scripts/vllm_bench.py --group baseline --rate 4 --repeat 3  # noise floor
    python scripts/vllm_bench.py --group row3 --rate 4 --reference bench_results/noise/summary.json
    python scripts/vllm_bench.py --group baseline --rate 4 \\
        --config combined="--max-num-seqs 64 --quantization fp8"     # a config of your own
    python scripts/vllm_bench.py --list

Needs the GPU to itself: stop any other vLLM server first.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_serve_sim as sim  # noqa: E402

REPO = Path(__file__).resolve().parent.parent

Config = tuple[str, list[str]]  # (what it tests, flags added to the group's shared flags)

# --- quick group: the original `gpu capture` check ---------------------------------------------

# name -> (what it tests, flags added to SHARED_FLAGS). Later flags win in vLLM's parser.
CONFIGS: dict[str, Config] = {
    "baseline": ("64 seqs, prefix caching, 0.9 memory", []),
    "seqs16": ("small batch: fewer requests decode at once", ["--max-num-seqs", "16"]),
    "seqs256": ("large batch", ["--max-num-seqs", "256"]),
    "no-prefix-cache": ("every prompt token prefilled", ["--no-enable-prefix-caching"]),
    "mem0.5": ("half the GPU: smaller KV cache", ["--gpu-memory-utilization", "0.5"]),
    "fp8": ("FP8 weights (Ada and newer)", ["--quantization", "fp8"]),
    "eager": ("no CUDA graphs or torch.compile", ["--enforce-eager"]),
}
SHARED_FLAGS = [
    "--dtype", "bfloat16",
    "--max-model-len", "8192",
    "--max-num-seqs", "64",
    "--gpu-memory-utilization", "0.9",
    "--enable-prefix-caching",
]

# --- MOD-136 groups ----------------------------------------------------------------------------

# vLLM 0.33's defaults for an OpenAI server on a GPU under 70 GiB (an L40), written out so
# capture reads them from the command line. Qwen3-8B's own window is 40,960.
MOD136_FLAGS = [
    "--dtype", "bfloat16",
    "--max-model-len", "40960",
    "--gpu-memory-utilization", "0.9",
    "--max-num-seqs", "256",
    "--max-num-batched-tokens", "2048",
    "--enable-prefix-caching",
    "--enable-chunked-prefill",
    "--enable-request-id-headers",
]
# Qwen3's documented YaRN setting for 131,072 tokens (4x its 32,768 training length). Transformers
# 5 calls it rope_parameters, and replacing it needs rope_theta too. vLLM 0.33 treats a YaRN
# model's max_position_embeddings as already scaled, so that has to say 131,072 as well, or the
# window is refused as longer than the model's 40,960.
YARN_131K = json.dumps({
    "rope_parameters": {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768, "rope_theta": 1000000},
    "max_position_embeddings": 131072,
})

GROUPS: dict[str, dict[str, Config]] = {
    "quick": CONFIGS,
    "baseline": {
        "baseline": ("vLLM defaults on an L40: 40,960 window, 0.9 memory, 256 seqs, 2048 tokens/step", []),
    },
    "row1": {
        "maxlen-8k": ("context window 8,192", ["--max-model-len", "8192"]),
        "maxlen-16k": ("context window 16,384", ["--max-model-len", "16384"]),
        "maxlen-32k": ("context window 32,768", ["--max-model-len", "32768"]),
        "maxlen-131k-yarn": ("context window 131,072 with YaRN x4",
                             ["--max-model-len", "131072", "--hf-overrides", YARN_131K]),
    },
    "row2": {
        "mem-0.85": ("GPU memory budget 0.85: smaller KV cache", ["--gpu-memory-utilization", "0.85"]),
        "mem-0.95": ("GPU memory budget 0.95: bigger KV cache, less headroom", ["--gpu-memory-utilization", "0.95"]),
    },
    "row3": {
        "seqs-16": ("at most 16 requests at once", ["--max-num-seqs", "16"]),
        "seqs-32": ("at most 32 requests at once", ["--max-num-seqs", "32"]),
        "seqs-64": ("at most 64 requests at once", ["--max-num-seqs", "64"]),
        "seqs-128": ("at most 128 requests at once", ["--max-num-seqs", "128"]),
    },
    "row4": {
        "no-prefix-cache": ("prefix caching off: every prompt token prefilled", ["--disable-prefix-caching"]),
    },
    "row5": {
        "fp8-weights": ("FP8 weights", ["--quantization", "fp8"]),
        "fp8-kv": ("FP8 KV cache", ["--kv-cache-dtype", "fp8"]),
        "fp8-both": ("FP8 weights and KV cache", ["--quantization", "fp8", "--kv-cache-dtype", "fp8"]),
    },
    "row6": {
        "batched-512": ("512 tokens per step", ["--max-num-batched-tokens", "512"]),
        "batched-8192": ("8,192 tokens per step", ["--max-num-batched-tokens", "8192"]),
        "batched-16384": ("16,384 tokens per step", ["--max-num-batched-tokens", "16384"]),
        # Without chunking a whole prompt goes in one step, so the budget must cover the window.
        "no-chunked-prefill": ("chunked prefill off (whole prompts per step)",
                               ["--disable-chunked-prefill", "--max-num-batched-tokens", "40960"]),
    },
}

# (key in bench metrics, label, higher is better)
GAIN_METRICS = [
    ("goodput_req_per_s", "goodput", True),
    ("ttft_ms.p99", "TTFT p99", False),
    ("tpot_ms.p99", "TPOT p99", False),
    ("max_gap_ms.p99", "token gap p99", False),
]


def is_mod136(group: str) -> bool:
    return group != "quick"


def flag_value(flags: list[str], name: str) -> str | None:
    """The last value given for --name (later flags win in vLLM's parser)."""
    value = None
    for i, flag in enumerate(flags):
        if flag == name and i + 1 < len(flags):
            value = flags[i + 1]
        elif flag.startswith(name + "="):
            value = flag.split("=", 1)[1]
    return value


def gpu_memory_used_mib() -> list[int]:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout
    return [int(x) for x in out.split()]


def wait_gpu_free(limit_mib: int = 1024, timeout: float = 60) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if max(gpu_memory_used_mib()) < limit_mib:
            return True
        time.sleep(2)
    return False


def find_migration_eval(explicit: str | None) -> str:
    if explicit:
        return explicit
    venv = REPO / ".venv" / "bin" / "migration-eval"
    if venv.exists():
        return str(venv)
    sys.exit("Can't find migration-eval. Install the repo into .venv (pip install -e .) or pass --migration-eval.")


# --- vLLM /metrics and server log ----------------------------------------------------------------

_SAMPLE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+(\S+)")


def parse_prometheus(text: str) -> dict[str, float]:
    """Prometheus text -> {metric name: value summed over label sets}. Histogram buckets dropped."""
    values: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _SAMPLE.match(line)
        if not m or m.group(1).endswith(("_bucket", "_created")):
            continue
        try:
            v = float(m.group(2))
        except ValueError:
            continue
        values[m.group(1)] = values.get(m.group(1), 0.0) + v
    return values


def metric(snapshot: dict[str, float] | None, name: str) -> float | None:
    """A metric by name; counters may carry a _total suffix."""
    if not snapshot:
        return None
    return snapshot.get(name, snapshot.get(name + "_total"))


async def fetch_metrics(session, url: str) -> dict[str, float] | None:
    try:
        async with session.get(f"{url}/metrics") as r:
            return parse_prometheus(await r.text()) if r.status == 200 else None
    except Exception:  # noqa: BLE001 - a missed sample is fine
        return None


TIMESERIES_FIELDS = {
    "running": "vllm:num_requests_running",
    "waiting": "vllm:num_requests_waiting",
    "kv_cache_usage": "vllm:kv_cache_usage_perc",  # 0-1
    "preemptions": "vllm:num_preemptions",
    "prompt_tokens": "vllm:prompt_tokens",
    "generation_tokens": "vllm:generation_tokens",
    "prefix_hits": "vllm:prefix_cache_hits",
    "prefix_queries": "vllm:prefix_cache_queries",
}


def timeseries_row(t: float, snapshot: dict[str, float]) -> dict:
    return {"t": round(t, 2), **{k: metric(snapshot, name) for k, name in TIMESERIES_FIELDS.items()}}


def server_metrics(before: dict | None, after: dict | None, series: list[dict]) -> dict:
    """What the server saw during the replay: deltas of counters and histograms, gauge extremes."""

    def delta(name: str) -> float | None:
        a, b = metric(after, name), metric(before, name)
        return None if a is None or b is None else a - b

    def hist_mean(name: str) -> float | None:
        total, count = delta(f"{name}_sum"), delta(f"{name}_count")
        return total / count if total is not None and count else None

    def series_stat(key: str, fn) -> float | None:
        values = [row[key] for row in series if row.get(key) is not None]
        return float(fn(values)) if values else None

    hits, queries = delta("vllm:prefix_cache_hits"), delta("vllm:prefix_cache_queries")
    return {
        "preemptions": delta("vllm:num_preemptions"),
        "prefix_cache_hit_rate": hits / queries if hits is not None and queries else None,
        "queue_s_mean": hist_mean("vllm:request_queue_time_seconds"),
        "prefill_s_mean": hist_mean("vllm:request_prefill_time_seconds"),
        "decode_s_mean": hist_mean("vllm:request_decode_time_seconds"),
        "kv_cache_usage_max": series_stat("kv_cache_usage", max),
        "kv_cache_usage_mean": series_stat("kv_cache_usage", np.mean),
        "running_mean": series_stat("running", np.mean),
        "waiting_max": series_stat("waiting", max),
    }


_STARTUP = {
    "weights_gib": (r"Model loading took ([\d.]+) GiB memory", float),
    "weight_load_s": (r"Model loading took [\d.]+ GiB memory and ([\d.]+) seconds", float),
    "kv_cache_gib": (r"Available KV cache memory: ([\d.]+) GiB", float),
    "kv_cache_tokens": (r"GPU KV cache size: ([\d,]+) tokens", lambda s: int(s.replace(",", ""))),
    "engine_init_s": (r"init engine \(.*?\) took ([\d.]+) s", float),
}


def parse_server_log(text: str) -> dict:
    """Startup numbers vLLM logs: weight size and load time, KV cache size, engine init time."""
    out = {}
    for key, (pattern, conv) in _STARTUP.items():
        found = re.findall(pattern, text)
        out[key] = conv(found[-1]) if found else None
    return out


# --- client metrics ------------------------------------------------------------------------------


def _pcts(values: list[float], qs=(50, 95, 99)) -> dict:
    return {f"p{q}": sim._pct(values, q) for q in qs}


def _tpot_ms(r: sim.Request) -> float | None:
    return (r.t_done - r.t_first) / (r.generated - 1) * 1000 if r.generated > 1 else None


def bench_metrics(requests: list[sim.Request], wall: float, cache: tuple[float, float] | None,
                  slo_ttft_ms: float = 5000, slo_tpot_ms: float = 100) -> dict:
    done = [r for r in requests if r.status == "ok" and r.t_first is not None]
    ttft = [(r.t_first - r.t_arrive) * 1000 for r in done]
    tpot = [t for t in map(_tpot_ms, done) if t is not None]
    gaps = [r.max_gap * 1000 for r in done if r.generated > 1]
    e2e = [r.t_done - r.t_arrive for r in done]

    def meets_slo(r: sim.Request) -> bool:
        tp = _tpot_ms(r)
        return (r.t_first - r.t_arrive) * 1000 <= slo_ttft_ms and (tp is None or tp <= slo_tpot_ms)

    good = [r for r in done if meets_slo(r)]
    by_status = {s: sum(r.status == s for r in requests) for s in ("rejected", "unfinished", "error")}
    by_class = {}
    for cls in dict.fromkeys(r.cls for r in requests):
        rows = [r for r in requests if r.cls == cls]
        ok = [r for r in rows if r.status == "ok"]
        by_class[cls] = {
            "sent": len(rows),
            "completed": len(ok),
            "rejected": sum(r.status == "rejected" for r in rows),
            "unfinished": sum(r.status == "unfinished" for r in rows),
            "ttft_ms_p95": sim._pct([(r.t_first - r.t_arrive) * 1000 for r in ok], 95),
        }
    return {
        "requests": len(requests),
        "completed": len(done),
        "failed": len(requests) - len(done),
        **by_status,
        "first_error": next((r.error for r in requests if r.status == "error"), None),
        "wall_s": wall,
        "req_per_s": len(done) / wall,
        "goodput_req_per_s": len(good) / wall,
        "good_fraction": len(good) / len(requests) if requests else None,
        # Every generated token counts, including those of requests cut off at the end: GPU work done.
        "output_tok_per_s": sum(r.generated for r in requests) / wall,
        "prompt_tok_per_s": sum(r.ctx for r in done) / wall,
        "ttft_ms": _pcts(ttft),
        "tpot_ms": _pcts(tpot),
        "max_gap_ms": _pcts(gaps),
        "e2e_s": _pcts(e2e),
        "prefix_cache_hit_rate": (cache[0] / cache[1]) if cache and cache[1] else None,
        "slo": {"ttft_ms": slo_ttft_ms, "tpot_ms": slo_tpot_ms},
        "by_class": by_class,
    }


REQUEST_FIELDS = ["id", "cls", "t_arrive", "ctx", "cached", "out", "status", "generated",
                  "ttft_ms", "tpot_ms", "max_gap_ms", "e2e_s", "error"]


def request_row(r: sim.Request) -> dict:
    ok = r.status == "ok"
    tpot = _tpot_ms(r) if ok else None
    return {
        "id": r.id, "cls": r.cls, "t_arrive": round(r.t_arrive, 3), "ctx": r.ctx, "cached": r.cached,
        "out": r.out, "status": r.status, "generated": r.generated,
        "ttft_ms": round((r.t_first - r.t_arrive) * 1000, 1) if r.t_first is not None else None,
        "tpot_ms": round(tpot, 2) if tpot is not None else None,
        "max_gap_ms": round(r.max_gap * 1000, 1) if r.generated > 1 else None,
        "e2e_s": round(r.t_done - r.t_arrive, 3) if ok else None,
        "error": (r.error or "")[:200],
    }


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# --- one run -------------------------------------------------------------------------------------


async def drive(url: str, requests: list[sim.Request], args: argparse.Namespace, drain: float | None,
                proc: subprocess.Popen, log_path: Path, on_ready, on_serving=None) -> dict:
    """Wait for the server, warm it up, replay `requests` while polling /metrics.

    on_serving: optional `async fn(session, url)` run alongside the replay (e.g. start and stop
    the profiler partway through); it is cancelled if still running when the replay ends.
    """
    import aiohttp

    timeout = aiohttp.ClientTimeout(total=None, sock_read=600)
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), timeout=timeout) as session:
        await sim.wait_ready(session, url, proc, log_path, args.startup_timeout)
        t_ready = time.monotonic()
        model, _ = await sim.served_model(session, url)
        from transformers import AutoTokenizer

        vocab = AutoTokenizer.from_pretrained(model).vocab_size
        # Warm up so the first measured requests don't pay for lazy init.
        warm = [sim.Request(-1 - i, "chat", 0.0, 256, 0, 16) for i in range(4)]
        await asyncio.gather(*(sim.run_request(session, url, model, r, list(range(100, 356)), time.perf_counter()) for r in warm))

        capture = on_ready()
        series: list[dict] = []
        start = time.perf_counter()

        async def poll() -> None:
            while True:
                snapshot = await fetch_metrics(session, url)
                if snapshot:
                    series.append(timeseries_row(time.perf_counter() - start, snapshot))
                await asyncio.sleep(args.metrics_interval)

        before = await fetch_metrics(session, url)
        poller = asyncio.create_task(poll())
        side = asyncio.create_task(on_serving(session, url)) if on_serving else None
        try:
            wall = await sim.serve(session, url, model, requests, vocab, args.seed, drain)
            if side is not None and not side.done():
                await asyncio.wait([side], timeout=60)  # let a profiler finish writing
        finally:
            poller.cancel()
            if side is not None and not side.done():
                side.cancel()
        if side is not None and not side.cancelled() and side.exception():
            print(f"  on_serving hook failed: {side.exception()!r}")
        after = await fetch_metrics(session, url)

    server = server_metrics(before, after, series)
    hits = (metric(after, "vllm:prefix_cache_hits") or 0) - (metric(before, "vllm:prefix_cache_hits") or 0)
    queries = (metric(after, "vllm:prefix_cache_queries") or 0) - (metric(before, "vllm:prefix_cache_queries") or 0)
    metrics = bench_metrics(requests, wall, (hits, queries) if queries else None, args.slo_ttft_ms, args.slo_tpot_ms)
    return {"metrics": metrics, "server": server, "series": series, "capture": capture, "t_ready": t_ready}


def run_config(run: dict, args: argparse.Namespace, out_dir: Path, vllm_bin: str, me_bin: str | None,
               on_serving=None) -> dict:
    """One server start, replay and teardown. run: name, config, description, flags, rate, repeat,
    and optionally launch_prefix (wraps `vllm serve`, e.g. nsys). on_serving: see drive()."""
    name, flags, rate = run["name"], run["flags"], run["rate"]
    cfg_dir = out_dir / name
    cfg_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {name}: {run['description']} ({rate:g} req/s)")
    result: dict = {k: run[k] for k in ("name", "config", "description", "flags", "rate", "repeat")}
    if not wait_gpu_free():
        result["error"] = f"GPU busy ({max(gpu_memory_used_mib())} MiB used); stop other GPU work"
        return result

    mod136 = is_mod136(args.group)
    base_flags = MOD136_FLAGS if mod136 else SHARED_FLAGS
    all_flags = ["--port", str(args.port), *base_flags, *flags]
    max_len = int(flag_value(all_flags, "--max-model-len"))
    if mod136:
        requests = sim.make_window_workload(args.seed, rate, tuple(args.mix), args.window)
    else:
        requests = sim.make_workload(args.n, args.seed, rate, tuple(args.mix), args.max_model_len)
    drain = args.grace if args.grace is not None else (120.0 if mod136 else None)
    result["max_model_len"] = max_len
    result["expected_rejected"] = sum(r.ctx + r.out > max_len for r in requests)
    print(f"Workload: {len(requests)} requests over ~{requests[-1].t_arrive:.0f}s; "
          f"{result['expected_rejected']} longer than the {max_len}-token window")

    capture_s = max(30, int(requests[-1].t_arrive))  # the arrival window: steady load
    log_path = cfg_dir / "server.log"
    t_launch = time.monotonic()
    proc = sim.launch_vllm(vllm_bin, args.model, all_flags, log_path, run.get("launch_prefix", ()))
    profile_path = cfg_dir / "gpu_profile.json"

    def start_capture() -> subprocess.Popen | None:
        if me_bin is None:
            return None
        print(f"Capture: {capture_s}s -> {profile_path}")
        return subprocess.Popen(
            [me_bin, "gpu", "capture", "--duration", str(capture_s), "--interval", str(args.interval),
             "--no-input", "--out", str(profile_path)],
            stdout=open(cfg_dir / "capture.log", "w"), stderr=subprocess.STDOUT, cwd=REPO,
        )

    result["server_command"] = " ".join(["vllm", "serve", args.model, *map(shlex.quote, all_flags)])
    capture = None
    try:
        out = asyncio.run(drive(f"http://localhost:{args.port}", requests, args, drain, proc, log_path,
                                start_capture, on_serving))
        capture = out["capture"]
        result["bench"] = out["metrics"]
        result["server"] = out["server"]
        result["ready_s"] = out["t_ready"] - t_launch
        write_csv(cfg_dir / "timeseries.csv", out["series"], ["t", *TIMESERIES_FIELDS])
        if capture is not None:
            capture.wait(timeout=capture_s + 120)
    except SystemExit as exc:  # wait_ready exits when the server dies
        result["error"] = str(exc)
    except Exception as exc:  # noqa: BLE001 - keep going with the other configs
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if capture is not None and capture.poll() is None:
            capture.terminate()
            capture.wait(timeout=30)
        sim.stop_server(proc)
    result["elapsed_s"] = time.monotonic() - t_launch
    write_csv(cfg_dir / "requests.csv", [request_row(r) for r in requests], REQUEST_FIELDS)
    if log_path.exists():
        result["startup"] = parse_server_log(log_path.read_text(errors="replace"))

    if me_bin is not None and profile_path.exists():
        assess = subprocess.run([me_bin, "gpu", "assess", str(profile_path)], capture_output=True, text=True, cwd=REPO)
        if assess.returncode == 0:
            (cfg_dir / "assess.json").write_text(assess.stdout)
            result["capture"] = capture_summary(json.loads(profile_path.read_text()), json.loads(assess.stdout))
        else:
            result["capture_error"] = assess.stderr.strip()[-500:]
    (cfg_dir / "bench.json").write_text(json.dumps(result, indent=2))
    return result


def capture_summary(profile: dict, assess: dict) -> dict:
    """The parts of the profile and assessment worth putting next to the benchmark."""
    usage = assess["usage"][0] if assess["usage"] else {}

    def stat(key, field="mean"):
        s = usage.get(key)
        return s[field] if s else None

    serving = profile.get("serving") or []
    s0 = serving[0] if serving else {}
    return {
        "samples": len(profile.get("samples", [])),
        "gpu_util_pct": {"mean": stat("utilization_pct"), "p50": stat("utilization_pct", "p50")},
        "memory_used_mib_max": stat("memory_used_mib", "max"),
        "memory_headroom_pct": usage.get("memory_headroom_pct"),
        "power_w": {"mean": stat("power_draw_w"), "p95": stat("power_draw_w", "p95")},
        "power_headroom_pct": usage.get("power_headroom_pct"),
        "sm_clock_mhz_mean": stat("sm_clock_mhz"),
        "temperature_c_max": stat("temperature_c", "max"),
        "throttle_fraction": max((t["slowdown_fraction"] for t in assess.get("throttling", [])), default=None),
        "serving_found": len(serving),
        "serving": {k: s0.get(k) for k in ("model", "max_num_seqs", "gpu_memory_utilization", "dtype",
                                            "max_model_len", "quantization", "enable_prefix_caching", "other_flags")},
        "findings": [{"kind": f["kind"], "severity": f["severity"], "message": f["message"]} for f in assess.get("findings", [])],
        "missing": assess.get("missing", []),
        "idle_warning": profile.get("idle_warning") is not None,
        "machine": machine_readings(profile, assess),
    }


def machine_readings(profile: dict, assess: dict) -> dict:
    """Rows 8, 10 and 12 change the machine (clocks, NUMA, MPS or MIG); MOD-136 records them
    without changing them. One reading per GPU where it is per GPU; None = not collected."""
    gpus = (profile.get("snapshot") or {}).get("gpus") or []
    host = profile.get("host") or {}
    topo = assess.get("topology") or {}
    numa = host.get("numa")
    usage = assess["usage"][0] if assess.get("usage") else {}
    clock = usage.get("sm_clock_mhz") or {}
    return {
        # row 8: clocks and power
        "sm_clock_mhz": {"mean": clock.get("mean"), "min": clock.get("min"), "max": clock.get("max")},
        "max_sm_clock_mhz": [g.get("max_sm_clock_mhz") for g in gpus],
        "power_limit_w": [g.get("power_limit_w") for g in gpus],
        "max_power_limit_w": [g.get("max_power_limit_w") for g in gpus],
        "persistence_mode": [g.get("persistence_mode") for g in gpus],
        # row 10: NUMA
        "numa_nodes": len(numa["nodes"]) if numa else None,
        "gpus_by_numa_node": topo.get("gpus_by_numa_node"),
        "serving_pids_outside_gpu_numa": topo.get("serving_cpus_outside_gpu_numa"),
        # row 12: MPS and MIG
        "compute_mode": [g.get("compute_mode") for g in gpus],
        "mps_processes": host.get("mps_processes"),
        "mig_mode": [g.get("mig_mode") for g in gpus],
        "mig_mode_pending": [g.get("mig_mode_pending") for g in gpus],
        "mig_devices": [g.get("mig_devices") for g in gpus],
    }


# --- gains against the baseline ------------------------------------------------------------------


def dig(d: dict | None, path: str):
    for key in path.split("."):
        if not isinstance(d, dict):
            return None
        d = d.get(key)
    return d


def _num(v) -> float | None:
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)


def compare(value, baselines: list, higher_is_better: bool) -> dict | None:
    """One metric against the baseline runs: before (their mean), after, gain, and whether the
    difference is larger than the spread between baselines (None with fewer than two)."""
    value = _num(value)
    base = [b for b in map(_num, baselines) if b is not None]
    if value is None or not base:
        return None
    before = float(np.mean(base))
    gain_pct = (value - before) / before * 100 if before else None
    if gain_pct is not None and not higher_is_better:
        gain_pct = -gain_pct  # positive gain = better, for every metric
    beats_noise = abs(value - before) > (max(base) - min(base)) if len(base) >= 2 else None
    return {"before": before, "after": value, "gain_pct": gain_pct, "beats_noise": beats_noise, "baselines": len(base)}


def baseline_results(results: list[dict], references: list[dict], rate: float) -> list[dict]:
    pool = [*results, *references]
    return [r for r in pool if r.get("config") == "baseline" and r.get("bench") and abs(r.get("rate", -1) - rate) < 1e-9]


def rejected_change(result: dict, baselines: list[dict]) -> dict | None:
    """Rejected requests, baseline (mean of its runs) vs this run. Not a gain: the count is set by
    the traffic and the context window, so it doesn't vary between runs and has no noise. It goes
    next to the gains because a run that rejects more does less work, which flatters them."""
    after = dig(result.get("bench"), "rejected")
    before = [b for b in (dig(x["bench"], "rejected") for x in baselines) if b is not None]
    if after is None or not before:
        return None
    return {"before": float(np.mean(before)), "after": after}


def _rejected_cell(c: dict | None) -> str:
    if not c:
        return "–"
    diff = c["after"] - c["before"]
    return f"{c['before']:.0f} → {c['after']:.0f}" + (f" ({diff:+.0f})" if round(diff) else "")


def gains(result: dict, baselines: list[dict]) -> dict:
    return {
        key: compare(dig(result.get("bench"), key), [dig(b["bench"], key) for b in baselines], higher)
        for key, _, higher in GAIN_METRICS
    }


def load_references(paths: list[Path]) -> list[dict]:
    refs = []
    for path in paths:
        refs += json.loads(Path(path).read_text()).get("results", [])
    return refs


# --- choosing rates and the combined config (used by mod136_run_all.sh) ---------------------------


def pick_rates(results: list[dict], knee_fraction: float = 0.9) -> dict:
    """From baseline runs at several rates: near capacity = the lowest rate whose goodput is within
    knee_fraction of the best seen; overloaded = twice that."""
    by_rate: dict[float, list[float]] = {}
    for r in results:
        g = dig(r.get("bench"), "goodput_req_per_s")
        if r.get("config") == "baseline" and g is not None:
            by_rate.setdefault(r["rate"], []).append(g)
    if not by_rate:
        raise ValueError("no baseline runs with results to pick rates from")
    goodput = {rate: float(np.mean(v)) for rate, v in sorted(by_rate.items())}
    best = max(goodput.values())
    near = min(rate for rate, g in goodput.items() if g >= knee_fraction * best)
    note = None
    if near == max(goodput):
        note = (f"goodput still rising at the highest rate tried ({near:g} req/s): the GPU may not be "
                "saturated, so the overloaded rate is a guess")
    return {"near": near, "over": 2 * near, "goodput_by_rate": goodput, "knee_fraction": knee_fraction, "note": note}


def group_of(config: str) -> str | None:
    return next((g for g, configs in GROUPS.items() if g != "quick" and config in configs), None)


# Row 5's quality bar (vllm_quality_check.py): an FP8 config must pass both.
MAX_ACCURACY_DROP = 0.02  # GSM8K accuracy at most 2 points below bf16
MIN_AGREEMENT = 0.95  # the same final answer as bf16 on at least 95% of questions


def quality_failure(q: dict | None, base: dict | None, max_accuracy_drop: float = MAX_ACCURACY_DROP,
                    min_agreement: float = MIN_AGREEMENT) -> str | None:
    """Why an FP8 config fails the quality bar against bf16, or None when it passes. Accuracy
    alone misses answers that changed without changing the score; agreement catches those."""
    if not q or not base or q.get("accuracy") is None or base.get("accuracy") is None:
        return "no quality result"
    reasons = []
    drop = base["accuracy"] - q["accuracy"]
    if drop > max_accuracy_drop:
        reasons.append(f"accuracy {drop * 100:.1f} points below bf16 (max {max_accuracy_drop * 100:g})")
    agree = q.get("agree_with_baseline")
    if agree is None:
        reasons.append("no agreement with bf16 measured")
    elif agree < min_agreement:
        reasons.append(f"same answer as bf16 on {agree:.1%} of questions (min {min_agreement:.0%})")
    return "; ".join(reasons) or None


def pick_combined(results: list[dict], quality: dict | None = None, max_accuracy_drop: float = MAX_ACCURACY_DROP,
                  min_agreement: float = MIN_AGREEMENT) -> dict:
    """Best config per row (rows 2-6): the largest goodput gain that beats the noise. Row 1 (the
    context window) decides which requests are served at all, so it is a product choice and left
    at the baseline. FP8 configs must pass quality_failure: accuracy within max_accuracy_drop of
    bf16 and the same answer as bf16 on at least min_agreement of the questions."""
    picked: dict[str, str] = {}
    skipped: dict[str, str] = {}
    flags: list[str] = []
    configs = {g: c for g, c in GROUPS.items() if g not in ("quick", "baseline")}
    for group in configs:
        if group == "row1":
            skipped["row1"] = "context window is a product choice; kept at the baseline"
            continue
        best = None
        for r in results:
            if group_of(r.get("config", "")) != group:
                continue
            g = (r.get("gains") or {}).get("goodput_req_per_s")
            if not g or not g["beats_noise"] or (g["gain_pct"] or 0) <= 0:
                continue
            if group == "row5":
                failure = quality_failure((quality or {}).get(r["config"]), (quality or {}).get("baseline"),
                                          max_accuracy_drop, min_agreement)
                if failure:
                    skipped[r["config"]] = failure
                    continue
            if best is None or g["gain_pct"] > best[1]:
                best = (r, g["gain_pct"])
        if best:
            picked[group] = best[0]["config"]
            flags += GROUPS[group][best[0]["config"]][1]
        elif group not in skipped:
            skipped[group] = "no setting beat the baseline by more than the noise"
    return {"flags": flags, "picked": picked, "skipped": skipped}


# --- summary -------------------------------------------------------------------------------------


def _f(v, fmt="{:.0f}"):
    v = _num(v) if not isinstance(v, str) else v
    return "–" if v is None else fmt.format(v)


def _pct_of(v):
    return _f(v and v * 100) + "%" if v is not None else "–"


def _gain_cell(g: dict | None, fmt: str) -> str:
    if not g:
        return "–"
    gain = "" if g["gain_pct"] is None else f" ({g['gain_pct']:+.0f}%"
    noise = {True: ", real", False: ", noise", None: ""}[g["beats_noise"]]
    return f"{fmt.format(g['before'])} → {fmt.format(g['after'])}{gain}{noise})" if gain else f"{fmt.format(g['before'])} → {fmt.format(g['after'])}"


def write_summary(results: list[dict], out_dir: Path, args: argparse.Namespace, references: list[dict]) -> str:
    for r in results:
        if r.get("bench") and r.get("config") != "baseline":
            base = baseline_results(results, references, r["rate"])
            r["gains"] = gains(r, base)
            r["rejected_change"] = rejected_change(r, base)
    (out_dir / "summary.json").write_text(json.dumps({"args": vars(args), "results": results}, indent=2, default=str))

    mod136 = is_mod136(args.group)
    workload = (
        f"full-size (unscaled) traffic, {args.window:g}s of arrivals then {args.grace if args.grace is not None else 120:g}s grace"
        if mod136 else f"{args.n} requests scaled to an {args.max_model_len}-token window"
    )
    lines = [
        f"# vLLM settings benchmark: {args.model}, group {args.group}",
        "",
        f"Workload: {workload}; mix chat/agent/doc {'/'.join(f'{m:g}' for m in args.mix)}, seed {args.seed}.",
        f"Shared flags: `{' '.join(MOD136_FLAGS if mod136 else SHARED_FLAGS)}`.",
        f"Goodput counts completed requests with TTFT ≤ {args.slo_ttft_ms:g} ms and TPOT ≤ {args.slo_tpot_ms:g} ms.",
        "",
        "## Startup",
        "",
        "| run | ready (s) | weights (GiB) | weight load (s) | engine init (s) | KV cache (GiB) | KV cache (tokens) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        s = r.get("startup") or {}
        lines.append(
            f"| {r['name']} | {_f(r.get('ready_s'), '{:.1f}')} | {_f(s.get('weights_gib'), '{:.2f}')} | "
            f"{_f(s.get('weight_load_s'), '{:.1f}')} | {_f(s.get('engine_init_s'), '{:.1f}')} | "
            f"{_f(s.get('kv_cache_gib'), '{:.1f}')} | {_f(s.get('kv_cache_tokens'), '{:,.0f}')} |"
        )

    lines += [
        "",
        "## Results",
        "",
        "Rejected shows observed (expected from the window). Queue / prefill / decode are vLLM's per-request means.",
        "",
        "| run | req/s in | sent | done | rejected | unfinished | goodput/s | out tok/s | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | gap p99 | preempt | KV max | waiting max | queue / prefill / decode (s) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        b, s = r.get("bench"), r.get("server") or {}
        if not b:
            lines.append(f"| {r['name']} | {r['rate']:g} | error: {(r.get('error') or '?')[:100]} |" + " |" * 14)
            continue
        lines.append(
            f"| {r['name']} | {r['rate']:g} | {b['requests']} | {b['completed']} | {b['rejected']} ({r.get('expected_rejected', '–')}) | "
            f"{b['unfinished']} | {b['goodput_req_per_s']:.2f} | {b['output_tok_per_s']:.0f} | "
            f"{_f(b['ttft_ms']['p50'])}ms | {_f(b['ttft_ms']['p99'])}ms | {_f(b['tpot_ms']['p50'], '{:.1f}')}ms | "
            f"{_f(b['tpot_ms']['p99'], '{:.1f}')}ms | {_f(b['max_gap_ms']['p99'])}ms | {_f(s.get('preemptions'))} | "
            f"{_pct_of(s.get('kv_cache_usage_max'))} | {_f(s.get('waiting_max'))} | "
            f"{_f(s.get('queue_s_mean'), '{:.1f}')} / {_f(s.get('prefill_s_mean'), '{:.1f}')} / {_f(s.get('decode_s_mean'), '{:.1f}')} |"
        )

    compared = [r for r in results if r.get("gains")]
    if compared:
        lines += [
            "",
            "## Against the baseline",
            "",
            "Before = mean of the baseline runs at the same rate. Gain is positive when better. "
            "\"real\" = larger than the spread between baselines, \"noise\" = within it (needs 2+ baselines). "
            "Rejected is the change in requests refused (longer than the window): a run that rejects more does "
            "less work, so its other numbers can look better for that reason alone.",
            "",
            "| run | setting | rejected | goodput/s | TTFT p99 (ms) | TPOT p99 (ms) | token gap p99 (ms) |",
            "|---|---|---|---|---|---|---|",
        ]
        fmts = {"goodput_req_per_s": "{:.2f}", "ttft_ms.p99": "{:.0f}", "tpot_ms.p99": "{:.1f}", "max_gap_ms.p99": "{:.0f}"}
        for r in compared:
            cells = " | ".join(_gain_cell(r["gains"][k], fmts[k]) for k, _, _ in GAIN_METRICS)
            lines.append(f"| {r['name']} | `{' '.join(r['flags']) or '(baseline flags)'}` | "
                         f"{_rejected_cell(r.get('rejected_change'))} | {cells} |")

    lines += [
        "",
        "## gpu capture / assess",
        "",
        "| run | GPU util mean | mem max (MiB) | mem headroom | power mean / p95 (W) | SM clock | throttled | flags seen: seqs / mem / quant / prefix | findings |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        c = r.get("capture")
        if not c:
            lines.append(f"| {r['name']} | no profile: {(r.get('capture_error') or r.get('error') or 'capture off')[:80]} ||||||||")
            continue
        s = c["serving"]
        flags_seen = f"{_f(s['max_num_seqs'])} / {_f(s['gpu_memory_utilization'], '{:g}')} / {s['quantization'] or '–'} / {s['enable_prefix_caching']}"
        findings = "; ".join(f"{f['severity']}: {f['kind']}" for f in c["findings"]) or "none"
        lines.append(
            f"| {r['name']} | {_f(c['gpu_util_pct']['mean'], '{:.1f}')}% | {_f(c['memory_used_mib_max'])} | "
            f"{_f(c['memory_headroom_pct'], '{:.1f}')}% | {_f(c['power_w']['mean'])} / {_f(c['power_w']['p95'])} | "
            f"{_f(c['sm_clock_mhz_mean'])} | {_pct_of(c['throttle_fraction'])} | {flags_seen} | {findings} |"
        )
    lines += machine_table(results)
    text = "\n".join(lines) + "\n"
    (out_dir / "summary.md").write_text(text)
    return text


def _per_gpu(values: list | None, fmt=str) -> str:
    """One cell for a per-GPU list: "–" when empty or all None, one value when all agree."""
    shown = ["–" if v is None else fmt(v) for v in values or []]
    if not shown or all(v == "–" for v in shown):
        return "–"
    return shown[0] if len(set(shown)) == 1 else " / ".join(shown)


def _on_off(v) -> str:
    return "on" if v else "off"


def machine_table(results: list[dict]) -> list[str]:
    """Rows 8, 10 and 12, read but not changed, for every run with a profile."""
    rows = [(r["name"], r["capture"]["machine"]) for r in results if (r.get("capture") or {}).get("machine")]
    if not rows:
        return []
    lines = [
        "",
        "## machine readings (rows 8, 10, 12: recorded, not changed)",
        "",
        "| run | SM clock mean / min / max (MHz) | max SM clock | power limit / max (W) | persistence | "
        "NUMA nodes | GPUs by NUMA node | serving PIDs off the GPU's node | compute mode | MPS | MIG (pending) | MIG instances |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, m in rows:
        clk = m["sm_clock_mhz"]
        by_node = m["gpus_by_numa_node"]
        off_node = m["serving_pids_outside_gpu_numa"]
        mps = m["mps_processes"]
        mig = _per_gpu(m["mig_mode"], _on_off)
        pending = _per_gpu(m["mig_mode_pending"], _on_off)
        lines.append(
            f"| {name} | {_f(clk['mean'])} / {_f(clk['min'])} / {_f(clk['max'])} | {_per_gpu(m['max_sm_clock_mhz'])} | "
            f"{_per_gpu(m['power_limit_w'], '{:g}'.format)} / {_per_gpu(m['max_power_limit_w'], '{:g}'.format)} | "
            f"{_per_gpu(m['persistence_mode'], _on_off)} | {_f(m['numa_nodes'])} | "
            f"{'; '.join(f'{k}: {v}' for k, v in by_node.items()) if by_node else '–'} | "
            f"{(', '.join(map(str, off_node)) or 'none') if off_node is not None else '–'} | "
            f"{_per_gpu(m['compute_mode'])} | {('none' if mps == [] else ', '.join(mps)) if mps is not None else '–'} | "
            f"{mig}{f' ({pending})' if pending != mig else ''} | {_per_gpu(m['mig_devices'])} |"
        )
    return lines


# --- main ----------------------------------------------------------------------------------------


def parse_config(spec: str) -> tuple[str, Config]:
    """--config NAME="--flag value ..." -> (name, (description, flags))."""
    if "=" not in spec:
        raise argparse.ArgumentTypeError(f"--config needs NAME=FLAGS, got {spec!r}")
    name, flags = spec.split("=", 1)
    return name.strip(), (f"custom: {flags.strip()}", shlex.split(flags))


def build_runs(args: argparse.Namespace) -> list[dict]:
    configs = dict(GROUPS[args.group])
    configs.update(dict(args.config))
    if args.with_baseline and "baseline" not in configs:
        configs = {"baseline": GROUPS["baseline"]["baseline"], **configs}
    names = args.only or list(configs)
    unknown = [n for n in names if n not in configs]
    if unknown:
        sys.exit(f"Not in group {args.group}: {', '.join(unknown)}. Choose from: {', '.join(configs)}")
    rates = args.rates or ([2.0] if is_mod136(args.group) else [1.2])
    runs = []
    for rate in rates:
        for name in names:
            for k in range(1, args.repeat + 1):
                run_name = name + (f"@{rate:g}" if len(rates) > 1 else "") + (f"-r{k}" if args.repeat > 1 else "")
                desc, flags = configs[name]
                runs.append({"name": run_name, "config": name, "description": desc, "flags": flags, "rate": rate, "repeat": k})
    return runs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group", default="quick", choices=list(GROUPS), help="Which configs (default: quick).")
    parser.add_argument("--only", nargs="+", help="Run just these configs of the group, in this order.")
    parser.add_argument("--config", action="append", default=[], type=parse_config, metavar='NAME="FLAGS"',
                        help="Add a config of your own to the group (repeatable), e.g. combined=\"--max-num-seqs 64\".")
    parser.add_argument("--with-baseline", action="store_true", help="Also run the baseline in this invocation.")
    parser.add_argument("--list", action="store_true", help="Print the groups and configs and exit.")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--rate", "--rates", dest="rates", type=float, nargs="+",
                        help="Arrivals per second; several run every config at each (default: 2 for MOD-136 groups, 1.2 for quick).")
    parser.add_argument("--repeat", type=int, default=1, help="Run each config this many times (noise floor).")
    parser.add_argument("--mix", type=float, nargs=3, default=(0.7, 0.2, 0.1), metavar=("CHAT", "AGENT", "DOC"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n", type=int, default=240, help="quick group: requests per config.")
    parser.add_argument("--max-model-len", type=int, default=8192, help="quick group: workload scaling; keep in line with SHARED_FLAGS.")
    parser.add_argument("--window", type=float, default=180, help="MOD-136 groups: seconds of arrivals per run.")
    parser.add_argument("--grace", type=float,
                        help="Seconds to wait after the last arrival before cancelling what is left (default: 120 for MOD-136 groups, wait for all in quick).")
    parser.add_argument("--slo-ttft-ms", type=float, default=5000, help="Goodput: TTFT at most this (ms).")
    parser.add_argument("--slo-tpot-ms", type=float, default=100, help="Goodput: TPOT at most this (ms).")
    parser.add_argument("--reference", type=Path, action="append", default=[],
                        help="summary.json with baseline runs to compare against (repeatable).")
    parser.add_argument("--metrics-interval", type=float, default=1.0, help="Seconds between /metrics polls.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--interval", type=float, default=1.0, help="gpu capture sampling interval.")
    parser.add_argument("--no-capture", action="store_true", help="Skip gpu capture / assess.")
    parser.add_argument("--startup-timeout", type=float, default=900)
    parser.add_argument("--out", type=Path, help="Results directory (default bench_results/<timestamp>).")
    parser.add_argument("--vllm-bin")
    parser.add_argument("--migration-eval", help="migration-eval executable (default: the repo's .venv).")
    tools = parser.add_argument_group("no-GPU helpers (print JSON and exit)")
    tools.add_argument("--pick-rates", type=Path, metavar="SUMMARY",
                       help="From a baseline sweep's summary.json, print the near-capacity and overloaded rates.")
    tools.add_argument("--pick-combined", type=Path, nargs="+", metavar="SUMMARY",
                       help="From row summaries, print the best setting per row and their combined flags.")
    tools.add_argument("--quality", type=Path, help="With --pick-combined: quality.json from vllm_quality_check.py.")
    tools.add_argument("--max-accuracy-drop", type=float, default=MAX_ACCURACY_DROP,
                       help=f"With --pick-combined: largest accuracy drop vs bf16 an FP8 config may have (default {MAX_ACCURACY_DROP}).")
    tools.add_argument("--min-agreement", type=float, default=MIN_AGREEMENT,
                       help=f"With --pick-combined: smallest share of questions where an FP8 config must give bf16's answer (default {MIN_AGREEMENT}).")
    args = parser.parse_args(argv)
    if abs(sum(args.mix) - 1) > 1e-6:
        parser.error("--mix must sum to 1.")
    if args.repeat < 1:
        parser.error("--repeat must be at least 1.")
    return args


def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)  # progress shows up live when logged to a file
    args = parse_args()
    if args.list:
        for group, configs in GROUPS.items():
            print(f"{group}:")
            for name, (desc, flags) in configs.items():
                print(f"  {name:20} {desc:70} {' '.join(flags)}")
        return
    if args.pick_rates:
        print(json.dumps(pick_rates(load_references([args.pick_rates])), indent=2))
        return
    if args.pick_combined:
        quality = json.loads(args.quality.read_text()) if args.quality and args.quality.exists() else None
        print(json.dumps(pick_combined(load_references(args.pick_combined), quality, args.max_accuracy_drop,
                                         args.min_agreement), indent=2))
        return
    runs = build_runs(args)
    references = load_references(args.reference)

    vllm_bin = sim.find_vllm(args.vllm_bin)
    me_bin = None if args.no_capture else find_migration_eval(args.migration_eval)
    if max(gpu_memory_used_mib()) > 1024:
        sys.exit(f"The GPU already has {max(gpu_memory_used_mib())} MiB in use. Stop other vLLM servers / GPU jobs first.")

    out_dir = args.out or REPO / "bench_results" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Results: {out_dir} ({len(runs)} runs)")

    results = []
    try:
        for run in runs:
            results.append(run_config(run, args, out_dir, vllm_bin, me_bin))
            write_summary(results, out_dir, args, references)  # keep a partial summary as we go
    except KeyboardInterrupt:
        print("Stopped; writing what finished.")
    print()
    print(write_summary(results, out_dir, args, references))


if __name__ == "__main__":
    main()
