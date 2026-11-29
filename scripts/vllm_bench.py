"""Benchmark vLLM across serving settings, with `migration-eval gpu capture` running on each,
so the capture/assess output can be checked against what the settings actually did.

For every config in CONFIGS (or the ones named with --only):

  1. start `vllm serve` with the shared flags plus the config's own, and wait for it
  2. start `migration-eval gpu capture --no-input` for the arrival window of the workload
  3. replay the same seeded workload as gpu_serve_sim.py (same requests for every config)
  4. wait for capture, run `migration-eval gpu assess` on its profile, stop the server

Everything lands in --out (default bench_results/<timestamp>/):

  <config>/server.log         vLLM's output
  <config>/gpu_profile.json   what capture wrote
  <config>/assess.json        what assess printed
  <config>/bench.json         client-side metrics (TTFT, TPOT, throughput, prefix cache)
  summary.json, summary.md    one row per config: benchmark next to capture

Run it with the vLLM env's Python; capture runs from the repo's .venv (or --migration-eval):

    conda activate vllm
    python scripts/vllm_bench.py                       # all configs, ~5 min each
    python scripts/vllm_bench.py --only baseline seqs16 --n 60
    python scripts/vllm_bench.py --list

Needs the GPU to itself: stop any other vLLM server first.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_serve_sim as sim  # noqa: E402

REPO = Path(__file__).resolve().parent.parent

# name -> (what it tests, flags added to SHARED_FLAGS). Later flags win in vLLM's parser.
CONFIGS: dict[str, tuple[str, list[str]]] = {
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


# --- one config ------------------------------------------------------------------------------


def bench_metrics(requests: list[sim.Request], wall: float, cache: tuple[float, float] | None) -> dict:
    done = [r for r in requests if r.error is None and r.t_done is not None]
    ttft = [(r.t_first - r.t_arrive) * 1000 for r in done]
    tpot = [(r.t_done - r.t_first) / (r.generated - 1) * 1000 for r in done if r.generated > 1]
    e2e = [r.t_done - r.t_arrive for r in done]
    out_tokens = sum(r.generated for r in done)
    return {
        "requests": len(requests),
        "completed": len(done),
        "failed": len(requests) - len(done),
        "first_error": next((r.error for r in requests if r.error), None),
        "wall_s": wall,
        "req_per_s": len(done) / wall,
        "output_tok_per_s": out_tokens / wall,
        "prompt_tok_per_s": sum(r.ctx for r in done) / wall,
        "ttft_ms": {"p50": sim._pct(ttft, 50), "p95": sim._pct(ttft, 95)},
        "tpot_ms": {"p50": sim._pct(tpot, 50), "p95": sim._pct(tpot, 95)},
        "e2e_s": {"p50": sim._pct(e2e, 50), "p95": sim._pct(e2e, 95)},
        "prefix_cache_hit_rate": (cache[0] / cache[1]) if cache and cache[1] else None,
    }


async def drive(url: str, requests: list[sim.Request], seed: int, startup_timeout: float,
                proc: subprocess.Popen, log_path: Path, on_ready) -> dict:
    import aiohttp

    timeout = aiohttp.ClientTimeout(total=None, sock_read=600)
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), timeout=timeout) as session:
        await sim.wait_ready(session, url, proc, log_path, startup_timeout)
        model, _ = await sim.served_model(session, url)
        from transformers import AutoTokenizer

        vocab = AutoTokenizer.from_pretrained(model).vocab_size
        # Warm up so the first measured requests don't pay for lazy init.
        warm = [sim.Request(-1 - i, "chat", 0.0, 256, 0, 16) for i in range(4)]
        await asyncio.gather(*(sim.run_request(session, url, model, r, list(range(100, 356)), time.perf_counter()) for r in warm))

        capture = on_ready()
        before = await sim.prefix_cache_counters(session, url)
        wall = await sim.serve(session, url, model, requests, vocab, seed)
        after = await sim.prefix_cache_counters(session, url)
    cache = (after[0] - before[0], after[1] - before[1]) if before and after else None
    return {"metrics": bench_metrics(requests, wall, cache), "capture": capture}


def run_config(name: str, flags: list[str], args: argparse.Namespace, out_dir: Path, vllm_bin: str, me_bin: str) -> dict:
    cfg_dir = out_dir / name
    cfg_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {name}: {CONFIGS[name][0]}")
    if not wait_gpu_free():
        return {"name": name, "error": f"GPU busy ({max(gpu_memory_used_mib())} MiB used); stop other GPU work"}

    requests = sim.make_workload(args.n, args.seed, args.rate, tuple(args.mix), args.max_model_len)
    capture_s = max(30, int(requests[-1].t_arrive))  # the arrival window: steady load
    all_flags = ["--port", str(args.port), *SHARED_FLAGS, *flags]
    log_path = cfg_dir / "server.log"
    proc = sim.launch_vllm(vllm_bin, args.model, all_flags, log_path)
    profile_path = cfg_dir / "gpu_profile.json"

    def start_capture() -> subprocess.Popen:
        print(f"Capture: {capture_s}s -> {profile_path}")
        return subprocess.Popen(
            [me_bin, "gpu", "capture", "--duration", str(capture_s), "--interval", str(args.interval),
             "--no-input", "--out", str(profile_path)],
            stdout=open(cfg_dir / "capture.log", "w"), stderr=subprocess.STDOUT, cwd=REPO,
        )

    result: dict = {"name": name, "description": CONFIGS[name][0], "flags": flags,
                    "server_command": " ".join(["vllm", "serve", args.model, *all_flags])}
    t_start = time.monotonic()
    capture = None
    try:
        out = asyncio.run(drive(f"http://localhost:{args.port}", requests, args.seed, args.startup_timeout,
                                proc, log_path, start_capture))
        capture = out["capture"]
        result["bench"] = out["metrics"]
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
    result["elapsed_s"] = time.monotonic() - t_start

    if profile_path.exists():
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
    }


# --- summary ---------------------------------------------------------------------------------


def _f(v, fmt="{:.0f}"):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else fmt.format(v)


def write_summary(results: list[dict], out_dir: Path, args: argparse.Namespace) -> str:
    (out_dir / "summary.json").write_text(json.dumps({"args": vars(args), "results": results}, indent=2, default=str))
    lines = [
        f"# vLLM settings benchmark: {args.model}",
        "",
        f"Workload: {args.n} requests at {args.rate:g} req/s, mix chat/agent/doc {'/'.join(f'{m:g}' for m in args.mix)}, seed {args.seed}.",
        "",
        "## Benchmark (client side)",
        "",
        "| config | req/s | out tok/s | TTFT p50 | TTFT p95 | TPOT p50 | TPOT p95 | prefix hit | failed |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        b = r.get("bench")
        if not b:
            lines.append(f"| {r['name']} | error: {r.get('error', '?')[:80]} |||||||")
            continue
        lines.append(
            f"| {r['name']} | {b['req_per_s']:.2f} | {b['output_tok_per_s']:.0f} | {_f(b['ttft_ms']['p50'])}ms | "
            f"{_f(b['ttft_ms']['p95'])}ms | {_f(b['tpot_ms']['p50'], '{:.1f}')}ms | {_f(b['tpot_ms']['p95'], '{:.1f}')}ms | "
            f"{_f(b['prefix_cache_hit_rate'] and b['prefix_cache_hit_rate'] * 100)}% | {b['failed']} |"
        )
    lines += [
        "",
        "## gpu capture / assess",
        "",
        "| config | GPU util mean | mem max (MiB) | mem headroom | power mean / p95 (W) | SM clock | throttled | flags seen: seqs / mem / quant / prefix | findings |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        c = r.get("capture")
        if not c:
            lines.append(f"| {r['name']} | no profile: {r.get('capture_error') or r.get('error', '?')[:80]} ||||||||")
            continue
        s = c["serving"]
        flags_seen = f"{_f(s['max_num_seqs'])} / {_f(s['gpu_memory_utilization'], '{:g}')} / {s['quantization'] or '–'} / {s['enable_prefix_caching']}"
        findings = "; ".join(f"{f['severity']}: {f['kind']}" for f in c["findings"]) or "none"
        lines.append(
            f"| {r['name']} | {_f(c['gpu_util_pct']['mean'], '{:.1f}')}% | {_f(c['memory_used_mib_max'])} | "
            f"{_f(c['memory_headroom_pct'], '{:.1f}')}% | {_f(c['power_w']['mean'])} / {_f(c['power_w']['p95'])} | "
            f"{_f(c['sm_clock_mhz_mean'])} | {_f(c['throttle_fraction'] and c['throttle_fraction'] * 100)}% | {flags_seen} | {findings} |"
        )
    text = "\n".join(lines) + "\n"
    (out_dir / "summary.md").write_text(text)
    return text


# --- main ------------------------------------------------------------------------------------


def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)  # progress shows up live when logged to a file
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=list(CONFIGS), help="Run just these configs, in this order.")
    parser.add_argument("--list", action="store_true", help="Print the configs and exit.")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--n", type=int, default=240, help="Requests per config.")
    parser.add_argument("--rate", type=float, default=1.2, help="Arrivals per second; near the baseline's capacity so settings show.")
    parser.add_argument("--mix", type=float, nargs=3, default=(0.7, 0.2, 0.1), metavar=("CHAT", "AGENT", "DOC"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-model-len", type=int, default=8192, help="Workload scaling; keep in line with SHARED_FLAGS.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--interval", type=float, default=1.0, help="gpu capture sampling interval.")
    parser.add_argument("--startup-timeout", type=float, default=900)
    parser.add_argument("--out", type=Path, help="Results directory (default bench_results/<timestamp>).")
    parser.add_argument("--vllm-bin")
    parser.add_argument("--migration-eval", help="migration-eval executable (default: the repo's .venv).")
    args = parser.parse_args()

    if args.list:
        for name, (desc, flags) in CONFIGS.items():
            print(f"{name:16} {desc:45} {' '.join(flags)}")
        return
    if abs(sum(args.mix) - 1) > 1e-6:
        parser.error("--mix must sum to 1.")

    vllm_bin = sim.find_vllm(args.vllm_bin)
    me_bin = find_migration_eval(args.migration_eval)
    if max(gpu_memory_used_mib()) > 1024:
        sys.exit(f"The GPU already has {max(gpu_memory_used_mib())} MiB in use. Stop other vLLM servers / GPU jobs first.")

    out_dir = args.out or REPO / "bench_results" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Results: {out_dir}")

    results = []
    try:
        for name in args.only or list(CONFIGS):
            results.append(run_config(name, CONFIGS[name][1], args, out_dir, vllm_bin, me_bin))
            write_summary(results, out_dir, args)  # keep a partial summary as we go
    except KeyboardInterrupt:
        print("Stopped; writing what finished.")
    print()
    print(write_summary(results, out_dir, args))


if __name__ == "__main__":
    main()
