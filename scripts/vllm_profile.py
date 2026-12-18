"""Kernel-level profiling for MOD-136 row 11: where GPU time goes, and what CUDA graphs and the
attention backend change.

For each variant:

  default      the MOD-136 baseline (vLLM picks the attention backend; FLASH_ATTN on an L40)
  eager        --enforce-eager: no CUDA graphs, no torch.compile
  flash-attn   --attention-backend FLASH_ATTN
  flashinfer   --attention-backend FLASHINFER

the script runs the baseline workload at --rate (pick the near-capacity rate, so the GPU is busy
but not drowning) through vllm_bench.py's harness, with vLLM's torch profiler enabled. Partway
through (--profile-start seconds into the replay) it calls /start_profile, and /stop_profile
--profile-seconds later. The worker's trace is then read back: GPU kernel time by category
(attention, GEMM, norm, ...) and the top kernels. The replay's own numbers (throughput, TPOT,
TTFT) come along, so each variant's speed sits next to its kernel mix.

With --nsys, and Nsight Systems' `nsys` on PATH, one more run wraps the default server in
`nsys profile -t cuda,nvtx`, capturing the same window through vLLM's CUDA profiler hooks, and
writes `nsys stats`' kernel summary. Nsight isn't installed on every box; without it the step
is skipped with a note.

Output (--out, default bench_results/profile-<timestamp>/):

  <variant>/               the harness's run folder (server.log, bench.json, requests.csv, ...)
  <variant>/torch_traces/  vLLM's torch profiler output (*.json.gz, open in Perfetto)
  nsys/                    report.nsys-rep and kernels.csv, with --nsys
  kernels.json, kernels.md breakdown per variant

Run with the vLLM env's Python, with the GPU to itself:

    conda activate vllm
    python scripts/vllm_profile.py --rate 2              # four variants, ~30 min
    python scripts/vllm_profile.py --rate 2 --only default eager --nsys
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_serve_sim as sim  # noqa: E402
import vllm_bench as bench  # noqa: E402

VARIANTS: dict[str, bench.Config] = {
    "default": ("baseline flags; vLLM picks the attention backend", []),
    "eager": ("no CUDA graphs or torch.compile", ["--enforce-eager"]),
    "flash-attn": ("FlashAttention backend", ["--attention-backend", "FLASH_ATTN"]),
    "flashinfer": ("FlashInfer backend", ["--attention-backend", "FLASHINFER"]),
}

# First match wins, so specific patterns come before broad ones. torch.compile's fused Triton
# kernels are named after what they fuse (an RMSNorm has rsqrt and mean in it).
CATEGORIES: list[tuple[str, tuple[str, ...]]] = [
    # Before attention: the KV write is named reshape_and_cache_flash, which also says "flash".
    ("kv cache write", ("reshape_and_cache", "concat_and_cache")),
    ("attention", ("flash", "fmha", "attn", "attention", "paged", "batchprefill", "batchdecode", "batch_prefill", "batch_decode")),
    ("gemm", ("gemm", "cutlass", "xmma", "cublas", "matmul", "nvjet", "splitk", "sm80_", "sm86_", "sm89_", "sm90_", "ampere_", "ada_")),
    ("norm", ("rms_norm", "rmsnorm", "layer_norm", "layernorm", "rsqrt")),
    ("activation", ("silu", "act_and_mul", "gelu", "sigmoid")),
    ("rotary", ("rotary", "rope")),
    ("sampling", ("topk", "top_k", "softmax", "sampl", "argmax", "argsort", "radix", "sort")),
    ("triton fused (other)", ("triton_",)),
    ("memory", ("memcpy", "memset", "copy", "fill", "cat_", "index", "gather", "scatter")),
]


def categorize(kernel: str) -> str:
    name = kernel.lower()
    for category, patterns in CATEGORIES:
        if any(p in name for p in patterns):
            return category
    return "other"


def read_trace(path: Path) -> list[tuple[str, float]]:
    """(kernel name, duration µs) for every GPU kernel, memcpy and memset in a Chrome trace."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        data = json.load(f)
    events = data.get("traceEvents", data) if isinstance(data, dict) else data
    out = []
    for e in events:
        if not isinstance(e, dict) or e.get("ph") != "X":
            continue
        cat = str(e.get("cat", "")).lower()
        if cat in ("kernel", "gpu_memcpy", "gpu_memset"):
            out.append((str(e.get("name", "?")), float(e.get("dur", 0.0))))
    return out


def kernel_breakdown(kernels: list[tuple[str, float]], top: int = 12) -> dict:
    total_us = sum(d for _, d in kernels)
    by_cat: dict[str, float] = {}
    by_name: dict[str, list[float]] = {}
    for name, dur in kernels:
        by_cat[categorize(name)] = by_cat.get(categorize(name), 0.0) + dur
        by_name.setdefault(name, []).append(dur)
    ranked = sorted(by_name.items(), key=lambda kv: -sum(kv[1]))[:top]
    return {
        "total_ms": total_us / 1000,
        "kernels": len(kernels),
        "by_category_ms": {c: v / 1000 for c, v in sorted(by_cat.items(), key=lambda kv: -kv[1])},
        "top": [{"name": n, "category": categorize(n), "ms": sum(d) / 1000, "count": len(d)} for n, d in ranked],
    }


def trace_files(directory: Path) -> list[Path]:
    return sorted(p for p in directory.rglob("*") if p.is_file() and (p.name.endswith(".json.gz") or p.name.endswith(".json")))


def attention_backend(log_text: str) -> str | None:
    found = re.findall(r"Using (\w+) attention backend", log_text)
    return found[-1] if found else None


def profiler_hook(start_s: float, seconds: float):
    """An on_serving hook for vllm_bench.run_config: profile a window of the replay."""

    async def hook(session, url: str) -> None:
        await asyncio.sleep(start_s)
        async with session.post(f"{url}/start_profile", json={}) as r:
            print(f"  /start_profile -> {r.status}")
        await asyncio.sleep(seconds)
        async with session.post(f"{url}/stop_profile", json={}) as r:  # returns once traces are written
            print(f"  /stop_profile -> {r.status}")

    return hook


def run_metrics(result: dict) -> dict:
    b = result.get("bench") or {}
    return {
        "output_tok_per_s": b.get("output_tok_per_s"),
        "goodput_req_per_s": b.get("goodput_req_per_s"),
        "ttft_ms_p99": bench.dig(b, "ttft_ms.p99"),
        "tpot_ms_p50": bench.dig(b, "tpot_ms.p50"),
        "tpot_ms_p99": bench.dig(b, "tpot_ms.p99"),
    }


def write_report(report: dict, out_dir: Path, args: argparse.Namespace) -> str:
    (out_dir / "kernels.json").write_text(json.dumps(report, indent=2))
    lines = [
        f"# Kernel profile: {args.model}",
        "",
        f"Baseline workload at {args.rate:g} req/s; torch profiler on for {args.profile_seconds:g}s, "
        f"{args.profile_start:g}s into the replay. Kernel time is summed GPU time in that window.",
        "",
        "## Speed per variant (whole replay)",
        "",
        "| variant | flags | attention backend | out tok/s | goodput/s | TTFT p99 | TPOT p50 | TPOT p99 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    f = bench._f
    for name, v in report["variants"].items():
        if "error" in v:
            lines.append(f"| {name} | `{' '.join(VARIANTS.get(name, ('', []))[1])}` | error: {v['error'][:100]} | | | | | |")
            continue
        m = v["metrics"]
        lines.append(
            f"| {name} | `{' '.join(v['flags']) or '(baseline flags)'}` | {v.get('attention_backend') or '–'} | "
            f"{f(m['output_tok_per_s'])} | {f(m['goodput_req_per_s'], '{:.2f}')} | {f(m['ttft_ms_p99'])}ms | "
            f"{f(m['tpot_ms_p50'], '{:.1f}')}ms | {f(m['tpot_ms_p99'], '{:.1f}')}ms |"
        )
    cats = list(dict.fromkeys(c for v in report["variants"].values() for c in (v.get("kernels") or {}).get("by_category_ms", {})))
    lines += ["", "## GPU kernel time by category (share of the window's kernel time)", "",
              "| variant | kernel ms | " + " | ".join(cats) + " |", "|---|---|" + "---|" * len(cats)]
    for name, v in report["variants"].items():
        k = v.get("kernels")
        if not k or not k["total_ms"]:
            lines.append(f"| {name} | no trace: {v.get('trace_note', v.get('error', '?'))[:80]} |" + " |" * len(cats))
            continue
        shares = " | ".join(f"{k['by_category_ms'].get(c, 0) / k['total_ms']:.0%}" for c in cats)
        lines.append(f"| {name} | {k['total_ms']:.0f} | {shares} |")
    for name, v in report["variants"].items():
        k = v.get("kernels")
        if not k or not k["top"]:
            continue
        lines += ["", f"### Top kernels: {name}", "", "| kernel | category | ms | calls |", "|---|---|---|---|"]
        for t in k["top"]:
            lines.append(f"| `{t['name'][:90]}` | {t['category']} | {t['ms']:.1f} | {t['count']} |")
    if report.get("nsys"):
        lines += ["", "## Nsight Systems", "", report["nsys"].get("note", "")]
    text = "\n".join(lines) + "\n"
    (out_dir / "kernels.md").write_text(text)
    return text


def bench_args(args: argparse.Namespace, out_dir: Path) -> argparse.Namespace:
    return bench.parse_args([
        "--group", "baseline", "--rate", str(args.rate), "--window", str(args.window), "--grace", str(args.grace),
        "--model", args.model, "--port", str(args.port), "--startup-timeout", str(args.startup_timeout),
        "--out", str(out_dir), "--no-capture",
    ])


def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rate", type=float, required=True, help="Arrivals per second (the near-capacity rate).")
    parser.add_argument("--only", nargs="+", choices=list(VARIANTS))
    parser.add_argument("--nsys", action="store_true", help="Also profile the default variant under Nsight Systems.")
    parser.add_argument("--window", type=float, default=120, help="Seconds of arrivals per run.")
    parser.add_argument("--grace", type=float, default=60)
    parser.add_argument("--profile-start", type=float, default=60, help="Seconds into the replay to start profiling.")
    parser.add_argument("--profile-seconds", type=float, default=5, help="How long to profile (traces grow fast).")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--startup-timeout", type=float, default=900)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--vllm-bin")
    args = parser.parse_args()

    out_dir = (args.out or bench.REPO / "bench_results" / f"profile-{datetime.now():%Y%m%d-%H%M%S}").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    vllm_bin = sim.find_vllm(args.vllm_bin)
    bargs = bench_args(args, out_dir)
    hook = profiler_hook(args.profile_start, args.profile_seconds)
    report: dict = {"rate": args.rate, "variants": {}}
    print(f"Results: {out_dir}")

    for name in args.only or list(VARIANTS):
        desc, flags = VARIANTS[name]
        trace_dir = out_dir / name / "torch_traces"
        trace_dir.mkdir(parents=True, exist_ok=True)
        profiler = {"profiler": "torch", "torch_profiler_dir": str(trace_dir), "torch_profiler_with_stack": False}
        run = {"name": name, "config": name, "description": desc, "rate": args.rate, "repeat": 1,
               "flags": [*flags, "--profiler-config", json.dumps(profiler)]}
        result = bench.run_config(run, bargs, out_dir, vllm_bin, None, on_serving=hook)
        entry: dict = {"flags": flags, "metrics": run_metrics(result)}
        if result.get("error"):
            entry["error"] = result["error"]
        log = out_dir / name / "server.log"
        entry["attention_backend"] = attention_backend(log.read_text(errors="replace")) if log.exists() else None
        kernels = [k for p in trace_files(trace_dir) for k in read_trace(p)]
        entry["kernels"] = kernel_breakdown(kernels)
        if not kernels:
            entry["trace_note"] = "no GPU kernels in the traces (profiler didn't run, or captured CPU only)"
        report["variants"][name] = entry
        write_report(report, out_dir, args)

    if args.nsys:
        nsys = shutil.which("nsys")
        if not nsys:
            report["nsys"] = {"note": "Skipped: `nsys` isn't on PATH. Install Nsight Systems (needs root) to add this run."}
        else:
            nsys_dir = out_dir / "nsys"
            nsys_dir.mkdir(exist_ok=True)
            prefix = [nsys, "profile", "-t", "cuda,nvtx", "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
                      "--force-overwrite=true", "-o", str(nsys_dir / "report")]
            run = {"name": "nsys/default", "config": "default", "description": "default under Nsight Systems",
                   "rate": args.rate, "repeat": 1, "launch_prefix": prefix,
                   "flags": ["--profiler-config", json.dumps({"profiler": "cuda"})]}
            result = bench.run_config(run, bargs, out_dir, vllm_bin, None, on_serving=hook)
            rep = nsys_dir / "report.nsys-rep"
            if rep.exists():
                stats = subprocess.run([nsys, "stats", "--report", "cuda_gpu_kern_sum", "--format", "csv",
                                        "--output", str(nsys_dir / "kernels"), str(rep)], capture_output=True, text=True)
                report["nsys"] = {"note": f"Report: `{rep}`; kernel summary: `nsys/kernels*.csv` "
                                          f"(nsys stats exit {stats.returncode}).", "error": result.get("error")}
            else:
                report["nsys"] = {"note": f"nsys produced no report ({result.get('error') or 'see nsys/default/server.log'})."}
    print()
    print(write_report(report, out_dir, args))


if __name__ == "__main__":
    main()
