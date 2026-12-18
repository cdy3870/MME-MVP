"""Replay DeepSeek-style serving traffic against a real vLLM server, so `gpu capture` measures
something that looks like production inference, including a vLLM process it can read flags from.

What it does:

  Server      Starts `vllm serve` (Qwen/Qwen3-8B by default) with explicit flags, waits for it
              to come up, and shuts it down at the end. Pass --url to use a server that is
              already running instead.
  Workload    Poisson arrivals with a chat / agent / doc mix. Each request has a context
              length, a cached prefix and an output length, drawn like make_workload in the
              "Serve Like DeepSeek" simulator, scaled so context + output fits --max-model-len.
  Prefix      Each class shares a prefix (think system prompt or repeated document). Requests
  cache       send the first `cached` tokens of it followed by fresh tokens, so vLLM's
              automatic prefix caching serves that part from KV it already holds.
  Batching    vLLM does continuous batching and chunked prefill; --max-num-seqs caps how many
              requests decode at once.

Prompts are random token ids sent to /v1/completions with ignore_eos, so every request
generates exactly its drawn output length. TTFT and TPOT are measured client side from the
stream; the prefix cache hit rate comes from vLLM's /metrics.

Not a project dependency. Run it with the Python from the vLLM conda env (it has vllm,
aiohttp, transformers and numpy); the vllm binary next to that Python is used to start the
server:

    conda activate vllm
    python scripts/gpu_serve_sim.py                         # 300 requests at 1 req/s, ~5 min
    python scripts/gpu_serve_sim.py --rate 2 --n 600        # past saturation for Qwen3-8B on one RTX A6000
    python scripts/gpu_serve_sim.py --mix 0.2 0.7 0.1       # mostly agent traffic
    python scripts/gpu_serve_sim.py --url http://localhost:8000   # existing server
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# class -> (median context, lognormal sigma, max context, mean output, cache ratio)
# Same shape as the simulator's CLASS_SPEC, written for a 1024-token window and scaled to
# --max-model-len at run time (contexts only; outputs scale by OUTPUT_SCALE).
BASE_WINDOW = 1024
SCALED_SPEC = {
    "chat": (160, 0.6, 512, 48, 0.3),
    "agent": (480, 0.4, 768, 24, 0.8),
    "doc": (720, 0.3, 896, 96, 0.1),
}
OUTPUT_SCALE = 4  # 8x longer contexts with 8x longer outputs would mostly measure decode
BLOCK = 16  # cached prefixes are whole KV blocks (vLLM's default block size)

# The simulator's CLASS_SPEC at full size, for --unscaled: nothing is shrunk to fit the server's
# window, so long agent and doc requests exceed it and vLLM rejects them (HTTP 400). That is the
# point: it shows what a context limit and a KV cache budget cost on real traffic.
CLASS_SPEC = {
    "chat": (2000, 0.6, 16000, 300, 0.3),
    "agent": (40000, 0.4, 64000, 150, 0.8),
    "doc": (150000, 0.5, 400000, 500, 0.1),
}
UNSCALED_MIN_CTX = 128


@dataclass
class Request:
    id: int
    cls: str
    t_arrive: float
    ctx: int  # prompt tokens
    cached: int  # of which shared with the class prefix
    out: int  # tokens to generate
    # Filled in while serving (seconds since the run started).
    t_first: float | None = None
    t_done: float | None = None
    generated: int = 0
    error: str | None = None
    # ok | rejected (HTTP 400, e.g. longer than --max-model-len) | error | unfinished (cut off at
    # the end of the run). None while in flight or never sent.
    status: str | None = None
    t_last: float | None = None  # last token chunk, to measure gaps between chunks
    max_gap: float = 0.0  # longest wait between two token chunks (s): decode stalls behind prefill


# --- workload --------------------------------------------------------------------------------


def make_workload(
    n: int, seed: int, rate: float, mix: tuple[float, ...], max_len: int, unscaled: bool = False
) -> list[Request]:
    """Draw n requests: gaps, classes, then per request ctx / cached / out, in that order.

    Scaled (default): SCALED_SPEC stretched to max_len, every request fits the window.
    Unscaled: CLASS_SPEC as is and max_len is ignored, so requests can exceed the window.
    """
    spec = CLASS_SPEC if unscaled else SCALED_SPEC
    scale = 1.0 if unscaled else max_len / BASE_WINDOW
    out_scale = 1 if unscaled else OUTPUT_SCALE
    min_ctx = UNSCALED_MIN_CTX if unscaled else BLOCK

    rng = np.random.default_rng(seed)
    t_arrive = np.cumsum(rng.exponential(1 / rate, size=n))
    classes = rng.choice(list(spec), size=n, p=list(mix))

    requests = []
    for i in range(n):
        cls = str(classes[i])
        median, sigma, cap, mean_out, ratio = spec[cls]
        ctx = int(min(cap * scale, max(min_ctx, rng.lognormal(math.log(median * scale), sigma))))
        cached = int(ctx * ratio * rng.uniform(0.5, 1.0)) // BLOCK * BLOCK
        out = int(max(1, rng.poisson(mean_out * out_scale)))
        if not unscaled:
            ctx = min(ctx, max_len - out)  # prompt + output must fit the context window
        cached = min(cached, (ctx - 1) // BLOCK * BLOCK)  # always prefill at least one token
        requests.append(Request(i, cls, float(t_arrive[i]), ctx, cached, out))
    return requests


def make_window_workload(seed: int, rate: float, mix: tuple[float, ...], window_s: float) -> list[Request]:
    """Unscaled requests arriving in the first window_s seconds (a fixed-length run at any rate)."""
    n = int(math.ceil(rate * window_s * 1.5)) + 20  # comfortably more than will arrive
    return [r for r in make_workload(n, seed, rate, mix, 0, unscaled=True) if r.t_arrive <= window_s]


# --- server ----------------------------------------------------------------------------------


def find_vllm(explicit: str | None) -> str:
    if explicit:
        return explicit
    beside = Path(sys.executable).with_name("vllm")
    if beside.exists():
        return str(beside)
    found = shutil.which("vllm")
    if found:
        return found
    sys.exit("Can't find the vllm binary. Run this with the vLLM env's Python (conda activate vllm) or pass --vllm-bin.")


def launch_vllm(vllm_bin: str, model: str, flags: list[str], log_path: Path, prefix: list[str] = ()) -> subprocess.Popen:
    """Start `vllm serve model *flags` in its own process group, logging to log_path.

    prefix wraps the command, e.g. ["nsys", "profile", ...] to run the server under a profiler.
    """
    cmd = [*prefix, vllm_bin, "serve", model, *flags]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "w")
    print(f"Starting: {' '.join(cmd[1:])}")
    print(f"Server log: {log_path}")
    # Own process group, so shutdown also reaches the engine-core child.
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def start_server(args: argparse.Namespace) -> tuple[subprocess.Popen, Path]:
    flags = [
        "--port", str(args.port),
        "--dtype", "bfloat16",
        "--max-model-len", str(args.max_model_len),
        "--max-num-seqs", str(args.max_num_seqs),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--enable-prefix-caching",
        *args.vllm_arg,
    ]
    log_path = Path(args.server_log)
    return launch_vllm(find_vllm(args.vllm_bin), args.model, flags, log_path), log_path


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    print("Stopping vLLM server...")
    try:
        os.killpg(proc.pid, signal.SIGINT)
        proc.wait(timeout=30)
    except (subprocess.TimeoutExpired, ProcessLookupError):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


async def wait_ready(session, url: str, proc: subprocess.Popen | None, log_path: Path | None, timeout: float) -> None:
    import aiohttp

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            tail = log_path.read_text().splitlines()[-25:] if log_path else []
            sys.exit("vLLM server exited during startup. Last log lines:\n" + "\n".join(tail))
        try:
            async with session.get(f"{url}/health", timeout=aiohttp.ClientTimeout(total=2)) as r:
                if r.status == 200:
                    return
        except (aiohttp.ClientError, asyncio.TimeoutError):
            pass
        await asyncio.sleep(2)
    sys.exit(f"vLLM server not ready after {timeout:.0f}s.")


async def served_model(session, url: str) -> tuple[str, int | None]:
    async with session.get(f"{url}/v1/models") as r:
        data = (await r.json())["data"][0]
    return data["id"], data.get("max_model_len")


async def prefix_cache_counters(session, url: str) -> tuple[float, float] | None:
    """(hits, queries) in tokens from vLLM's Prometheus metrics, or None if not exposed."""
    try:
        async with session.get(f"{url}/metrics") as r:
            text = await r.text()
    except Exception:
        return None
    totals = {}
    for name in ("hits", "queries"):
        values = re.findall(rf"^vllm:prefix_cache_{name}(?:_total)?(?:{{[^}}]*}})? ([0-9.e+]+)$", text, re.M)
        if not values:
            return None
        totals[name] = sum(float(v) for v in values)
    return totals["hits"], totals["queries"]


# --- client ----------------------------------------------------------------------------------


async def run_request(session, url: str, model: str, req: Request, prompt: list[int], start: float) -> None:
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": req.out,
        "ignore_eos": True,
        "temperature": 0.0,
        "stream": True,
        "return_token_ids": True,  # exact per-chunk counts; text can be empty mid-UTF-8
    }
    # vLLM uses X-Request-Id as the request id, so server traces can be joined to these timings.
    headers = {"X-Request-Id": f"req-{req.id}"}
    try:
        async with session.post(f"{url}/v1/completions", json=body, headers=headers) as r:
            if r.status != 200:
                req.error = f"HTTP {r.status}: {(await r.text())[:200]}"
                req.status = "rejected" if r.status == 400 else "error"
                return
            async for raw in r.content:
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                choices = json.loads(data).get("choices") or [{}]
                n_tokens = len(choices[0].get("token_ids") or [])
                if n_tokens:
                    now = time.perf_counter() - start
                    if req.t_first is None:
                        req.t_first = now
                    else:
                        req.max_gap = max(req.max_gap, now - req.t_last)
                    req.t_last = now
                    req.generated += n_tokens
    except asyncio.CancelledError:
        req.status = "unfinished"  # cut off at the end of the run; closing the stream aborts it in vLLM
        raise
    except Exception as exc:  # noqa: BLE001 - report and keep the run going
        req.error = f"{type(exc).__name__}: {exc}"
        req.status = "error"
        return
    req.t_done = time.perf_counter() - start
    req.status = "ok"


async def serve(
    session, url: str, model: str, requests: list[Request], vocab: int, seed: int,
    drain_timeout: float | None = None,
) -> float:
    """Replay `requests` in real time. Returns wall time in seconds.

    drain_timeout: once every request is sent, wait at most this long for the rest, then cancel
    what is still running and mark it unfinished. None waits for everything (fine below capacity,
    endless above it).
    """
    rng = np.random.default_rng(seed + 1)
    classes = dict.fromkeys(r.cls for r in requests)
    prefix_len = {cls: max(r.cached for r in requests if r.cls == cls) for cls in classes}
    prefix = {cls: rng.integers(vocab, size=length).tolist() for cls, length in prefix_len.items()}

    start = time.perf_counter()
    tasks = []

    async def progress() -> None:
        last_t, last_tokens = 0.0, 0
        while True:
            await asyncio.sleep(5)
            t = time.perf_counter() - start
            arrived = sum(r.t_arrive <= t for r in requests)
            done = sum(r.status is not None for r in requests)
            rejected = sum(r.status == "rejected" for r in requests)
            tokens = sum(r.generated for r in requests)
            print(
                f"  t={t:6.1f}s  arrived {arrived:4d}  in flight {arrived - done:3d}  done {done:4d}  "
                f"rejected {rejected:4d}  {(tokens - last_tokens) / (t - last_t):7.0f} out tok/s"
            )
            last_t, last_tokens = t, tokens

    reporter = asyncio.create_task(progress())
    for req in requests:
        delay = req.t_arrive - (time.perf_counter() - start)
        if delay > 0:
            await asyncio.sleep(delay)
        prompt = prefix[req.cls][: req.cached] + rng.integers(vocab, size=req.ctx - req.cached).tolist()
        tasks.append(asyncio.create_task(run_request(session, url, model, req, prompt, start)))
    if drain_timeout is None or not tasks:
        await asyncio.gather(*tasks)
    else:
        _, pending = await asyncio.wait(tasks, timeout=drain_timeout)
        if pending:
            print(f"  drain timeout ({drain_timeout:g}s): cancelling {len(pending)} unfinished requests")
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
    reporter.cancel()
    return time.perf_counter() - start


# --- report ----------------------------------------------------------------------------------


def _pct(values: list[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else float("nan")


def report(requests: list[Request], wall: float, cache: tuple[float, float] | None) -> None:
    done = [r for r in requests if r.status == "ok"]
    failed = [r for r in requests if r.status == "error"]
    rejected = [r for r in requests if r.status == "rejected"]
    unfinished = [r for r in requests if r.status == "unfinished"]
    print()
    print(f"{'class':6} {'n':>5} {'TTFT p50':>9} {'TTFT p95':>9} {'TPOT p50':>9} {'TPOT p95':>9} {'E2E p95':>9}")
    for cls in [*dict.fromkeys(r.cls for r in requests), "all"]:
        rows = [r for r in done if cls in ("all", r.cls)]
        if not rows:
            continue
        ttft = [(r.t_first - r.t_arrive) * 1000 for r in rows]
        tpot = [(r.t_done - r.t_first) / (r.generated - 1) * 1000 for r in rows if r.generated > 1]
        e2e = [(r.t_done - r.t_arrive) for r in rows]
        print(
            f"{cls:6} {len(rows):5d} {_pct(ttft, 50):7.0f}ms {_pct(ttft, 95):7.0f}ms "
            f"{_pct(tpot, 50):7.1f}ms {_pct(tpot, 95):7.1f}ms {_pct(e2e, 95):8.1f}s"
        )

    out_tokens = sum(r.generated for r in done)
    prompt_tokens = sum(r.ctx for r in done)
    shared = sum(r.cached for r in done)
    print()
    print(f"Wall time:          {wall:.1f}s for {len(done)} requests ({len(done) / wall:.2f} req/s)")
    if rejected:
        print(f"Rejected:           {len(rejected)} (longer than the server's window; first: {rejected[0].error[:120]})")
    if unfinished:
        print(f"Unfinished:         {len(unfinished)} (still running at the drain timeout)")
    if failed:
        print(f"Failed:             {len(failed)} (first: {failed[0].error})")
    print(f"Output tokens:      {out_tokens:,} ({out_tokens / wall:,.0f} tok/s)")
    print(f"Prompt tokens:      {prompt_tokens:,} ({prompt_tokens / wall:,.0f} tok/s), {shared:,} in shared prefixes ({shared / max(prompt_tokens, 1):.0%})")
    if cache and cache[1] > 0:
        print(f"Prefix cache:       {cache[0]:,.0f} of {cache[1]:,.0f} prompt tokens hit ({cache[0] / cache[1]:.0%}, from vLLM /metrics)")


# --- main ------------------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen3-8B", help="Model to serve (default: Qwen/Qwen3-8B).")
    parser.add_argument("--n", type=int, default=300, help="Requests to replay.")
    parser.add_argument("--rate", type=float, default=1.0, help="Mean arrivals per second (one RTX A6000 keeps up with ~1.4).")
    parser.add_argument("--mix", type=float, nargs=3, default=(0.7, 0.2, 0.1), metavar=("CHAT", "AGENT", "DOC"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--unscaled", action="store_true",
                        help="Use the simulator's full-size CLASS_SPEC (contexts up to 400k): requests longer than the window are sent anyway and rejected.")
    parser.add_argument("--drain-timeout", type=float,
                        help="After the last request is sent, wait at most this many seconds, then cancel the rest (use when past capacity).")
    server = parser.add_argument_group("server")
    server.add_argument("--url", help="Use a vLLM server already running here instead of starting one.")
    server.add_argument("--port", type=int, default=8000)
    server.add_argument("--max-model-len", type=int, default=8192, help="Context window; the workload scales to it.")
    server.add_argument("--max-num-seqs", type=int, default=64, help="Max requests decoding at once.")
    server.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    server.add_argument("--vllm-arg", action="append", default=[], help="Extra flag for `vllm serve` (repeatable), e.g. --vllm-arg=--enforce-eager.")
    server.add_argument("--vllm-bin", help="vllm executable (default: the one next to this Python, else PATH).")
    server.add_argument("--server-log", default="vllm_server.log", help="Where the started server logs to.")
    server.add_argument("--startup-timeout", type=float, default=900, help="Seconds to wait for the server (first run downloads the model).")
    args = parser.parse_args()
    if abs(sum(args.mix) - 1) > 1e-6:
        parser.error("--mix must sum to 1.")
    return args


async def amain(args: argparse.Namespace, proc: subprocess.Popen | None, log_path: Path | None) -> None:
    try:
        import aiohttp
    except ImportError:
        sys.exit("Missing aiohttp. Run this with the vLLM env's Python (conda activate vllm).")

    url = (args.url or f"http://localhost:{args.port}").rstrip("/")
    timeout = aiohttp.ClientTimeout(total=None, sock_read=600)
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), timeout=timeout) as session:
        await wait_ready(session, url, proc, log_path, args.startup_timeout if proc else 10)
        model, max_len = await served_model(session, url)
        max_len = min(max_len or args.max_model_len, args.max_model_len)

        try:
            from transformers import AutoTokenizer

            vocab = AutoTokenizer.from_pretrained(model).vocab_size  # regular tokens only, no specials
        except Exception:  # noqa: BLE001
            vocab = 32000
            print(f"Couldn't load the tokenizer for {model}; drawing prompt tokens from the first {vocab} ids.")

        requests = make_workload(args.n, args.seed, args.rate, tuple(args.mix), max_len, unscaled=args.unscaled)
        counts = {cls: sum(r.cls == cls for r in requests) for cls in SCALED_SPEC}
        if args.unscaled:
            too_long = sum(r.ctx + r.out > max_len for r in requests)
            print(f"Unscaled workload: {too_long} of {len(requests)} requests are longer than the {max_len}-token window.")
        print(f"Server: {url}, model {model}, context {max_len}")
        print(
            f"Workload: {args.n} requests over ~{requests[-1].t_arrive:.0f}s at {args.rate:g} req/s, "
            + ", ".join(f"{c} {n}" for c, n in counts.items())
        )
        print("Serving. Run `migration-eval gpu capture` in another terminal now. Ctrl-C stops.")

        before = await prefix_cache_counters(session, url)
        wall = await serve(session, url, model, requests, vocab, args.seed, args.drain_timeout)
        after = await prefix_cache_counters(session, url)
        cache = (after[0] - before[0], after[1] - before[1]) if before and after else None
    report(requests, wall, cache)


def main() -> None:
    args = parse_args()
    proc, log_path = start_server(args) if not args.url else (None, None)
    try:
        asyncio.run(amain(args, proc, log_path))
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        if proc is not None:
            stop_server(proc)


if __name__ == "__main__":
    main()
