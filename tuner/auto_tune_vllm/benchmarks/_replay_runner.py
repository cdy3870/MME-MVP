"""Replay runner: sends a recorded workload to vLLM, open loop, and measures it (MME, MOD-137).

Run as a subprocess by ``benchmarks/replay.py``:

    python -m auto_tune_vllm.benchmarks._replay_runner --workload workload.jsonl \
        --url http://localhost:8000/v1 --model Qwen/Qwen3-8B --speed 4 --max-seconds 300 \
        --out results.json [--temperature-zero --max-tokens 256]

The workload (from ``migration-eval gpu size --replay-sample``) is one JSON object per line:
``{"offset_s": 12.5, "body": {OpenAI chat completions body}}``, offsets in the logged time
order. Requests go out at ``offset_s / speed`` whether or not earlier ones have finished
(open loop, like scripts/vllm_bench.py), so a server past capacity builds a queue instead of
the load backing off. Requests due after ``--max-seconds`` aren't sent; requests still running
``--grace-seconds`` later are cut off and counted incomplete.

Every response is streamed, so time to first token and the gaps between tokens are measured.
The results JSON has:

* ``metrics``: GuideLLM's names (``output_tokens_per_second_mean``,
  ``time_to_first_token_ms_p95``, ``inter_token_latency_ms_p99``, ``request_latency_p95``,
  ``requests_successful/errored/incomplete/total``, ...), so objectives, constraints and
  diagnosis symptoms work unchanged; plus ``max_token_gap_ms_*`` (the longest stall per
  request, as vllm_bench.py measures it);
* ``benchmarks[0].requests.successful``: each answer with its request, in the shape
  ``core/quality.py`` reads, for the quality check.
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Optional

import requests

MAX_WORKERS = 1024


@dataclass
class Outcome:
    status: str = "errored"  # successful, errored, incomplete
    t_send: float = 0.0
    t_first: Optional[float] = None
    t_done: Optional[float] = None
    chunk_times: list[float] = field(default_factory=list)
    output_tokens: int = 0
    text: str = ""
    error: Optional[str] = None


def prepare_body(body: dict, model: str, temperature_zero: bool, max_tokens: Optional[int]) -> dict:
    """The body to send: the target model, streaming with usage, greedy and capped when the
    quality check is on."""
    out = copy.deepcopy(body)
    out["model"] = model
    out["stream"] = True
    out["stream_options"] = {"include_usage": True}
    if temperature_zero:
        out["temperature"] = 0
        out.pop("top_p", None)
    if max_tokens is not None:
        limit = out.get("max_tokens") or out.get("max_completion_tokens")
        out["max_tokens"] = min(limit, max_tokens) if limit else max_tokens
        out.pop("max_completion_tokens", None)
    return out


def send(url: str, body: dict, deadline: float, read_timeout: float = 60.0) -> Outcome:
    """Send one request and stream the answer; stop at ``deadline`` (incomplete)."""
    outcome = Outcome(t_send=time.monotonic())
    try:
        with requests.post(f"{url}/chat/completions", json=body, stream=True, timeout=(10, read_timeout)) as r:
            if r.status_code >= 400:
                outcome.error = f"HTTP {r.status_code}: {r.text[:200]}"
                return outcome
            # chunk_size=None: each chunk as it arrives (the default buffers 512 bytes,
            # which would delay every token's arrival time).
            for raw in r.iter_lines(chunk_size=None):
                now = time.monotonic()
                if now > deadline:
                    outcome.status = "incomplete"
                    return outcome
                if not raw or not raw.startswith(b"data:"):
                    continue
                data = raw[5:].strip()
                if data == b"[DONE]":
                    break
                chunk = json.loads(data)
                if chunk.get("usage"):
                    outcome.output_tokens = chunk["usage"].get("completion_tokens") or outcome.output_tokens
                for choice in chunk.get("choices") or []:
                    delta = (choice.get("delta") or {}).get("content")
                    if delta:
                        if outcome.t_first is None:
                            outcome.t_first = now
                        outcome.chunk_times.append(now)
                        outcome.text += delta
        outcome.t_done = time.monotonic()
        if not outcome.output_tokens:
            outcome.output_tokens = len(outcome.chunk_times)
        outcome.status = "successful" if outcome.t_first is not None or outcome.output_tokens == 0 else "errored"
    except requests.RequestException as e:
        outcome.error = str(e)[:200]
        outcome.status = "incomplete" if time.monotonic() > deadline else "errored"
    return outcome


def _pct(values: list[float], q: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    rank = (len(ordered) - 1) * q / 100
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def _stats(name: str, values: list[float]) -> dict[str, float]:
    """``name_mean/median/min/max/p50/p90/p95/p99``, and ``name`` = the median (GuideLLM's
    convention), for whatever values there are."""
    if not values:
        return {}
    out = {
        f"{name}_mean": statistics.mean(values),
        f"{name}_median": statistics.median(values),
        f"{name}_min": min(values),
        f"{name}_max": max(values),
    }
    for q in (50, 90, 95, 99):
        out[f"{name}_p{q}"] = _pct(values, q)
    out[name] = out[f"{name}_median"]
    return out


def metrics(outcomes: list[Outcome], wall_s: float) -> dict[str, float]:
    ok = [o for o in outcomes if o.status == "successful" and o.t_done is not None]
    ttft = [(o.t_first - o.t_send) * 1000 for o in ok if o.t_first is not None]
    latency = [o.t_done - o.t_send for o in ok]
    itl = [  # mean gap per request, GuideLLM's definition
        (o.t_done - o.t_first) * 1000 / (o.output_tokens - 1)
        for o in ok if o.t_first is not None and o.output_tokens > 1
    ]  # fmt: skip
    gaps = [
        max(b - a for a, b in zip(o.chunk_times, o.chunk_times[1:])) * 1000
        for o in ok if len(o.chunk_times) > 1
    ]  # fmt: skip
    generated = sum(o.output_tokens or len(o.chunk_times) for o in outcomes)
    out: dict[str, float] = {
        "requests_total": len(outcomes),
        "requests_successful": len(ok),
        "requests_errored": sum(o.status == "errored" for o in outcomes),
        "requests_incomplete": sum(o.status == "incomplete" for o in outcomes),
        "wall_seconds": wall_s,
    }
    if wall_s > 0:
        # Every generated token counts, including cut-off requests': GPU work done.
        out["output_tokens_per_second_mean"] = generated / wall_s
        out["output_tokens_per_second"] = out["output_tokens_per_second_mean"]
        out["requests_per_second_mean"] = len(ok) / wall_s
        out["requests_per_second"] = out["requests_per_second_mean"]
    out.update(_stats("time_to_first_token_ms", ttft))
    out.update(_stats("request_latency", latency))
    out.update(_stats("inter_token_latency_ms", itl))
    out.update(_stats("max_token_gap_ms", gaps))
    return out


def replay(workload: list[dict], url: str, model: str, speed: float, max_seconds: float,
           grace_seconds: float, temperature_zero: bool, max_tokens: Optional[int]) -> dict[str, Any]:
    """Send the workload open loop; the results document (module docstring)."""
    due = [(item["offset_s"] / speed, item["body"]) for item in workload if item["offset_s"] / speed <= max_seconds]
    if not due:
        raise ValueError("no request falls within --max-seconds at this --speed")
    deadline_offset = min(max_seconds, due[-1][0]) + grace_seconds
    start = time.monotonic()
    deadline = start + deadline_offset
    outcomes: list[Optional[Outcome]] = [None] * len(due)
    sent_bodies = [None] * len(due)

    def run(i: int, body: dict) -> None:
        outcomes[i] = send(url, body, deadline)

    with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(due))) as pool:
        for i, (at, body) in enumerate(due):
            wait = start + at - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            sent_bodies[i] = prepare_body(body, model, temperature_zero, max_tokens)
            pool.submit(run, i, sent_bodies[i])
    wall = time.monotonic() - start
    done = [o or Outcome(status="incomplete") for o in outcomes]
    successful = [
        {"request_args": {"body": {"messages": b.get("messages")}}, "output": o.text}
        for o, b in zip(done, sent_bodies) if o.status == "successful"
    ]  # fmt: skip
    return {
        "kind": "mme-replay",
        "speed": speed,
        "metrics": metrics(done, wall),
        "errors": sorted({o.error for o in done if o.error})[:10],
        "benchmarks": [{"requests": {"successful": successful}}],
    }


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--workload", required=True)
    p.add_argument("--url", required=True, help="vLLM's OpenAI base URL, e.g. http://localhost:8000/v1")
    p.add_argument("--model", required=True)
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--max-seconds", type=float, default=300)
    p.add_argument("--grace-seconds", type=float, default=30)
    p.add_argument("--temperature-zero", action="store_true")
    p.add_argument("--max-tokens", type=int)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.speed <= 0:
        p.error("--speed must be positive")
    with open(a.workload) as f:
        workload = [json.loads(line) for line in f if line.strip()]
    results = replay(workload, a.url.rstrip("/"), a.model, a.speed, a.max_seconds, a.grace_seconds,
                     a.temperature_zero, a.max_tokens)  # fmt: skip
    with open(a.out, "w") as f:
        json.dump(results, f)
    m = results["metrics"]
    print(f"replayed {m['requests_total']}: {m['requests_successful']} ok, {m['requests_errored']} errored, "
          f"{m['requests_incomplete']} incomplete in {m['wall_seconds']:.0f}s")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
