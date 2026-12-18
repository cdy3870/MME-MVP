"""Explain the p99 for MOD-136: for the slowest requests, which phase grew (queued, prefill,
decode), and which tuning-reference row that points to.

Runs the baseline workload once at --rate (pick the overloaded rate) through vllm_bench.py's
harness, with vLLM's request tracing on (--otlp-traces-endpoint, --collect-detailed-traces all).
A small OTLP/HTTP receiver in this script collects one span per finished request, carrying
vLLM's own timings: time in queue, prefill (scheduled to first token), decode (first to last
token). Spans are joined to the client's timings by the X-Request-Id the harness sends, and to
the /metrics time series to tell whether preemptions happened while a request was running.

For the slowest 1% of completed requests (at least --min-slow), by TTFT and by end-to-end time,
each phase is compared with its median over all completed requests; the phase that grew most
is the cause:

  queue    -> row 3 (max concurrent requests) or plain capacity: requests waited to be scheduled
  prefill  -> row 6 (tokens per step): the prompt was prefilled slowly, in small chunks or
              behind other prompts
  decode   -> row 2 (GPU memory budget) if preemptions happened while it ran: it lost its KV
              cache and was recomputed; otherwise row 3 / row 6: decode steps slowed by a big
              batch or by prefill chunks interleaved with them (see the token gap)

Output (--out, default bench_results/trace-<timestamp>/):

  baseline/      the harness's run folder (server.log, bench.json, requests.csv, timeseries.csv)
  spans.jsonl    every span received
  p99.json, p99.md

Run with the vLLM env's Python (it has the OpenTelemetry packages), with the GPU to itself:

    conda activate vllm
    python scripts/vllm_trace_p99.py --rate 4
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import re
import sys
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_serve_sim as sim  # noqa: E402
import vllm_bench as bench  # noqa: E402

QUEUE = "gen_ai.latency.time_in_queue"
PREFILL = "gen_ai.latency.time_in_model_prefill"
DECODE = "gen_ai.latency.time_in_model_decode"
TTFT = "gen_ai.latency.time_to_first_token"
E2E = "gen_ai.latency.e2e"
REQUEST_ID = "gen_ai.request.id"

ROW_FOR = {
    "queue": "row 3 / capacity: waited to be scheduled",
    "prefill": "row 6: slow prefill (chunk size, other prompts ahead)",
    "decode+preempted": "row 2: preempted (KV cache ran out) and recomputed",
    "decode": "row 3 / row 6: slow decode steps (batch size, prefill interleaved)",
}


# --- OTLP receiver -------------------------------------------------------------------------------


def span_to_dict(span) -> dict:
    """An OTLP protobuf Span -> {name, start_ns, end_ns, attributes}."""
    attrs = {}
    for kv in span.attributes:
        kind = kv.value.WhichOneof("value")
        attrs[kv.key] = getattr(kv.value, kind) if kind in ("string_value", "int_value", "double_value", "bool_value") else str(kv.value)
    return {"name": span.name, "start_ns": span.start_time_unix_nano, "end_ns": span.end_time_unix_nano, "attributes": attrs}


class Receiver:
    """Collects spans posted to http://127.0.0.1:<port>/v1/traces (OTLP/HTTP protobuf)."""

    def __init__(self, port: int, out_path: Path):
        from opentelemetry.proto.collector.trace.v1 import trace_service_pb2

        self.spans: list[dict] = []
        self.lock = threading.Lock()
        out = open(out_path, "w")
        receiver = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802 - http.server's naming
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                if self.headers.get("Content-Encoding") == "gzip":
                    body = gzip.decompress(body)
                req = trace_service_pb2.ExportTraceServiceRequest()
                req.ParseFromString(body)
                spans = [span_to_dict(s) for rs in req.resource_spans for ss in rs.scope_spans for s in ss.spans]
                with receiver.lock:
                    receiver.spans += spans
                    for s in spans:
                        out.write(json.dumps(s) + "\n")
                    out.flush()
                reply = trace_service_pb2.ExportTraceServiceResponse().SerializeToString()
                self.send_response(200)
                self.send_header("Content-Type", "application/x-protobuf")
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.url = f"http://127.0.0.1:{port}/v1/traces"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()


# --- analysis ------------------------------------------------------------------------------------


def request_id(span: dict) -> int | None:
    """The harness's request number from vLLM's id (e.g. 'cmpl-req-12-0' -> 12)."""
    m = re.search(r"req-(\d+)", str(span.get("attributes", {}).get(REQUEST_ID, "")))
    return int(m.group(1)) if m else None


def _float(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def read_requests(path: Path) -> list[dict]:
    rows = []
    with open(path) as f:
        for row in csv.DictReader(f):
            for key in ("t_arrive", "ttft_ms", "tpot_ms", "max_gap_ms", "e2e_s"):
                row[key] = _float(row[key])
            for key in ("id", "ctx", "cached", "out", "generated"):
                row[key] = int(row[key])
            rows.append(row)
    return rows


def read_series(path: Path) -> list[dict]:
    with open(path) as f:
        return [{k: _float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def preempted_during(series: list[dict], start: float, end: float) -> bool:
    """Did the server's preemption counter go up between start and end (replay seconds)?"""
    inside = [r["preemptions"] for r in series if r.get("preemptions") is not None and start - 1 <= r["t"] <= end + 1]
    return len(inside) >= 2 and inside[-1] > inside[0]


def explain(requests: list[dict], spans: list[dict], series: list[dict], fraction: float = 0.01, min_slow: int = 5) -> dict:
    by_id = {}
    for s in spans:
        rid = request_id(s)
        if rid is not None:
            by_id[rid] = s["attributes"]
    joined = []
    for r in requests:
        a = by_id.get(r["id"])
        if r["status"] != "ok" or a is None:
            continue
        joined.append({**r, "queue_s": _float(a.get(QUEUE)), "prefill_s": _float(a.get(PREFILL)),
                       "decode_s": _float(a.get(DECODE))})
    phases = ("queue_s", "prefill_s", "decode_s")
    medians = {p: float(np.median([j[p] for j in joined if j[p] is not None])) if joined else None for p in phases}

    def diagnose(j: dict) -> dict:
        excess = {p[:-2]: (j[p] or 0.0) - (medians[p] or 0.0) for p in phases}
        cause = max(excess, key=excess.get)
        end = j["t_arrive"] + (j["e2e_s"] or 0.0)
        if cause == "decode" and preempted_during(series, j["t_arrive"], end):
            cause = "decode+preempted"
        return {**j, "excess_s": excess, "cause": cause, "row": ROW_FOR[cause]}

    def slowest(key: str) -> list[dict]:
        ranked = sorted((j for j in joined if j.get(key) is not None), key=lambda j: -j[key])
        k = max(min_slow, math.ceil(fraction * len(joined)))
        return [diagnose(j) for j in ranked[:k]]

    out = {
        "spans": len(spans),
        "completed": sum(r["status"] == "ok" for r in requests),
        "joined": len(joined),
        "medians_s": medians,
        "p99_s": {p: sim._pct([j[p] for j in joined if j[p] is not None], 99) for p in phases},
        "slowest_by_ttft": slowest("ttft_ms"),
        "slowest_by_e2e": slowest("e2e_s"),
    }
    for key in ("slowest_by_ttft", "slowest_by_e2e"):
        counts: dict[str, int] = {}
        for d in out[key]:
            counts[d["cause"]] = counts.get(d["cause"], 0) + 1
        out[key.replace("slowest", "causes")] = counts
    return out


def render(result: dict, rate: float) -> str:
    f = bench._f
    m, p = result["medians_s"], result["p99_s"]
    lines = [
        "# Explaining the p99",
        "",
        f"Baseline at {rate:g} req/s with vLLM request tracing. {result['spans']} spans received; "
        f"{result['joined']} of {result['completed']} completed requests joined to their span.",
        "",
        "| phase | median (s) | p99 (s) |",
        "|---|---|---|",
        *(f"| {ph[:-2]} | {f(m[ph], '{:.2f}')} | {f(p[ph], '{:.2f}')} |" for ph in ("queue_s", "prefill_s", "decode_s")),
    ]
    for key, title in (("ttft", "TTFT"), ("e2e", "end-to-end time")):
        rows = result[f"slowest_by_{key}"]
        causes = ", ".join(f"{c}: {n}" for c, n in sorted(result[f"causes_by_{key}"].items(), key=lambda kv: -kv[1])) or "none"
        lines += [
            "",
            f"## Slowest {len(rows)} by {title}",
            "",
            f"Causes: {causes}. Each phase is compared with its median; the one that grew most is the cause.",
            "",
            "| id | class | prompt | cached | out | TTFT (ms) | e2e (s) | queue | prefill | decode | token gap (ms) | cause → where to look |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for d in rows:
            lines.append(
                f"| {d['id']} | {d['cls']} | {d['ctx']:,} | {d['cached']:,} | {d['out']} | {f(d['ttft_ms'])} | "
                f"{f(d['e2e_s'], '{:.1f}')} | {f(d['queue_s'], '{:.2f}')} | {f(d['prefill_s'], '{:.2f}')} | "
                f"{f(d['decode_s'], '{:.2f}')} | {f(d['max_gap_ms'])} | {d['cause']} → {d['row']} |"
            )
    return "\n".join(lines) + "\n"


# --- main ----------------------------------------------------------------------------------------


def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rate", type=float, required=True, help="Arrivals per second (the overloaded rate).")
    parser.add_argument("--window", type=float, default=180)
    parser.add_argument("--grace", type=float, default=120)
    parser.add_argument("--fraction", type=float, default=0.01, help="Share of requests counted as slowest.")
    parser.add_argument("--min-slow", type=int, default=5, help="Show at least this many slow requests.")
    parser.add_argument("--receiver-port", type=int, default=4318)
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--startup-timeout", type=float, default=900)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--vllm-bin")
    args = parser.parse_args()

    out_dir = (args.out or bench.REPO / "bench_results" / f"trace-{datetime.now():%Y%m%d-%H%M%S}").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    vllm_bin = sim.find_vllm(args.vllm_bin)
    bargs = bench.parse_args([
        "--group", "baseline", "--rate", str(args.rate), "--window", str(args.window), "--grace", str(args.grace),
        "--model", args.model, "--port", str(args.port), "--startup-timeout", str(args.startup_timeout),
        "--out", str(out_dir), "--no-capture",
    ])
    # The server inherits these: export over HTTP to the receiver, in small batches every 0.5 s,
    # so spans arrive while the run is going rather than all at shutdown.
    os.environ["OTEL_EXPORTER_OTLP_TRACES_PROTOCOL"] = "http/protobuf"
    os.environ["OTEL_BSP_SCHEDULE_DELAY"] = "500"
    os.environ["OTEL_BSP_MAX_QUEUE_SIZE"] = "65536"

    with Receiver(args.receiver_port, out_dir / "spans.jsonl") as receiver:
        desc, _ = bench.GROUPS["baseline"]["baseline"]
        run = {"name": "baseline", "config": "baseline", "description": f"{desc}, traced", "rate": args.rate,
               "repeat": 1, "flags": ["--otlp-traces-endpoint", receiver.url, "--collect-detailed-traces", "all"]}
        result = bench.run_config(run, bargs, out_dir, vllm_bin, None)
        spans = list(receiver.spans)
    if result.get("error"):
        print(f"Run error: {result['error']}")
    run_dir = out_dir / "baseline"
    if not (run_dir / "requests.csv").exists() or not (run_dir / "timeseries.csv").exists():
        sys.exit("The run produced no requests.csv / timeseries.csv; nothing to explain.")
    analysis = explain(read_requests(run_dir / "requests.csv"), spans, read_series(run_dir / "timeseries.csv"),
                       args.fraction, args.min_slow)
    (out_dir / "p99.json").write_text(json.dumps(analysis, indent=2, default=str))
    text = render(analysis, args.rate)
    (out_dir / "p99.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
