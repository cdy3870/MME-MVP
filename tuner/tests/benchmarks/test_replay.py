"""MME (MOD-137): the replay benchmark against a fake streaming vLLM."""

from __future__ import annotations

import json
import socketserver
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from auto_tune_vllm.benchmarks import _replay_runner as runner
from auto_tune_vllm.benchmarks.config import BenchmarkConfig
from auto_tune_vllm.benchmarks.replay import ReplayBenchmark
from auto_tune_vllm.core.quality import load_answers


class FakeVllm(BaseHTTPRequestHandler):
    """Streams 'tok0 tok1 ...' (n = max_tokens or 5), 20 ms apart, chunked like vLLM; 400 for
    an empty prompt."""

    protocol_version = "HTTP/1.1"
    received: list = []

    def _chunk(self, data: bytes) -> None:
        self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
        self.wfile.flush()

    def log_message(self, *args):  # quiet
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeVllm.received.append((time.monotonic(), body))
        if not body["messages"][0]["content"]:
            payload = b'{"error": "empty prompt"}'
            self.send_response(400)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        n = body.get("max_tokens") or 5
        try:
            for i in range(n):
                time.sleep(0.02)
                chunk = {"choices": [{"delta": {"content": f"tok{i} "}}]}
                self._chunk(f"data: {json.dumps(chunk)}\n\n".encode())
            self._chunk(f"data: {json.dumps({'choices': [], 'usage': {'completion_tokens': n}})}\n\n".encode())
            self._chunk(b"data: [DONE]\n\n")
            self._chunk(b"")
        except (BrokenPipeError, ConnectionResetError):
            pass  # the client cut the request off


class _Server(ThreadingHTTPServer):
    def server_bind(self):
        # HTTPServer looks up its own name (getfqdn), which can stall ~30 s on macOS.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = "127.0.0.1", self.server_address[1]


@pytest.fixture
def server():
    FakeVllm.received = []
    httpd = _Server(("127.0.0.1", 0), FakeVllm)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    httpd.shutdown()


def _workload(n=4, gap=0.4):
    return [{"offset_s": i * gap, "body": {"model": "gpt-4o", "messages": [{"role": "user", "content": f"q{i}"}], "max_tokens": 8}}
            for i in range(n)]  # fmt: skip


def test_open_loop_pacing_metrics_and_answers(server, tmp_path):
    results = runner.replay(_workload(), server, "Qwen/Qwen3-8B", speed=2.0, max_seconds=60, grace_seconds=5,
                            temperature_zero=True, max_tokens=4)  # fmt: skip
    sent = FakeVllm.received
    assert len(sent) == 4
    # Sent at 0, 0.2, 0.4, 0.6 s (logged gaps of 0.4 s at speed 2), not one after another.
    gaps = [b[0] - a[0] for a, b in zip(sent, sent[1:])]
    assert all(0.15 < g < 0.3 for g in gaps), gaps
    body = sent[0][1]
    assert body["model"] == "Qwen/Qwen3-8B" and body["stream"] and body["temperature"] == 0
    assert body["max_tokens"] == 4  # the quality cap beats the logged 8
    m = results["metrics"]
    assert m["requests_successful"] == 4 and m["requests_errored"] == 0
    for name in ("output_tokens_per_second_mean", "time_to_first_token_ms_p95", "inter_token_latency_ms_p99",
                 "inter_token_latency_ms_median", "request_latency_p95", "max_token_gap_ms_p95"):
        assert m[name] > 0, name
    assert 15 < m["inter_token_latency_ms_median"] < 60
    # The answers are where the quality check looks for them.
    path = tmp_path / "r.json"
    path.write_text(json.dumps(results))
    answers = load_answers(str(path))
    assert len(answers) == 4 and all(a.startswith("tok0 tok1") for a in answers.values())


def test_errors_and_the_window(server):
    work = _workload(n=3)
    work[1]["body"]["messages"][0]["content"] = ""
    results = runner.replay(work, server, "m", speed=1.0, max_seconds=0.5, grace_seconds=5,
                            temperature_zero=False, max_tokens=None)  # fmt: skip
    m = results["metrics"]
    assert m["requests_total"] == 2  # the third is due at 0.8 s, after the 0.5 s window
    assert m["requests_errored"] == 1 and "HTTP 400" in results["errors"][0]


def test_requests_past_the_grace_period_are_incomplete(server):
    work = [{"offset_s": 0, "body": {"messages": [{"role": "user", "content": "long"}], "max_tokens": 200}}]
    results = runner.replay(work, server, "m", 1.0, 10, grace_seconds=0.2, temperature_zero=False, max_tokens=None)
    assert results["metrics"]["requests_incomplete"] == 1
    assert results["metrics"]["output_tokens_per_second_mean"] > 0  # cut-off tokens still count


def test_provider_command_and_results(tmp_path):
    workload = tmp_path / "w.jsonl"
    workload.write_text("")
    config = BenchmarkConfig(benchmark_type="replay", model="Qwen/Qwen3-8B", replay_workload=str(workload),
                             replay_speed=4.0, max_seconds=120, quality_check=True, max_tokens=256)  # fmt: skip
    assert not config.use_synthetic_data
    cmd = ReplayBenchmark().build_command("http://h:8000/v1/", config, "out.json")
    joined = " ".join(cmd)
    assert "--speed 4.0" in joined and "--temperature-zero" in joined and "--max-tokens 256" in joined
    assert "--url http://h:8000/v1 " in joined
    provider = ReplayBenchmark()
    provider._results_file = str(tmp_path / "out.json")
    (tmp_path / "out.json").write_text(json.dumps({"metrics": {"requests_successful": 3, "request_latency_p95": 1.2}}))
    assert provider.parse_results()["request_latency_p95"] == 1.2
    (tmp_path / "out.json").write_text(json.dumps({"metrics": {"requests_successful": 0}, "errors": ["HTTP 400: x"]}))
    with pytest.raises(RuntimeError, match="HTTP 400"):
        provider.parse_results()
    with pytest.raises(ValueError, match="replay_workload"):
        BenchmarkConfig(benchmark_type="replay", model="m")
