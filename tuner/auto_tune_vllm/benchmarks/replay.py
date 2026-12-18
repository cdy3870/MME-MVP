"""Replay benchmark: the partner's recorded traffic against the trial's vLLM (MME, MOD-137).
Not in upstream; see UPSTREAM.md.

    benchmark:
      benchmark_type: replay
      model: Qwen/Qwen3-8B
      replay_workload: serving_plan/workload.jsonl   # partner data: never commit
      replay_speed: 4.0          # logged gaps divided by this (ticket decision 2)
      max_seconds: 300           # requests due later aren't sent
      replay_grace_seconds: 30   # then in-flight requests are cut off (incomplete)

``migration-eval gpu size --replay-sample N`` writes the workload: a sample of the
component's recorded requests, chosen once, as exact OpenAI chat bodies with their logged
arrival offsets. Every trial replays the same requests at the same times, open loop (see
``_replay_runner.py``), and reports GuideLLM-named metrics, so objectives, result
constraints and diagnosis symptoms work as with GuideLLM. With the quality check on,
requests go out greedy and capped at ``max_tokens``, and the answers are kept for it.

Recorded prompts are partner data (ticket decision 3): replays run on our GPU machines only,
and the workload and results are kept only as long as the study needs them.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any, Dict

from .config import BenchmarkConfig
from .providers import BenchmarkProvider, GuideLLMBenchmark


class ReplayBenchmark(BenchmarkProvider):
    """Replays recorded requests at their logged pace, sped up."""

    def build_command(self, model_url: str, config: BenchmarkConfig, results_file: str) -> list[str]:
        if not config.replay_workload:
            raise RuntimeError("benchmark_type replay needs benchmark.replay_workload")
        cmd = [
            sys.executable, "-m", "auto_tune_vllm.benchmarks._replay_runner",
            "--workload", config.replay_workload,
            "--url", model_url.rstrip("/"),
            "--model", config.model,
            "--speed", str(config.replay_speed),
            "--max-seconds", str(config.max_seconds),
            "--grace-seconds", str(config.replay_grace_seconds),
            "--out", results_file,
        ]  # fmt: skip
        if config.quality_check:
            cmd.append("--temperature-zero")
        if config.max_tokens is not None:
            cmd += ["--max-tokens", str(config.max_tokens)]
        return cmd

    def start_benchmark(self, model_url: str, config: BenchmarkConfig) -> subprocess.Popen:
        if not os.path.exists(config.replay_workload or ""):
            raise RuntimeError(f"Replay workload not found: {config.replay_workload}")
        self._results_file = self._get_results_file_path()
        cmd = self.build_command(model_url, config, self._results_file)
        self._logger.info("Replay: %s", " ".join(cmd))
        return self._launch_subprocess(cmd, config)

    def parse_results(self) -> Dict[str, Any]:
        with open(self._results_file) as f:
            data = json.load(f)
        result = dict(data["metrics"])
        if not result.get("requests_successful"):
            errors = "; ".join(data.get("errors") or []) or "no request succeeded"
            raise RuntimeError(f"Replay: no successful request ({errors})")
        result["benchmark_results_file"] = str(self._results_file)
        return result

    # GuideLLM's helpers for the results path and the logged subprocess.
    _get_results_file_path = GuideLLMBenchmark._get_results_file_path
    _launch_subprocess = GuideLLMBenchmark._launch_subprocess
