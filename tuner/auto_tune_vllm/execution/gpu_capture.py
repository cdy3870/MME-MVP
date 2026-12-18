"""GPU capture during each trial's benchmark (MME, MOD-136). Not in upstream; see UPSTREAM.md.

Runs ``migration-eval gpu capture`` (the MME CLI, ``AUTO_TUNE_MIGRATION_EVAL``) for the
benchmark's duration, then ``migration-eval gpu assess`` on what it wrote, and summarizes
both into trial metrics:

* ``gpu_util_mean``, ``gpu_memory_used_mib_max``, ``gpu_power_w_mean``, ``gpu_sm_clock_mhz_*``,
  ``gpu_throttle_fraction``, ... (flat numbers: objectives, constraints and reports can use
  them like any other metric);
* ``gpu_findings`` (what assess flagged) and ``machine_readings``: the readings of the
  tuning reference's rows 8, 10 and 12 (clocks and power, NUMA, MPS and MIG), which the
  spike records but does not change.

Enabled with ``metrics_scraping.gpu_capture.enabled``. Capture failing never fails a trial:
the summary then says why it is missing.
"""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from typing import Any, Optional

from .. import executables

logger = logging.getLogger(__name__)

CAPTURE_GRACE_SECONDS = 60  # how long to wait for capture to finish after the benchmark
ASSESS_TIMEOUT_SECONDS = 120


class GpuCapture:
    """One trial's capture: ``start()`` with the benchmark, ``stop()`` when it ends."""

    def __init__(self, profile_path: Path, duration_seconds: float, interval_seconds: float):
        self.profile_path = Path(profile_path)
        self.duration_seconds = max(10, int(duration_seconds))
        self.interval_seconds = interval_seconds
        self.process: Optional[subprocess.Popen] = None
        self.error: Optional[str] = None

    def command(self, command: str) -> list[str]:
        return [
            command, "gpu", "capture",
            "--duration", str(self.duration_seconds),
            "--interval", str(self.interval_seconds),
            "--no-input",
            "--out", str(self.profile_path),
        ]

    def start(self) -> bool:
        command = executables.migration_eval()
        if not executables.available(command):
            self.error = f"{command!r} not found (set AUTO_TUNE_MIGRATION_EVAL)"
            logger.warning("GPU capture skipped: %s", self.error)
            return False
        self.profile_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(self.profile_path.with_suffix(".log"), "w")
        self.process = subprocess.Popen(
            self.command(command), stdout=log, stderr=subprocess.STDOUT
        )
        logger.info("GPU capture started (%ss) -> %s", self.duration_seconds, self.profile_path)
        return True

    def stop(self) -> dict[str, Any]:
        """Wait for capture (briefly), assess it and return the summary metrics."""
        if self.process is not None:
            try:
                self.process.wait(timeout=self.duration_seconds + CAPTURE_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait(timeout=30)
                self.error = "capture did not finish in time"
            self.process = None
        if not self.profile_path.exists():
            return {"gpu_capture_error": self.error or "capture wrote no profile"}
        try:
            assess = subprocess.run(
                [executables.migration_eval(), "gpu", "assess", str(self.profile_path)],
                capture_output=True, text=True, timeout=ASSESS_TIMEOUT_SECONDS,
            )
            if assess.returncode != 0:
                return {"gpu_capture_error": f"assess failed: {assess.stderr.strip()[-300:]}",
                        "gpu_profile_file": str(self.profile_path)}
            profile = json.loads(self.profile_path.read_text())
            summary = summarize(profile, json.loads(assess.stdout))
        except (OSError, json.JSONDecodeError, subprocess.TimeoutExpired) as e:
            return {"gpu_capture_error": f"{type(e).__name__}: {e}",
                    "gpu_profile_file": str(self.profile_path)}
        summary["gpu_profile_file"] = str(self.profile_path)
        return summary

    def kill(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
        self.process = None


def summarize(profile: dict, assess: dict) -> dict[str, Any]:
    """Flat trial metrics from a capture profile and its assessment (first GPU)."""
    usage = assess["usage"][0] if assess.get("usage") else {}

    def stat(key: str, field: str = "mean"):
        s = usage.get(key)
        return s.get(field) if s else None

    throttling = [t.get("slowdown_fraction") for t in assess.get("throttling") or []]
    return {
        "gpu_samples": len(profile.get("samples") or []),
        "gpu_util_mean": stat("utilization_pct"),
        "gpu_util_p50": stat("utilization_pct", "p50"),
        "gpu_memory_used_mib_max": stat("memory_used_mib", "max"),
        "gpu_memory_headroom_pct": usage.get("memory_headroom_pct"),
        "gpu_power_w_mean": stat("power_draw_w"),
        "gpu_power_w_p95": stat("power_draw_w", "p95"),
        "gpu_power_headroom_pct": usage.get("power_headroom_pct"),
        "gpu_sm_clock_mhz_mean": stat("sm_clock_mhz"),
        "gpu_sm_clock_mhz_min": stat("sm_clock_mhz", "min"),
        "gpu_sm_clock_mhz_max": stat("sm_clock_mhz", "max"),
        "gpu_temperature_c_max": stat("temperature_c", "max"),
        "gpu_throttle_fraction": max((t for t in throttling if t is not None), default=None),
        "gpu_findings": [
            {"kind": f.get("kind"), "severity": f.get("severity"), "message": f.get("message")}
            for f in assess.get("findings") or []
        ],
        "gpu_missing": assess.get("missing") or [],
        "machine_readings": machine_readings(profile, assess),
    }


def machine_readings(profile: dict, assess: dict) -> dict[str, Any]:
    """Rows 8, 10 and 12 (clocks and power, NUMA, MPS and MIG); per GPU where per GPU."""
    gpus = (profile.get("snapshot") or {}).get("gpus") or []
    host = profile.get("host") or {}
    topology = assess.get("topology") or {}
    numa = host.get("numa")
    return {
        "max_sm_clock_mhz": [g.get("max_sm_clock_mhz") for g in gpus],
        "power_limit_w": [g.get("power_limit_w") for g in gpus],
        "max_power_limit_w": [g.get("max_power_limit_w") for g in gpus],
        "persistence_mode": [g.get("persistence_mode") for g in gpus],
        "numa_nodes": len(numa["nodes"]) if numa else None,
        "gpus_by_numa_node": topology.get("gpus_by_numa_node"),
        "serving_pids_outside_gpu_numa": topology.get("serving_cpus_outside_gpu_numa"),
        "compute_mode": [g.get("compute_mode") for g in gpus],
        "mps_processes": host.get("mps_processes"),
        "mig_mode": [g.get("mig_mode") for g in gpus],
        "mig_mode_pending": [g.get("mig_mode_pending") for g in gpus],
        "mig_devices": [g.get("mig_devices") for g in gpus],
    }
