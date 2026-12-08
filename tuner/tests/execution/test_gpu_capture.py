"""MME (MOD-136): GPU capture during each trial's benchmark."""

from __future__ import annotations

import json
import stat
import sys
from types import SimpleNamespace

import pytest

from auto_tune_vllm.core.config import GpuCaptureConfig, MetricsScrapingConfig
from auto_tune_vllm.core.outcomes import ResultConstraint, metric_names
from auto_tune_vllm.execution.gpu_capture import GpuCapture, machine_readings, summarize
from auto_tune_vllm.execution.trial_controller import LocalTrialController

PROFILE = {
    "samples": [{}, {}, {}],
    "snapshot": {
        "gpus": [
            {
                "max_sm_clock_mhz": 2490,
                "power_limit_w": 300.0,
                "max_power_limit_w": 300.0,
                "persistence_mode": True,
                "compute_mode": "Default",
                "mig_mode": None,
                "mig_mode_pending": None,
                "mig_devices": None,
            }
        ]
    },
    "host": {"numa": {"nodes": [{"id": 0, "cpus": [0, 1]}]}, "mps_processes": []},
}
ASSESS = {
    "usage": [
        {
            "utilization_pct": {"mean": 87.5, "p50": 90.0},
            "memory_used_mib": {"max": 41000.0},
            "memory_headroom_pct": 8.2,
            "power_draw_w": {"mean": 250.0, "p95": 290.0},
            "power_headroom_pct": 3.0,
            "sm_clock_mhz": {"mean": 2400.0, "min": 2200.0, "max": 2490.0},
            "temperature_c": {"max": 71.0},
        }
    ],
    "throttling": [{"slowdown_fraction": 0.02}],
    "topology": {"gpus_by_numa_node": {"0": [0]}, "serving_cpus_outside_gpu_numa": []},
    "findings": [{"kind": "memory_headroom", "severity": "warning", "message": "tight", "x": 1}],
    "missing": [],
}


def test_summarize_flattens_capture_and_assessment():
    summary = summarize(PROFILE, ASSESS)
    assert summary["gpu_samples"] == 3
    assert summary["gpu_util_mean"] == 87.5 and summary["gpu_util_p50"] == 90.0
    assert summary["gpu_memory_used_mib_max"] == 41000.0
    assert summary["gpu_sm_clock_mhz_min"] == 2200.0
    assert summary["gpu_throttle_fraction"] == 0.02
    assert summary["gpu_findings"] == [
        {"kind": "memory_headroom", "severity": "warning", "message": "tight"}
    ]
    readings = summary["machine_readings"]
    assert readings["numa_nodes"] == 1 and readings["mps_processes"] == []
    assert readings["compute_mode"] == ["Default"] and readings["mig_mode"] == [None]


def test_summarize_tolerates_missing_parts():
    summary = summarize({}, {"usage": []})
    assert summary["gpu_util_mean"] is None and summary["gpu_throttle_fraction"] is None
    assert machine_readings({}, {})["numa_nodes"] is None


def _fake_migration_eval(tmp_path, assess_ok=True):
    """A stand-in `migration-eval`: `gpu capture ... --out P` writes P; `gpu assess P` prints."""
    script = tmp_path / "migration-eval"
    script.write_text(
        f"""#!{sys.executable}
import json, sys
args = sys.argv[1:]
if args[:2] == ["gpu", "capture"]:
    open(args[args.index("--out") + 1], "w").write({json.dumps(json.dumps(PROFILE))})
elif args[:2] == ["gpu", "assess"]:
    if not {assess_ok}:
        sys.stderr.write("assess broke")
        sys.exit(2)
    print({json.dumps(json.dumps(ASSESS))})
"""
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return str(script)


def test_capture_runs_and_summarizes(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTO_TUNE_MIGRATION_EVAL", _fake_migration_eval(tmp_path))
    capture = GpuCapture(tmp_path / "out" / "trial_1.json", duration_seconds=5, interval_seconds=1)
    assert capture.command("me")[:3] == ["me", "gpu", "capture"]
    assert "--duration" in capture.command("me") and capture.duration_seconds == 10  # minimum
    assert capture.start()
    summary = capture.stop()
    assert summary["gpu_util_mean"] == 87.5
    assert summary["gpu_profile_file"].endswith("trial_1.json")


def test_capture_skipped_without_the_command(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTO_TUNE_MIGRATION_EVAL", str(tmp_path / "nope"))
    capture = GpuCapture(tmp_path / "p.json", 30, 1)
    assert not capture.start()
    assert "not found" in capture.stop()["gpu_capture_error"]


def test_assess_failure_is_reported_not_raised(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTO_TUNE_MIGRATION_EVAL", _fake_migration_eval(tmp_path, assess_ok=False))
    capture = GpuCapture(tmp_path / "p.json", 30, 1)
    capture.start()
    result = capture.stop()
    assert "assess failed: assess broke" in result["gpu_capture_error"]


def test_trial_controller_hooks(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTO_TUNE_MIGRATION_EVAL", _fake_migration_eval(tmp_path))
    import auto_tune_vllm.execution.trial_controller as tc

    monkeypatch.setattr(tc, "Path", lambda *_: tmp_path)  # keep files out of /tmp
    controller = LocalTrialController()
    trial_config = SimpleNamespace(
        study_name="s",
        trial_id="trial_3",
        benchmark_config=SimpleNamespace(max_seconds=30),
        metrics_scraping_config=MetricsScrapingConfig(gpu_capture=GpuCaptureConfig(enabled=True)),
    )
    controller._start_gpu_capture(trial_config)
    assert controller._stop_gpu_capture()["gpu_util_mean"] == 87.5

    off = SimpleNamespace(**{**vars(trial_config), "metrics_scraping_config": MetricsScrapingConfig()})
    controller._start_gpu_capture(off)
    assert controller._stop_gpu_capture() == {}


def test_gpu_metrics_can_be_used_in_goals_and_constraints():
    assert metric_names("output_tokens_per_second_mean / gpu_power_w_mean") == [
        "output_tokens_per_second_mean",
        "gpu_power_w_mean",
    ]
    c = ResultConstraint(metric="gpu_memory_headroom_pct", min=5.0)
    assert c.violation({"gpu_memory_headroom_pct": 8.2}) < 0
    with pytest.raises(ValueError, match="Unknown metric"):
        metric_names("gpu_made_up")
