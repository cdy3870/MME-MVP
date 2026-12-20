"""MOD-139: tuning studies through the server: start one from a plan, follow its progress, read
the report, cancel, delete; with the demo executor and with a stand-in for the real tuner."""

from __future__ import annotations

import json
import stat
import sys
import time
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from migration_eval.server.app import create_app
from migration_eval.server.store import Store
from migration_eval.server.tuning import DemoTuner, LocalTuner

# tests/ has no __init__.py files, so pytest puts this directory on sys.path (prepend mode).
from test_gpu_plans_server import _catalog, _record

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "schema" / "examples" / "tuning" / "simulated_rule_phase.json"

# Stands in for `auto-tune-vllm`: checks it was started like the real one, writes progress, then
# the example report (exit 0), or fails (exit 3) when FAKE_TUNER_FAIL is set.
FAKE_TUNER = f'''
import json, os, sys, time, pathlib, shutil, yaml
args = sys.argv[1:]
assert args[:3] == ["optimize", "--config", "study.yaml"] and "--progress-file" in args, args
config = yaml.safe_load(pathlib.Path("study.yaml").read_text())
assert pathlib.Path(config["benchmark"]["replay_workload"]).exists()
assert pathlib.Path(config["diagnosis"]["context"]).exists()
for phase in ("baselines", "starting points", "rules"):
    pathlib.Path("progress.json").write_text(json.dumps({{"phase": phase, "trials_done": 1, "trials_total": 8,
        "current": [{{"trial": 1, "kind": "rule", "label": "raise max_num_seqs", "params": {{}}}}], "trail": []}}))
    time.sleep(0.05)
if os.environ.get("FAKE_TUNER_FAIL"):
    print("vLLM failed to start"); sys.exit(3)
shutil.copyfile({str(EXAMPLE)!r}, "tuning_report.json")
'''


def _wait(client, tuning_id, until=("done", "failed", "cancelled"), timeout=20):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = client.get(f"/api/tuning/{tuning_id}").json()
        if status["state"] in until:
            return status
        time.sleep(0.05)
    raise AssertionError(f"still {status['state']}")


def _setup(tmp_path, tuner):
    catalog = _catalog(tmp_path)
    client = TestClient(create_app(tmp_path / "data", catalog, tuner=tuner))
    upload = Store(tmp_path / "data").save_upload("e.tar.gz", 1, [_record(i) for i in range(40)])
    plan = client.post("/api/serving-plans", json={
        "upload_id": upload.id, "component": "support-bot", "model": "Qwen/Qwen3-8B", "replay_sample": 20,
    }).json()  # fmt: skip
    return client, plan


def test_without_an_executor_studies_are_refused(tmp_path):
    client, plan = _setup(tmp_path, None)
    assert client.get("/api/tuning/executor").json()["available"] is False
    r = client.post("/api/tuning", json={"plan_id": plan["id"], "confirmed": True})
    assert r.status_code == 503 and "--tuner" in r.json()["detail"]


def test_demo_study_end_to_end(tmp_path):
    client, plan = _setup(tmp_path, DemoTuner(EXAMPLE, step_seconds=0.01))
    assert client.get("/api/tuning/executor").json()["kind"] == "demo"
    assert client.post("/api/tuning", json={"plan_id": plan["id"], "confirmed": False}).status_code == 400

    started = client.post("/api/tuning", json={"plan_id": plan["id"], "confirmed": True, "n_trials": 8})
    assert started.status_code == 201, started.text
    status = started.json()
    assert status["state"] == "running" and status["est_minutes"] > 0
    # One study at a time: the GPU is busy.
    assert client.post("/api/tuning", json={"plan_id": plan["id"], "confirmed": True}).status_code == 409

    done = _wait(client, status["id"])
    assert done["state"] == "done" and done["has_report"] and done["phase"] == "done"
    assert len(done["trail"]) == 2
    assert len(done["trials"]) == len(json.loads(EXAMPLE.read_text())["points"])  # every trial, reruns included
    assert {"num", "kind", "output_tok_per_s", "latency_p95_s"} <= set(done["trials"][0])
    report = client.get(f"/api/tuning/{status['id']}/report").json()
    assert report["schema_version"] == "tuning-v0" and "Demo" in report["notes"][0]
    assert [s["id"] for s in client.get("/api/tuning").json()] == [status["id"]]


def test_the_study_folder_has_the_plan_as_tuner_inputs(tmp_path):
    client, plan = _setup(tmp_path, DemoTuner(EXAMPLE, step_seconds=0.01))
    status = client.post("/api/tuning", json={"plan_id": plan["id"], "confirmed": True, "n_trials": 12, "max_rule_trials": 4}).json()
    study = tmp_path / "data" / "tuning" / status["id"] / "study"
    config = yaml.safe_load((study / "study.yaml").read_text())
    assert config["benchmark"]["benchmark_type"] == "replay" and config["benchmark"]["replay_workload"] == "workload.jsonl"
    assert config["optimization"]["n_trials"] == 12 and config["diagnosis"]["max_rule_trials"] == 4
    assert config["starting_points"][0]["name"] == "sized"
    assert config["quality"]["compare_tokens"] == 64 and config["confirmation"]["enabled"]
    assert config["parameters"]["max_model_len"]["options"][-1] == 40960  # up to the model's maximum
    assert stat.S_IMODE((study / "workload.jsonl").stat().st_mode) & 0o077 == 0
    assert len((study / "workload.jsonl").read_text().splitlines()) == 20
    _wait(client, status["id"])


def test_cancel_and_delete(tmp_path):
    client, plan = _setup(tmp_path, DemoTuner(EXAMPLE, step_seconds=1.0))
    status = client.post("/api/tuning", json={"plan_id": plan["id"], "confirmed": True}).json()
    assert client.delete(f"/api/tuning/{status['id']}").status_code == 409  # running
    assert client.post(f"/api/tuning/{status['id']}/cancel").json()["state"] == "cancelling"
    assert _wait(client, status["id"])["state"] == "cancelled"
    assert client.get(f"/api/tuning/{status['id']}/report").status_code == 404
    assert client.delete(f"/api/tuning/{status['id']}").status_code == 204
    assert client.get(f"/api/tuning/{status['id']}").status_code == 404


def test_deleting_the_plan_deletes_its_studies(tmp_path):
    client, plan = _setup(tmp_path, DemoTuner(EXAMPLE, step_seconds=0.01))
    status = client.post("/api/tuning", json={"plan_id": plan["id"], "confirmed": True}).json()
    _wait(client, status["id"])
    assert client.delete(f"/api/serving-plans/{plan['id']}").status_code == 204
    assert client.get(f"/api/tuning/{status['id']}").status_code == 404


def test_local_tuner_runs_the_tuner_in_the_study_folder(tmp_path):
    script = tmp_path / "fake_tuner.py"
    script.write_text(FAKE_TUNER)
    client, plan = _setup(tmp_path, LocalTuner([sys.executable, str(script)]))
    status = client.post("/api/tuning", json={"plan_id": plan["id"], "confirmed": True}).json()
    done = _wait(client, status["id"])
    assert done["state"] == "done", done
    assert client.get(f"/api/tuning/{status['id']}/report").json()["schema_version"] == "tuning-v0"


def test_local_tuner_failure_says_why(tmp_path, monkeypatch):
    script = tmp_path / "fake_tuner.py"
    script.write_text(FAKE_TUNER)
    monkeypatch.setenv("FAKE_TUNER_FAIL", "1")
    client, plan = _setup(tmp_path, LocalTuner([sys.executable, str(script)]))
    status = client.post("/api/tuning", json={"plan_id": plan["id"], "confirmed": True}).json()
    failed = _wait(client, status["id"])
    assert failed["state"] == "failed" and not failed["has_report"]
    assert "exit code 3" in failed["error"] and "vLLM failed to start" in failed["error"]


def test_a_restart_marks_running_studies_failed(tmp_path):
    client, plan = _setup(tmp_path, DemoTuner(EXAMPLE, step_seconds=1.0))
    status = client.post("/api/tuning", json={"plan_id": plan["id"], "confirmed": True}).json()
    restarted = TestClient(create_app(tmp_path / "data", tmp_path / "catalog" / "catalog.yaml", tuner=None))
    after = restarted.get(f"/api/tuning/{status['id']}").json()
    assert after["state"] == "failed" and "restarted" in after["error"]
