"""MOD-139: self-hosting plans through the server: make one from an upload (and a run and a GPU
report), read it, list and delete it."""

from __future__ import annotations

import json
import stat
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from migration_eval.models import CallRecord
from migration_eval.models.report import Report
from migration_eval.server.app import create_app
from migration_eval.server.models import RunStatus
from migration_eval.server.store import Store

# tests/ has no __init__.py files, so pytest puts this directory on sys.path (prepend mode).
from test_gpu_assessment import profile, sample

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "catalog" / "catalog.yaml"
EXAMPLE_REPORT = ROOT / "schema" / "examples" / "report" / "valid" / "support_bot_all_verdicts.json"
T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)


def _record(i: int, component: str = "support-bot") -> CallRecord:
    return CallRecord.model_validate({
        "schema_version": "v0", "id": f"r{i}", "component": component, "provider": "openai", "model": "gpt-4o",
        "started_at": (T0 + timedelta(seconds=30 * i)).isoformat(),
        "completed_at": (T0 + timedelta(seconds=30 * i + 3)).isoformat(),
        "usage": {"input_tokens": 900, "output_tokens": 200},
        "request": {"messages": [{"role": "user", "content": f"question {i}"}], "parameters": {"max_output_tokens": 400}},
        "response": {"status": "success", "text": "an answer"},
    })  # fmt: skip


L40_PRICE = """prices:
  - gpu: L40 48GB
    match: ["L40"]
    hourly_usd_low: 0.8
    hourly_usd_high: 1.2
    memory_gib: 48
    as_of: "2026-12-01"
    source_url: https://example.com/test-only
"""


def _catalog(tmp_path: Path, prices: str = L40_PRICE) -> Path:
    """The repo's catalogs with a test price list (the repo's is empty until real prices are checked)."""
    folder = tmp_path / "catalog"
    folder.mkdir()
    for name in ("catalog.yaml", "self_hosted_models.yaml"):
        (folder / name).write_text((ROOT / "catalog" / name).read_text())
    (folder / "gpu_prices.yaml").write_text(prices)
    return folder / "catalog.yaml"


@pytest.fixture
def setup(tmp_path: Path):
    """A server, and through the same data directory: an upload, a finished run and its report."""
    client = TestClient(create_app(tmp_path / "data", _catalog(tmp_path)))
    store = Store(tmp_path / "data")
    upload = store.save_upload("export.tar.gz", 1, [_record(i) for i in range(60)])
    data = json.loads(EXAMPLE_REPORT.read_text())  # incumbent openai/gpt-4o, p95 2.1 s, $0.0075/request
    data["component"] = "support-bot"
    data["candidates"][0].update({"provider": "together", "model": "Qwen/Qwen3-8B", "verdict": "safe_to_swap"})
    run = RunStatus(id="a" * 32, upload_id=upload.id, component="support-bot", state="done", started_at=T0, has_report=True)
    store.save_run(run)
    store.save_report(run.id, Report.model_validate(data))
    return client, store, upload.id, run.id


def test_models_list_carries_the_runs_verdict(setup):
    client, _, _, run_id = setup
    models = {m["model"]: m for m in client.get("/api/self-hosted-models", params={"run_id": run_id}).json()}
    assert models["Qwen/Qwen3-8B"]["run_verdict"] == "safe_to_swap"
    assert models["Qwen/Qwen3-8B"]["run_candidate"] == "together/Qwen/Qwen3-8B"
    assert models["Qwen/Qwen3-32B"]["run_verdict"] is None
    assert client.get("/api/self-hosted-models").json()[0]["run_verdict"] is None


def test_plan_from_an_upload_and_a_run(setup, tmp_path):
    client, _, upload_id, run_id = setup
    r = client.post("/api/serving-plans", json={
        "upload_id": upload_id, "component": "support-bot", "model": "Qwen/Qwen3-8B", "run_id": run_id,
        "replay_sample": 20,
    })  # fmt: skip
    assert r.status_code == 201, r.text
    info = r.json()
    assert info["incumbent"] == "openai/gpt-4o" and info["gpu"] and info["gpu_count"] >= 1
    assert info["replay_requests"] == 20

    full = client.get(f"/api/serving-plans/{info['id']}").json()
    plan = full["plan"]
    assert plan["incumbent"]["latency_p95_s"] == 2.1
    assert plan["study_inputs"]["optimization"]["result_constraints"][0]["max"] == 2.1
    assert plan["study_inputs"]["benchmark"]["replay_workload"] == "workload.jsonl"
    assert plan["traffic"]["length_sources"] == {"usage (unscaled)": 60}
    assert "workload" not in plan

    # The replay workload is recorded prompts: owner-only, kept with the plan, gone with it.
    workload = tmp_path / "data" / "plans" / info["id"] / "workload.jsonl"
    assert len(workload.read_text().splitlines()) == 20
    assert stat.S_IMODE(workload.stat().st_mode) & 0o077 == 0
    assert [p["id"] for p in client.get("/api/serving-plans").json()] == [info["id"]]
    assert client.delete(f"/api/serving-plans/{info['id']}").status_code == 204
    assert client.get(f"/api/serving-plans/{info['id']}").status_code == 404
    assert not workload.exists()


def test_plan_on_the_partners_own_gpus(setup):
    client, _, upload_id, _ = setup
    gpu = client.post(
        "/api/gpu/reports",
        files={"file": ("gpu_profile.json", profile([sample(0, i, 50) for i in range(10)]).model_dump_json().encode(), "application/json")},
    ).json()
    r = client.post("/api/serving-plans", json={
        "upload_id": upload_id, "component": "support-bot", "model": "Qwen/Qwen3-8B", "gpu_report_id": gpu["id"],
    })  # fmt: skip
    assert r.status_code == 201, r.text
    plan = client.get(f"/api/serving-plans/{r.json()['id']}").json()["plan"]
    assert plan["sizing"]["gpu"]["gpu"]  # sized on that GPU type only


def test_deleting_the_upload_deletes_its_plans(setup):
    client, store, upload_id, _ = setup
    plan = client.post("/api/serving-plans", json={"upload_id": upload_id, "component": "support-bot", "model": "Qwen/Qwen3-8B"}).json()
    store.delete_upload(upload_id)
    assert client.get(f"/api/serving-plans/{plan['id']}").status_code == 404


@pytest.mark.parametrize(
    "change, status, message",
    [
        ({"model": "gpt-4o"}, 400, "not one of the self-hosted models"),
        ({"component": "nope"}, 400, "no calls for nope"),
        ({"run_id": "b" * 32}, 404, None),
        ({"upload_id": "c" * 32}, 404, None),
        ({"latency_slack": 0.1}, 422, None),
    ],
)
def test_bad_requests(setup, change, status, message):
    client, _, upload_id, _ = setup
    body = {"upload_id": upload_id, "component": "support-bot", "model": "Qwen/Qwen3-8B", **change}
    r = client.post("/api/serving-plans", json=body)
    assert r.status_code == status, r.text
    if message:
        assert message in r.json()["detail"]


def test_an_empty_price_list_is_said_plainly(tmp_path):
    client = TestClient(create_app(tmp_path / "data", _catalog(tmp_path, prices="prices: []\n")))
    upload = Store(tmp_path / "data").save_upload("e.tar.gz", 1, [_record(i) for i in range(10)])
    info = client.post("/api/serving-plans", json={"upload_id": upload.id, "component": "support-bot", "model": "Qwen/Qwen3-8B"}).json()
    assert info["gpu"] is None
    missing = client.get(f"/api/serving-plans/{info['id']}").json()["plan"]["sizing"]["missing"]
    assert any("price list is empty" in m for m in missing)
