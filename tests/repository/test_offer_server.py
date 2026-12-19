"""MR-8: the server offers the model repository's variants for self-hosting plans."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from migration_eval.models import CallRecord
from migration_eval.models.report import Report
from migration_eval.repository.extract import extract_all
from migration_eval.server.app import create_app
from migration_eval.server.models import RunStatus
from migration_eval.server.store import Store

# tests/ has no __init__.py files, so pytest puts this directory on sys.path (prepend mode).
from test_facts_and_variants import repo_dir  # noqa: F401 - MR-1 sync + MR-2 extract on recordings

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_REPORT = ROOT / "schema" / "examples" / "report" / "valid" / "support_bot_all_verdicts.json"
T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)
L40 = """prices:
  - {gpu: L40 48GB, match: [L40], hourly_usd_low: 0.8, hourly_usd_high: 1.2, memory_gib: 48, as_of: "2026-12-01", source_url: https://example.com/test-only}
"""


def _record(i: int) -> CallRecord:
    return CallRecord.model_validate({
        "schema_version": "v0", "id": f"r{i}", "component": "support-bot", "provider": "openai", "model": "gpt-4o",
        "started_at": (T0 + timedelta(seconds=30 * i)).isoformat(), "completed_at": (T0 + timedelta(seconds=30 * i + 3)).isoformat(),
        "usage": {"input_tokens": 900, "output_tokens": 200},
        "request": {"messages": [{"role": "user", "content": f"q{i}"}], "parameters": {"max_output_tokens": 400}},
    })  # fmt: skip


@pytest.fixture
def server(tmp_path, repo_dir):  # noqa: F811
    extract_all(repo_dir)
    catalog = tmp_path / "catalog"
    catalog.mkdir()
    for name in ("catalog.yaml", "self_hosted_models.yaml", "repository_rules.yaml", "vllm_architectures.yaml"):
        shutil.copy(ROOT / "catalog" / name, catalog / name)
    (catalog / "gpu_prices.yaml").write_text(L40)
    data = tmp_path / "data"
    client = TestClient(create_app(data, catalog / "catalog.yaml", model_repository=repo_dir))
    store = Store(data)
    upload = store.save_upload("e.tar.gz", 1, [_record(i) for i in range(30)])
    report = json.loads(EXAMPLE_REPORT.read_text())
    report["component"] = "support-bot"
    report["candidates"][0].update({"provider": "together", "model": "Qwen/Qwen3-8B", "verdict": "safe_to_swap"})
    run = RunStatus(id="a" * 32, upload_id=upload.id, component="support-bot", state="done", started_at=T0, has_report=True)
    store.save_run(run)
    store.save_report(run.id, Report.model_validate(report))
    return client, catalog, upload.id, run.id


def test_the_repositorys_variants_are_listed_with_their_details(server):
    client, _, _, run_id = server
    models = {m["model"]: m for m in client.get("/api/self-hosted-models", params={"run_id": run_id}).json()}
    fp8 = models["Qwen/Qwen3-8B-FP8"]
    assert (fp8["family"], fp8["name"], fp8["role"], fp8["precision"], fp8["license"]) == ("Qwen/Qwen3-8B-Base", "Qwen3-8B", "quantized", "fp8", "apache-2.0")
    assert fp8["max_context"] == 40960 and fp8["parameters_b"] == 8.19
    # The run tried Qwen3-8B: its verdict shows on the model and on its quantized copies.
    assert models["Qwen/Qwen3-8B"]["run_verdict"] == "safe_to_swap"
    assert models["Qwen/Qwen3-8B-AWQ"]["run_verdict"] == "safe_to_swap"
    assert models["Qwen/Qwen3-8B-Base"]["run_verdict"] is None  # a different model (the base)
    assert "meta-llama/Llama-3.1-8B" not in models  # withheld: config.json gated


def test_withheld_variants_say_why(server):
    client = server[0]
    withheld = {w["model"]: w["reasons"] for w in client.get("/api/self-hosted-models/withheld").json()}
    assert any("gated" in r for r in withheld["meta-llama/Llama-3.1-8B"])


def test_a_plan_for_a_quantized_variant_uses_its_precision(server):
    client, _, upload_id, run_id = server
    plans = {}
    for model in ("Qwen/Qwen3-8B", "Qwen/Qwen3-8B-FP8"):
        r = client.post("/api/serving-plans", json={"upload_id": upload_id, "component": "support-bot", "model": model, "run_id": run_id})
        assert r.status_code == 201, r.text
        plans[model] = client.get(f"/api/serving-plans/{r.json()['id']}").json()["plan"]
    assert plans["Qwen/Qwen3-8B-FP8"]["model"]["bytes_per_parameter"] == 1.0
    assert plans["Qwen/Qwen3-8B"]["model"]["bytes_per_parameter"] == 2.0
    assert plans["Qwen/Qwen3-8B-FP8"]["sizing"]["weights_gib"] == pytest.approx(plans["Qwen/Qwen3-8B"]["sizing"]["weights_gib"] / 2)
    assert plans["Qwen/Qwen3-8B-FP8"]["model"]["name"] == "Qwen/Qwen3-8B-FP8"  # what the tuner serves
    r = client.post("/api/serving-plans", json={"upload_id": upload_id, "component": "support-bot", "model": "meta-llama/Llama-3.1-8B"})
    assert r.status_code == 400 and "not one of the self-hosted models" in r.json()["detail"]


def test_a_changed_repository_is_read_again(server, repo_dir):  # noqa: F811
    client = server[0]
    before = {m["model"] for m in client.get("/api/self-hosted-models").json()}
    (repo_dir / "models" / "Qwen__Qwen3-8B-Base.json").unlink()
    after = {m["model"] for m in client.get("/api/self-hosted-models").json()}
    assert "Qwen/Qwen3-8B" in before and "Qwen/Qwen3-8B" not in after


def test_without_a_repository_the_hand_written_list_is_used(server, tmp_path):
    _, catalog, _, _ = server
    client = TestClient(create_app(tmp_path / "other", catalog / "catalog.yaml"))
    models = client.get("/api/self-hosted-models").json()
    assert {m["model"] for m in models} == {"Qwen/Qwen3-8B", "Qwen/Qwen3-32B", "meta-llama/Llama-3.1-8B-Instruct"}
    assert all(m["precision"] is None for m in models) and client.get("/api/self-hosted-models/withheld").json() == []


def test_an_empty_repository_says_what_to_run(tmp_path, server):
    _, catalog, _, _ = server
    client = TestClient(create_app(tmp_path / "d", catalog / "catalog.yaml", model_repository=tmp_path / "empty"))
    r = client.get("/api/self-hosted-models")
    assert r.status_code == 503 and "repository sync" in r.json()["detail"]


def test_the_source_says_where_the_models_come_from(server, repo_dir, tmp_path):  # noqa: F811
    client, catalog, _, _ = server
    source = client.get("/api/self-hosted-models/source").json()
    assert source["kind"] == "repository" and source["models"] >= 5 and source["withheld"] >= 1
    assert source["synced_at"] and source["extracted_at"]  # the fixture's sync wrote a report
    plain = TestClient(create_app(tmp_path / "x", catalog / "catalog.yaml")).get("/api/self-hosted-models/source").json()
    assert plain == {"kind": "list", "models": 3, "withheld": 0, "synced_at": None, "extracted_at": None}
