"""EVL-9 through the server: a run with the correctness judge, locally and on AWS Batch."""

from __future__ import annotations

import json
import time

from fastapi.testclient import TestClient

from migration_eval.replay import ReplayResult
from migration_eval.server.app import create_app

# tests/ has no __init__.py files, so pytest puts this directory on sys.path (prepend mode).
from test_run import factory
from test_server_batch import CATALOG, REPORT_JSON, aws, client, data_dir, request, start, upload_id  # noqa: F401 - fixtures


def judged_factory():
    """The replays answer like test_run's fake; the judge (anthropic) says every output is correct."""
    replays = factory()

    def make(source_provider):
        replay = replays(source_provider)

        async def complete(provider, model, request):
            if provider == "anthropic" and model == "claude-opus-5-5":
                return ReplayResult('{"label": "correct", "reason": "matches the diff"}', None, 800, 30, 1.0, None)
            return await replay(provider, model, request)

        return complete

    return make


def test_a_judged_local_run_needs_the_anthropic_key(data_dir, upload_id, monkeypatch):  # noqa: F811
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    client = TestClient(create_app(data_dir, CATALOG, factory_builder=lambda http, keys: judged_factory()))
    body = {"upload_id": upload_id, "component": "support", "spending_cap_usd": 5.0, "allow": ["openai"], "replay_speed": 1000.0, "confirmed": True}
    refused = client.post("/api/runs", json={**body, "judge": True})
    assert refused.status_code == 400 and "ANTHROPIC_API_KEY" in refused.json()["detail"]
    assert client.post("/api/runs", json=body).status_code == 201  # without the judge, no Anthropic key is needed


def test_a_judged_local_run_keeps_its_labels_apart_from_the_report(data_dir, upload_id, monkeypatch):  # noqa: F811
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    with TestClient(create_app(data_dir, CATALOG, factory_builder=lambda http, keys: judged_factory())) as client:
        run = start(client, upload_id, allow=["openai"], spending_cap_usd=20.0, judge=True)
        deadline = time.monotonic() + 30
        while (got := client.get(f"/api/runs/{run['id']}").json())["state"] in ("queued", "running"):
            assert time.monotonic() < deadline, got
            time.sleep(0.05)
        assert got["state"] == "done", got
        assert "correctness baseline" in got["stages_done"]
        report = client.get(f"/api/runs/{run['id']}/report").json()
        assert report["judge"]["model"] == "claude-opus-5-5" and report["incumbent"]["correctness"]["rate"] == 1.0
        labels = client.get(f"/api/runs/{run['id']}/correctness-labels")
        rows = [json.loads(line) for line in labels.text.splitlines()]
    assert labels.status_code == 200 and rows and {r["label"] for r in rows} == {"correct"}
    assert "matches the diff" not in json.dumps(report)  # the reasons stay out of the report


def test_a_judged_batch_run_tells_the_worker_and_collects_its_labels(client, aws, upload_id):  # noqa: F811
    run = start(client, upload_id, judge=True, judge_rubric="Label each finding valid, nitpick or wrong.")
    env = {e["name"]: e["value"] for e in aws.batch.submitted[0]["containerOverrides"]["environment"]}
    assert env["JUDGE_MODEL"] == "claude-opus-5-5" and env["JUDGE_RUBRIC"].startswith("Label each finding")

    assert client.get(f"/api/runs/{run['id']}/correctness-labels").status_code == 404  # not finished
    aws.batch.jobs[run["batch_job_id"]] = {"status": "SUCCEEDED"}
    labels = b'{"provider": "anthropic", "model": "claude-haiku-5-5", "request_id": "r1", "label": "correct"}\n'
    aws.s3.worker_writes(run["id"], "status.json", {"status": "completed", "has_report": True, "spent_usd": 0.4, "stages_done": []})
    aws.s3.worker_writes(run["id"], "correctness.jsonl", labels)
    aws.s3.worker_writes(run["id"], "report.json", REPORT_JSON)
    assert client.get(f"/api/runs/{run['id']}").json()["state"] == "done"
    assert client.get(f"/api/runs/{run['id']}/correctness-labels").content == labels


def test_an_unjudged_batch_run_sends_no_judge_settings(client, aws, upload_id):  # noqa: F811
    start(client, upload_id)
    env = {e["name"] for e in aws.batch.submitted[0]["containerOverrides"]["environment"]}
    assert "JUDGE_MODEL" not in env and "JUDGE_RUBRIC" not in env


def test_a_judge_on_openrouter_needs_a_model_and_goes_to_the_worker(client, aws, upload_id):  # noqa: F811
    refused = client.post("/api/runs", json={**request(upload_id), "judge": True, "judge_provider": "openrouter"})
    assert refused.status_code == 400 and "Name the judge's model" in refused.json()["detail"]
    unknown = client.post("/api/runs", json={**request(upload_id), "judge": True, "judge_provider": "nowhere", "judge_model": "m"})
    assert unknown.status_code == 400 and "No support for judge provider" in unknown.json()["detail"]
    start(client, upload_id, judge=True, judge_provider="openrouter", judge_model="qwen/qwen3-235b-a22b")
    env = {e["name"]: e["value"] for e in aws.batch.submitted[-1]["containerOverrides"]["environment"]}
    assert (env["JUDGE_PROVIDER"], env["JUDGE_MODEL"]) == ("openrouter", "qwen/qwen3-235b-a22b")


def test_exact_agreement_is_passed_to_the_worker(client, aws, upload_id):  # noqa: F811
    start(client, upload_id, judge=True, judge_agreement=False)
    env = {e["name"]: e["value"] for e in aws.batch.submitted[-1]["containerOverrides"]["environment"]}
    assert env["JUDGE_AGREEMENT"] == "0"
