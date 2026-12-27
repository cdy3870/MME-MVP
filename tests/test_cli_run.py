"""`migration-eval run` with the correctness judge (EVL-9): keys, confirmation and the labels file."""

from __future__ import annotations

import json
import stat

from typer.testing import CliRunner

from migration_eval import cli
from migration_eval.replay import ReplayResult

# tests/ has no __init__.py files, so pytest puts this directory on sys.path (prepend mode).
from test_run import catalog_path, records  # noqa: F401 - catalog_path is a fixture


def fake_make_complete(client, keys, source_provider):
    async def complete(provider, model, request):
        if provider == "anthropic":  # the judge
            return ReplayResult('{"label": "correct", "reason": "fine"}', None, 500, 20, 1.0, None)
        return ReplayResult(f"answer to {request.messages[-1].content}", None, 100, 20, 40.0, None)

    return complete


def invoke(tmp_path, catalog, *extra, env=None):
    path = tmp_path / "records.jsonl"
    path.write_text("".join(r.model_dump_json() + "\n" for r in records(60)))
    args = ["run", str(path), "--component", "support", "--cap", "50", "--allow", "openai", "--catalog", str(catalog),
            "--speed", "1000", "--out", str(tmp_path / "report.json"), *extra]  # fmt: skip
    return CliRunner().invoke(cli.app, args, env={"OPENAI_API_KEY": "sk-test", **(env or {})})


def test_without_an_anthropic_key_the_judge_fails_before_anything_is_sent(tmp_path, catalog_path, monkeypatch):  # noqa: F811
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(cli, "make_complete", fake_make_complete)
    result = invoke(tmp_path, catalog_path, "--yes")
    assert result.exit_code != 0 and "ANTHROPIC_API_KEY" in result.output and "--no-judge" in result.output
    assert not (tmp_path / "report.json").exists()


def test_the_judge_asks_first_and_writes_its_labels_beside_the_report(tmp_path, catalog_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(cli, "make_complete", fake_make_complete)
    asked = invoke(tmp_path, catalog_path, env={"ANTHROPIC_API_KEY": "sk-ant-test"})  # no --yes: answers "no"
    assert "also go to anthropic (claude-opus-5-5) to judge correctness" in asked.output and asked.exit_code == 1

    result = invoke(tmp_path, catalog_path, "--yes", env={"ANTHROPIC_API_KEY": "sk-ant-test"})
    assert result.exit_code == 0, result.output
    assert "The current model was correct 100.0% of the time" in result.output
    labels = tmp_path / "report.correctness.jsonl"
    rows = [json.loads(line) for line in labels.read_text().splitlines()]
    assert rows and {r["model"] for r in rows} >= {"gpt-4o", "good-model"} and rows[0]["label"] == "correct"
    assert rows[0]["judge_model"] == "claude-opus-5-5" and rows[0]["prompt_version"] == "correctness-v1"
    assert stat.S_IMODE(labels.stat().st_mode) == 0o600
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["judge"]["model"] == "claude-opus-5-5" and report["incumbent"]["correctness"]["rate"] == 1.0


def test_no_judge_runs_as_before(tmp_path, catalog_path, monkeypatch):  # noqa: F811
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(cli, "make_complete", fake_make_complete)
    result = invoke(tmp_path, catalog_path, "--yes", "--no-judge")
    assert result.exit_code == 0, result.output
    assert not (tmp_path / "report.correctness.jsonl").exists()
    assert json.loads((tmp_path / "report.json").read_text())["judge"] is None


def test_an_openrouter_judge_needs_a_model_and_its_own_key(tmp_path, catalog_path, monkeypatch):  # noqa: F811
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(cli, "make_complete", fake_or_make_complete)
    no_model = invoke(tmp_path, catalog_path, "--yes", "--judge-provider", "openrouter")
    assert no_model.exit_code != 0 and "--judge-model" in no_model.output
    no_key = invoke(tmp_path, catalog_path, "--yes", "--judge-provider", "openrouter", "--judge-model", "qwen/qwen3-235b-a22b")
    assert no_key.exit_code != 0 and "OPENROUTER_API_KEY" in no_key.output

    result = invoke(
        tmp_path, catalog_path, "--yes", "--judge-provider", "openrouter", "--judge-model", "qwen/qwen3-235b-a22b",
        env={"OPENROUTER_API_KEY": "sk-or-test"},
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "isn't priced in the catalog, so its calls were not counted against the cap" in result.output
    rows = [json.loads(line) for line in (tmp_path / "report.correctness.jsonl").read_text().splitlines()]
    assert {(r["judge_provider"], r["judge_model"]) for r in rows} == {("openrouter", "qwen/qwen3-235b-a22b")}


def fake_or_make_complete(client, keys, source_provider):
    async def complete(provider, model, request):
        if provider == "openrouter":
            assert keys["openrouter"] == "sk-or-test"
            return ReplayResult('{"label": "correct", "reason": "fine"}', None, 500, 20, 1.0, None)
        return ReplayResult(f"answer to {request.messages[-1].content}", None, 100, 20, 40.0, None)

    return complete


def test_the_judge_decides_agreement_unless_exact_agreement_is_asked_for(tmp_path, catalog_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(cli, "make_complete", fake_make_complete)
    env = {"ANTHROPIC_API_KEY": "sk-ant-test"}
    judged = invoke(tmp_path, catalog_path, "--yes", env=env)
    assert "Agreement was decided by the judge" in judged.output
    assert json.loads((tmp_path / "report.json").read_text())["judge"]["agreement_prompt_version"] == "equivalence-v1"
    exact = invoke(tmp_path, catalog_path, "--yes", "--exact-agreement", env=env)
    assert exact.exit_code == 0 and "Agreement was decided by the judge" not in exact.output
    assert json.loads((tmp_path / "report.json").read_text())["judge"]["agreement_prompt_version"] is None
