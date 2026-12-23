"""MR-1: inclusion rules and the sync, on recorded real Hub responses."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from migration_eval.capture.file_checks import FileRejected
from migration_eval.repository.hub import HubClient
from migration_eval.repository.raw import RawStore
from migration_eval.repository.rules import DEFAULT_RULES_PATH, InclusionRules, decide, license_of, load_rules
from migration_eval.repository.sync import load_snapshot, load_state, sync

# tests/ has no __init__.py files, so pytest puts this directory on sys.path (prepend mode).
from hub_replay import Replay

ROOT = Path(__file__).resolve().parents[2]
RULES = load_rules(ROOT / DEFAULT_RULES_PATH)
MAKER, OVER_CAP, GATED, GGUF = "Qwen/Qwen3-8B", "Qwen/Qwen2.5-72B-Instruct", "meta-llama/Llama-3.1-8B-Instruct", "Qwen/Qwen3-8B-GGUF"


def listing(info: dict, **changes) -> dict:
    """A model-list entry for a model, from its recorded info."""
    keep = ("id", "sha", "lastModified", "downloads", "likes", "gated", "tags", "pipeline_tag", "library_name")
    return {**{k: info.get(k) for k in keep}, **changes}


# --- rules ---------------------------------------------------------------------------------


def test_the_repo_rules_file_loads():
    assert RULES.max_parameters_b == 32 and "Qwen" in RULES.makers and RULES.pipeline_tags == ["text-generation"]


def test_bad_rules_are_refused(tmp_path):
    path = tmp_path / "r.yaml"
    path.write_text("pipeline_tags: []\nmax_parameters_b: 0\npopularity: {min_downloads: 1, min_likes: 1}\npopular_scan: 1\n")
    with pytest.raises(FileRejected, match="not valid inclusion rules"):
        load_rules(path)


def test_decisions_on_real_models():
    r = Replay()
    qwen, big, gated, gguf, community = (r.info(m) for m in (MAKER, OVER_CAP, GATED, GGUF, r.community))

    ok = decide(RULES, qwen, qwen["safetensors"]["total"], has_size=True)
    assert ok.included and ok.reasons[0] == "maker Qwen is allow-listed" and "8.2B parameters" in ok.reasons[1]

    over = decide(RULES, big, big["safetensors"]["total"], has_size=True)
    assert not over.included and "over the 32B cap" in over.reasons[0] and over.reasons[0].startswith("72.")

    assert decide(RULES, gated, gated["safetensors"]["total"], has_size=True).included  # gated is MR-3's call
    assert license_of(gated) == "llama3.1"

    no_size = decide(RULES, gguf, (gguf.get("safetensors") or {}).get("total"), has_size=True)
    assert not no_size.included and "no safetensors" in no_size.reasons[0]

    unpopular = decide(RULES, community)
    assert not unpopular.included and "below the popularity threshold" in unpopular.reasons[0]
    popular = decide(RULES, {**community, "downloads": 2_000_000})
    assert popular.included and popular.needs_size and popular.reasons[0].startswith("popular:")


def test_every_reason_is_kept():
    rules = RULES.model_copy(update={"blocked_licenses": ["other"]})
    d = decide(rules, {"id": "someone/x", "pipeline_tag": "image-to-text", "tags": ["license:other"], "downloads": 3, "likes": 0})
    assert len(d.reasons) == 3  # wrong task, blocked license, unpopular community model


# --- sync ----------------------------------------------------------------------------------


def _run(tmp_path, replay, listed, rules=RULES):
    raw = RawStore(tmp_path / "raw")
    with HubClient(transport=replay.transport(), on_response=raw.save) as hub:
        return sync(hub, rules, tmp_path, raw=raw, listed=listed)


def _listed(replay, *repos, **changes):
    return {repo: listing(replay.info(repo), **changes.get(repo.replace("/", "_").replace("-", "_").replace(".", "_"), {})) for repo in repos}


def test_first_sync_fetches_and_snapshots_what_it_takes_in(tmp_path):
    replay = Replay()
    report = _run(tmp_path, replay, _listed(replay, MAKER, OVER_CAP, GATED, GGUF, replay.community))
    assert sorted(report.included) == sorted([GATED, MAKER])
    excluded = {e["repo"]: e["reasons"] for e in report.excluded}
    assert set(excluded) == {OVER_CAP, GGUF, replay.community}
    # The unpopular community model was decided on the list alone: no info call for it.
    assert not any(replay.community in url for url in replay.requests)
    assert sorted(report.fetched) == sorted([MAKER, OVER_CAP, GATED, GGUF]) and report.errors == []

    snap = load_snapshot(tmp_path, MAKER)
    assert snap.parameters > 8e9 and snap.license == "apache-2.0" and snap.gated is False
    assert snap.config_from == "file" and snap.config["max_position_embeddings"] == 40960
    assert {p: f.status for p, f in snap.files.items()} == {"config.json": "fetched", "README.md": "fetched", "model.safetensors.index.json": "fetched"}
    card = snap.files["README.md"].raw
    assert card["url"].endswith(f"/{MAKER}/resolve/{snap.sha}/README.md")  # traceable to repo, commit, file
    assert (tmp_path / "raw" / "objects" / card["sha256"]).exists()

    gated = load_snapshot(tmp_path, GATED)
    assert gated.gated == "manual" and gated.files["config.json"].status == "denied"
    assert gated.config_from == "hub info" and gated.config["architectures"]  # the Hub's partial copy
    assert load_snapshot(tmp_path, OVER_CAP) is None


def test_second_sync_skips_unchanged_commits(tmp_path):
    replay = Replay()
    listed = _listed(replay, MAKER, OVER_CAP, replay.community)
    _run(tmp_path, replay, listed)
    replay.requests.clear()
    report = _run(tmp_path, replay, listed)
    assert replay.requests == [] and report.api_calls == 0  # nothing changed: nothing fetched
    assert sorted(report.unchanged) == sorted([MAKER, OVER_CAP]) and report.included == [MAKER]


def test_a_community_model_that_became_popular_is_taken_in(tmp_path):
    replay = Replay()
    _run(tmp_path, replay, _listed(replay, replay.community))
    grown = {replay.community: listing(replay.info(replay.community), downloads=5_000_000)}
    report = _run(tmp_path, replay, grown)
    assert report.included == [replay.community] and report.fetched == [replay.community]
    assert load_snapshot(tmp_path, replay.community).reasons[0].startswith("popular:")


def test_a_rules_change_applies_without_calls(tmp_path):
    replay = Replay()
    listed = _listed(replay, MAKER)
    _run(tmp_path, replay, listed)
    replay.requests.clear()
    tighter = RULES.model_copy(update={"max_parameters_b": 7})
    report = _run(tmp_path, replay, listed, rules=tighter)
    assert replay.requests == [] and report.included == []
    assert "over the 7B cap" in report.excluded[0]["reasons"][0]
    assert load_state(tmp_path).models[MAKER].included is False


def test_a_new_commit_is_fetched_again(tmp_path):
    replay = Replay()
    _run(tmp_path, replay, _listed(replay, MAKER))
    moved = {MAKER: listing(replay.info(MAKER), sha="0" * 40)}
    replay.requests.clear()
    report = _run(tmp_path, replay, moved)
    assert report.fetched == [MAKER] and any("/api/models/Qwen/Qwen3-8B?" in u for u in replay.requests)


def test_one_models_error_doesnt_stop_the_sync(tmp_path):
    replay = Replay()
    broken = next(url for url in replay.by_url if url.startswith(f"https://huggingface.co/api/models/{OVER_CAP}?"))
    replay.extra[broken] = httpx.Response(500)
    raw = RawStore(tmp_path / "raw")
    with HubClient(transport=replay.transport(), on_response=raw.save, sleep=lambda s: None, max_retries=1) as hub:
        report = sync(hub, RULES, tmp_path, raw=raw, listed=_listed(replay, OVER_CAP, MAKER))
    assert report.included == [MAKER] and report.errors[0]["repo"] == OVER_CAP
    assert load_state(tmp_path).models[OVER_CAP].fetched_sha is None  # retried next time


def test_candidates_come_from_the_makers_and_the_popular_scan(tmp_path, monkeypatch):
    """With no listing given, the sync lists each maker's models and the most-downloaded ones."""
    from migration_eval.repository import sync as sync_module

    replay = Replay()
    seen_calls = []
    real = HubClient.list_models

    def recorded_pages(self, **kwargs):
        seen_calls.append(kwargs)
        # Replay only has these two listings recorded: Qwen's (2 a page) and the top 5.
        if kwargs.get("author"):
            return real(self, author="Qwen", pipeline_tag="text-generation", limit=3, page_size=2)
        return real(self, pipeline_tag="text-generation", limit=5)

    monkeypatch.setattr(HubClient, "list_models", recorded_pages)
    rules = InclusionRules.model_validate({**RULES.model_dump(), "makers": ["Qwen"], "popular_scan": 5})
    with HubClient(transport=replay.transport()) as hub:
        found = sync_module.candidates(hub, rules)
    assert seen_calls == [{"author": "Qwen", "pipeline_tag": "text-generation"}, {"pipeline_tag": "text-generation", "limit": 5}]
    assert len(found) >= 5 and any(repo.startswith("Qwen/") for repo in found)


def test_sync_command_with_only(tmp_path, monkeypatch):
    """`migration-eval repository sync --only REPO` checks just those repos (here against the recording)."""
    from typer.testing import CliRunner

    from migration_eval import cli
    from migration_eval.repository import hub as hub_module

    replay = Replay()
    real_init = hub_module.HubClient.__init__
    monkeypatch.setattr(hub_module.HubClient, "__init__", lambda self, token=None, **kw: real_init(self, token, transport=replay.transport(), **kw))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    result = CliRunner().invoke(cli.app, [
        "repository", "sync", "--data-dir", str(tmp_path), "--rules", str(ROOT / DEFAULT_RULES_PATH),
        "--only", MAKER, "--only", OVER_CAP,
    ])  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "1 taken in, 1 left out" in result.output and "over the 32B cap" in result.output
    assert load_snapshot(tmp_path, MAKER) is not None


def test_a_model_without_a_task_is_judged_by_its_architecture():
    """Older popular repos often have no task on the Hub (Mistral-7B-Instruct-v0.3 among them)."""
    listing = {"id": "mistralai/Mistral-7B-Instruct-v0.3", "pipeline_tag": None, "downloads": 10, "likes": 0, "tags": []}
    assert decide(RULES, listing).included  # the list alone can't tell: fetch the details
    assert decide(RULES, listing, 7_248_023_552, has_size=True, architectures=["MistralForCausalLM"]).included
    vision = decide(RULES, listing, 7_000_000_000, has_size=True, architectures=["LlavaForConditionalGeneration"])
    assert not vision.included and "isn't a causal language model" in vision.reasons[0]
    assert not decide(RULES, {**listing, "pipeline_tag": "image-text-to-text"}).included
