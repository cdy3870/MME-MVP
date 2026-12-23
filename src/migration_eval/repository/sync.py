"""MR-1: the daily sync from the Hugging Face Hub.

    <data_dir>/state.json                 per model: last commit seen and fetched, size, decision
    <data_dir>/snapshots/<org>__<name>.json   per taken-in model: what MR-2 reads (latest only)
    <data_dir>/raw/                       every response, by content hash (raw.py)
    <data_dir>/reports/sync-<time>.json   what each sync did: fetched, unchanged, in, out, errors

Which models are looked at: every text-generation model of each allow-listed maker, plus the
`popular_scan` most-downloaded text-generation models (where popular community fine-tunes show
up). Listing all of the Hub's text-generation models would take thousands of calls a day for
models the popularity rule would drop anyway.

Per model, cheapest first:
    1. the list entry: task, license, maker or popularity (no extra call). Re-applied every
       sync, because downloads and likes change while the commit doesn't;
    2. if it passes and its commit changed since the last fetch (or was never fetched): the
       model's info (weight-file metadata, card data, gated flag, files), then the size cap;
       otherwise the size cap again with the parameter count kept from the last fetch, so a
       rules change applies without calls;
    3. if it is taken in and changed: `config.json`, `README.md` (the model card) and
       `model.safetensors.index.json` at that commit. A gated repo our token can't open keeps
       its info (the Hub shows that much) and marks the files "denied".

One model's error doesn't stop the sync: it is reported and retried next time.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from migration_eval.repository.hub import AccessDenied, HubClient, HubError, has_file
from migration_eval.repository.raw import RawRef, RawStore
from migration_eval.repository.rules import InclusionRules, decide, license_of

FILES = ("config.json", "README.md", "model.safetensors.index.json")


class StateEntry(BaseModel):
    sha: str | None = None  # the commit the list showed last
    fetched_sha: str | None = None  # the commit we last fetched details for
    parameters: int | None = None  # from that fetch (safetensors total)
    size_known: bool = False  # whether that fetch happened (parameters may be None after it)
    architectures: list[str] | None = None  # from that fetch: the task check for repos without one
    included: bool = False
    reasons: list[str] = []
    synced_at: str | None = None


class SyncState(BaseModel):
    models: dict[str, StateEntry] = {}


class FileRef(BaseModel):
    status: str  # "fetched", "denied" (gated), "missing" (the repo has no such file)
    raw: dict[str, Any] | None = None  # the RawRef of the body when fetched


class ModelSnapshot(BaseModel):
    """What the sync saw for one taken-in model at one commit; MR-2 extracts facts from it."""

    repo: str
    sha: str
    last_modified: str | None
    synced_at: str
    pipeline_tag: str | None
    library_name: str | None
    license: str | None
    gated: bool | str  # False, or "auto"/"manual" (terms to accept)
    downloads: int
    likes: int
    tags: list[str]
    parameters: int | None
    parameters_by_dtype: dict[str, int]
    weights_bytes: int | None
    card_data: dict[str, Any]
    config: dict[str, Any] | None  # config.json; the Hub's partial copy when the file is gated
    config_from: str  # "file" or "hub info"
    # The Hub's own copy (architectures, model_type, tokenizer_config with the chat template):
    # kept even when config.json was read, because the chat template is only here (MR-2).
    hub_config: dict[str, Any] | None = None
    files: dict[str, FileRef]
    info_raw: dict[str, Any]  # the RawRef of the model-info response
    reasons: list[str]


class SyncReport(BaseModel):
    started_at: str
    finished_at: str | None = None
    considered: int = 0
    fetched: list[str] = []  # details fetched this time (new or changed commits)
    unchanged: list[str] = []  # same commit as last time: no details fetched
    included: list[str] = []
    excluded: list[dict[str, Any]] = []  # {repo, reasons}
    errors: list[dict[str, str]] = []  # {repo, error}
    api_calls: int = 0


def _slug(repo: str) -> str:
    return repo.replace("/", "__")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def load_state(data_dir: Path) -> SyncState:
    path = data_dir / "state.json"
    return SyncState.model_validate_json(path.read_text()) if path.exists() else SyncState()


def _write_json(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def candidates(client: HubClient, rules: InclusionRules) -> dict[str, dict[str, Any]]:
    """The models to look at: the makers' text-generation models, then the most-downloaded ones."""
    found: dict[str, dict[str, Any]] = {}
    for tag in rules.pipeline_tags:
        for maker in rules.makers:
            for entry in client.list_models(author=maker, pipeline_tag=tag):
                found.setdefault(entry["id"], entry)
        if rules.popular_scan:
            for entry in client.list_models(pipeline_tag=tag, limit=rules.popular_scan):
                found.setdefault(entry["id"], entry)
    return found


def _ref(raw: RawStore) -> dict[str, Any] | None:
    return raw.last.__dict__.copy() if isinstance(raw.last, RawRef) else None


def _snapshot(client: HubClient, raw: RawStore, info: dict[str, Any], reasons: list[str], now: str) -> ModelSnapshot:
    repo, sha = info["id"], info["sha"]
    info_raw = _ref(raw) or {}
    files: dict[str, FileRef] = {}
    config: dict[str, Any] | None = None
    for path in FILES:
        if not has_file(info, path):
            files[path] = FileRef(status="missing")
            continue
        try:
            body = client.file(repo, sha, path)
        except AccessDenied:
            files[path] = FileRef(status="denied")
            continue
        if body is None:
            files[path] = FileRef(status="missing")
            continue
        files[path] = FileRef(status="fetched", raw=_ref(raw))
        if path == "config.json":
            try:
                config = json.loads(body)
            except ValueError:
                config = None
    safetensors = info.get("safetensors") or {}
    return ModelSnapshot(
        repo=repo, sha=sha, last_modified=info.get("lastModified"), synced_at=now,
        pipeline_tag=info.get("pipeline_tag"), library_name=info.get("library_name"),
        license=license_of(info) or (info.get("cardData") or {}).get("license"),
        gated=info.get("gated", False), downloads=int(info.get("downloads") or 0), likes=int(info.get("likes") or 0),
        tags=list(info.get("tags") or []), parameters=safetensors.get("total"),
        parameters_by_dtype=dict(safetensors.get("parameters") or {}), weights_bytes=safetensors.get("totalFileSize"),
        card_data=dict(info.get("cardData") or {}),
        config=config if config is not None else info.get("config"),
        config_from="file" if config is not None else "hub info", hub_config=info.get("config"),
        files=files, info_raw=info_raw, reasons=reasons,
    )  # fmt: skip


def sync(
    client: HubClient,
    rules: InclusionRules,
    data_dir: Path,
    raw: RawStore | None = None,
    listed: dict[str, dict[str, Any]] | None = None,
) -> SyncReport:
    """One sync (module docstring). The client should send its responses to `raw`. `listed`
    replaces the Hub listing (tests, or a re-check of chosen models)."""
    data_dir = Path(data_dir)
    raw = raw or RawStore(data_dir / "raw")
    state = load_state(data_dir)
    report = SyncReport(started_at=_now().isoformat())
    calls_before = client.calls

    if listed is None:
        try:
            listed = candidates(client, rules)
        except HubError as e:
            report.errors.append({"repo": "(listing)", "error": str(e)})
            listed = {}
    report.considered = len(listed)

    for repo, listing in listed.items():
        now = _now().isoformat()
        entry = state.models.get(repo, StateEntry())
        entry.sha, entry.synced_at = listing.get("sha"), now
        decision = decide(rules, listing)
        try:
            if decision.included:
                if entry.fetched_sha == listing.get("sha") and entry.size_known:
                    report.unchanged.append(repo)
                    decision = decide(rules, listing, entry.parameters, has_size=True, architectures=entry.architectures)
                else:
                    info = client.model_info(repo)
                    parameters = (info.get("safetensors") or {}).get("total")
                    entry.fetched_sha, entry.parameters, entry.size_known = info.get("sha"), parameters, True
                    report.fetched.append(repo)
                    # The list entry wins on popularity and task: it is what today's decision is on.
                    architectures = (info.get("config") or {}).get("architectures")
                    entry.architectures = architectures
                    decision = decide(rules, {**info, **listing}, parameters, has_size=True, architectures=architectures)
                    if decision.included:
                        snapshot = _snapshot(client, raw, info, decision.reasons, now)
                        _write_json(data_dir / "snapshots" / f"{_slug(repo)}.json", snapshot.model_dump_json(indent=2))
        except HubError as e:
            report.errors.append({"repo": repo, "error": str(e)})
            state.models[repo] = entry
            continue
        entry.included, entry.reasons = decision.included, decision.reasons
        state.models[repo] = entry
        if decision.included:
            report.included.append(repo)
        else:
            report.excluded.append(decision.to_json())

    report.finished_at = _now().isoformat()
    report.api_calls = client.calls - calls_before
    _write_json(data_dir / "state.json", state.model_dump_json(indent=2))
    stamp = report.started_at.replace(":", "").replace("-", "").split(".")[0]
    _write_json(data_dir / "reports" / f"sync-{stamp}.json", report.model_dump_json(indent=2))
    return report


def load_snapshot(data_dir: Path, repo: str) -> ModelSnapshot | None:
    path = Path(data_dir) / "snapshots" / f"{_slug(repo)}.json"
    return ModelSnapshot.model_validate_json(path.read_text()) if path.exists() else None
