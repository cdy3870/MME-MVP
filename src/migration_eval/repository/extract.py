"""MR-2: from MR-1's snapshots to catalog models (variants grouped, facts with sources) and the
curator queue.

    <data_dir>/models/<org>__<name>.json   one model: its id (the root repo), name, maker and
                                           variants, each with its role, parent and facts
    <data_dir>/curator/queue.json          what a person has to settle (MR-5 works through it)

Queue items, each with a stable id so a re-run doesn't add it twice or reopen a closed one:

    "card_vs_files"       the card states a different figure than the files (files kept)
    "uncertain_variant"   a repo attached to a model by its name only, or that could belong to
                          several models
    "low_confidence"      a key fact (architecture, parameters, context length, precision) the
                          files don't give

MR-4 takes these models into the catalog's schema and puts them on the discovery ladder.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from migration_eval.repository.facts import Extracted, Fact, extract, read_card
from migration_eval.repository.raw import RawStore
from migration_eval.repository.sync import ModelSnapshot, _slug, _write_json
from migration_eval.repository.variants import Link, families, role

KEY_FACTS = ("architecture", "parameters", "context_length", "precision")
NAME_MATCH_CONFIDENCE = 0.6


class VariantEntry(BaseModel):
    repo: str
    sha: str
    role: str  # base, instruct, quantized, fine-tune
    parent: str | None
    relation: str | None
    linked_by: str  # relation tag, card base_model, name, none
    link_confidence: float
    facts: dict[str, Fact]
    synced_at: str


class ModelEntry(BaseModel):
    id: str  # the root repo
    name: str
    maker: str
    root_synced: bool  # False: the root repo itself wasn't taken in (only its copies were)
    variants: list[VariantEntry]
    extracted_at: str


class CuratorItem(BaseModel):
    id: str
    kind: Literal["card_vs_files", "uncertain_variant", "low_confidence"]
    repo: str
    model_id: str
    summary: str
    details: dict[str, Any]
    created_at: str
    status: Literal["open", "accepted", "corrected", "rejected"] = "open"


class ExtractReport(BaseModel):
    models: int
    variants: int
    queued: int  # new items this run
    open_items: int


def _item_id(*parts: Any) -> str:
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def load_snapshots(data_dir: Path) -> list[ModelSnapshot]:
    folder = Path(data_dir) / "snapshots"
    return [ModelSnapshot.model_validate_json(p.read_text()) for p in sorted(folder.glob("*.json"))] if folder.exists() else []


def _inherit_parameters(repo: str, links: dict[str, Link], extracted: dict[str, Extracted]) -> None:
    """A copy whose weights don't give the parameter count takes its nearest ancestor's."""
    fact = extracted[repo].facts["parameters"]
    if fact.value is not None:
        return
    parent, seen = links[repo].parent, {repo}
    while parent is not None and parent not in seen:
        seen.add(parent)
        ancestor = extracted.get(parent)
        if ancestor is not None and ancestor.facts["parameters"].value is not None:
            source = ancestor.facts["parameters"]
            extracted[repo].facts["parameters"] = source.model_copy(update={
                "verification": "inferred", "confidence": 0.8,
                "note": f"from {parent}; {fact.note}" if fact.note else f"from {parent}",
            })  # fmt: skip
            return
        parent = links[parent].parent if parent in links else None


def extract_all(data_dir: Path, now: datetime | None = None) -> ExtractReport:
    data_dir = Path(data_dir)
    stamp = (now or datetime.now(timezone.utc)).isoformat()
    snaps = {s.repo: s for s in load_snapshots(data_dir)}
    raw = RawStore(data_dir / "raw")
    fams, links = families(snaps.values())
    extracted = {repo: extract(s, read_card(s, raw.read)) for repo, s in snaps.items()}
    for repo in extracted:
        _inherit_parameters(repo, links, extracted)

    items: list[CuratorItem] = []
    models = 0
    for root, family in fams.items():
        variants = []
        for repo in family.members:
            snap, link, facts = snaps[repo], links[repo], extracted[repo]
            variants.append(VariantEntry(
                repo=repo, sha=snap.sha, role=role(snap, link), parent=link.parent, relation=link.relation,
                linked_by=link.how, link_confidence=link.confidence, facts=facts.facts, synced_at=snap.synced_at,
            ))  # fmt: skip
            for c in facts.conflicts:
                items.append(CuratorItem(
                    id=_item_id("card_vs_files", repo, c.fact, c.file_value, c.card_value), kind="card_vs_files", repo=repo,
                    model_id=root, created_at=stamp,
                    summary=f"{c.fact}: the files say {c.file_value}, the card says {c.card_value:g}" if isinstance(c.card_value, float)
                    else f"{c.fact}: the files say {c.file_value}, the card says {c.card_value}",
                    details=c.model_dump(),
                ))  # fmt: skip
            if link.how.startswith("name"):
                attached = link.parent is not None
                items.append(CuratorItem(
                    id=_item_id("uncertain_variant", repo, link.parent, link.how), kind="uncertain_variant", repo=repo,
                    model_id=root, created_at=stamp,
                    summary=f"grouped under {link.parent} by name only" if attached else f"could belong to several models: {link.how}",
                    details={"parent": link.parent, "how": link.how, "confidence": link.confidence},
                ))  # fmt: skip
            for name in KEY_FACTS:
                fact = facts.facts[name]
                if fact.value is None:
                    items.append(CuratorItem(
                        id=_item_id("low_confidence", repo, name, snap.sha), kind="low_confidence", repo=repo, model_id=root,
                        created_at=stamp, summary=f"{name}: the files don't give it ({fact.note or 'no value'})",
                        details={"fact": name, "note": fact.note},
                    ))  # fmt: skip
        root_name = root.rsplit("/", 1)[-1]
        entry = ModelEntry(
            id=root, name=root_name.removesuffix("-Base"), maker=root.split("/", 1)[0], root_synced=root in snaps,
            variants=sorted(variants, key=lambda v: (["base", "instruct", "quantized", "fine-tune"].index(v.role), v.repo)),
            extracted_at=stamp,
        )  # fmt: skip
        _write_json(data_dir / "models" / f"{_slug(root)}.json", entry.model_dump_json(indent=2))
        models += 1

    queue_path = data_dir / "curator" / "queue.json"
    existing = {i["id"]: i for i in json.loads(queue_path.read_text())} if queue_path.exists() else {}
    new = [i for i in items if i.id not in existing]
    merged = list(existing.values()) + [i.model_dump() for i in new]
    _write_json(queue_path, json.dumps(merged, indent=2, default=str))
    return ExtractReport(
        models=models, variants=len(snaps), queued=len(new),
        open_items=sum(1 for i in merged if i.get("status", "open") == "open"),
    )  # fmt: skip


def load_model(data_dir: Path, model_id: str) -> ModelEntry | None:
    path = Path(data_dir) / "models" / f"{_slug(model_id)}.json"
    return ModelEntry.model_validate_json(path.read_text()) if path.exists() else None


def load_queue(data_dir: Path) -> list[CuratorItem]:
    path = Path(data_dir) / "curator" / "queue.json"
    return [CuratorItem.model_validate(i) for i in json.loads(path.read_text())] if path.exists() else []
