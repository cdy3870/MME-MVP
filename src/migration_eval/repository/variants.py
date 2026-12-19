"""MR-2: group related repos (base, instruct, quantized copies) into one catalog model.

Each repo's parent is found, most reliable first:

    1. the Hub's relation tags: `base_model:finetune:<repo>`, `base_model:quantized:<repo>`,
       `base_model:adapter:<repo>`, `base_model:merge:<repo>` (the relation is known);
    2. the card's `base_model` field (the parent is known, the relation isn't);
    3. a name match: the repo's name with variant words removed (`-AWQ`, `-FP8`, `-Instruct`,
       ...) equal to a known model's. Uncertain: the match is kept with a lower confidence and
       goes to the curator queue (MR-5). Several possible families: no match, queued.

A model is the root its variants lead to. A parent that wasn't synced (not taken in, or not
looked at yet) is still the root's id, so copies of it group together; its own facts arrive
when it is synced.

Roles: "base" (no parent), "instruct" (a finetune by the same maker), "quantized" (a quantized
copy, or any repo with a quantization config), "fine-tune" (someone else's finetune, an
adapter or a merge).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from migration_eval.repository.sync import ModelSnapshot

RELATIONS = ("finetune", "quantized", "adapter", "merge")

# Words in a repo name that mark a variant rather than a different model.
VARIANT_WORDS = {
    "instruct", "chat", "it", "base", "hf", "awq", "gptq", "fp8", "fp16", "bf16", "int4", "int8",
    "4bit", "8bit", "bnb", "gguf", "dynamic", "w4a16", "w8a8", "w8a16", "mlx", "exl2", "quantized",
}  # fmt: skip


@dataclass
class Link:
    repo: str
    parent: str | None
    relation: str | None  # finetune, quantized, adapter, merge; None when not stated
    how: str  # "relation tag", "card base_model", "name", "none"
    confidence: float


@dataclass
class Family:
    id: str  # the root repo
    members: list[str] = field(default_factory=list)


def stem(repo: str) -> str:
    """A repo's name with its variant words removed: "Qwen3-8B-AWQ" -> "qwen3-8b"."""
    name = repo.rsplit("/", 1)[-1].lower()
    parts = [p for p in re.split(r"[-_.]", name) if p and p not in VARIANT_WORDS]
    return "-".join(parts)


def stated_parent(snap: ModelSnapshot) -> Link:
    """The parent a repo states (relation tags, then the card's base_model)."""
    for tag in snap.tags:
        parts = tag.split(":", 2)
        if len(parts) == 3 and parts[0] == "base_model" and parts[1] in RELATIONS:
            return Link(snap.repo, parts[2], parts[1], "relation tag", 1.0)
    base = snap.card_data.get("base_model")
    if isinstance(base, list):
        base = base[0] if len(base) == 1 else None  # several parents (a merge): no single one
    if isinstance(base, str) and base and base != snap.repo:
        return Link(snap.repo, base, None, "card base_model", 0.9)
    return Link(snap.repo, None, None, "none", 1.0)


def link_all(snapshots: Iterable[ModelSnapshot]) -> dict[str, Link]:
    """Every repo's parent: stated, else by name among the repos that have no stated parent's
    family yet. Uncertain name matches are marked (confidence 0.6)."""
    snaps = {s.repo: s for s in snapshots}
    links = {repo: stated_parent(s) for repo, s in snaps.items()}
    # Stems of everything known: repos and the parents they name.
    known: dict[str, set[str]] = {}
    for repo, link in links.items():
        for r in filter(None, (repo, link.parent)):
            known.setdefault(stem(r), set()).add(r)
    for repo, link in links.items():
        if link.parent is not None:
            continue
        others = known.get(stem(repo), set()) - {repo}
        # A name match only for copies: a repo that looks like a base stays a root.
        if not others or _looks_like_root(snaps[repo]):
            continue
        roots = {r for r in others if links.get(r) is None or links[r].parent is None}
        if len(roots) == 1:
            links[repo] = Link(repo, roots.pop(), None, "name", 0.6)
        else:
            links[repo] = Link(repo, None, None, f"name (ambiguous: {', '.join(sorted(others))})", 0.0)
    return links


def _looks_like_root(snap: ModelSnapshot) -> bool:
    """A repo that isn't quantized and whose name has no variant words, or says it is the base
    ("Qwen3-8B-Base"), is a model of its own, not a copy: it is never attached by name."""
    quantized = (snap.config or {}).get("quantization_config") is not None
    parts = [p for p in re.split(r"[-_.]", snap.repo.rsplit("/", 1)[-1].lower()) if p]
    no_variant_words = stem(snap.repo) == "-".join(parts)
    return not quantized and (no_variant_words or "base" in parts)


def root_of(repo: str, links: dict[str, Link]) -> str:
    seen = {repo}
    while (link := links.get(repo)) is not None and link.parent is not None and link.parent not in seen:
        repo = link.parent
        seen.add(repo)
    return repo


def role(snap: ModelSnapshot, link: Link) -> str:
    if link.relation == "quantized" or (snap.config or {}).get("quantization_config") is not None:
        return "quantized"
    if link.parent is None:
        return "base"
    same_maker = link.parent.split("/", 1)[0].lower() == snap.repo.split("/", 1)[0].lower()
    if link.relation in ("adapter", "merge") or not same_maker:
        return "fine-tune"
    return "instruct"


def families(snapshots: Iterable[ModelSnapshot]) -> tuple[dict[str, Family], dict[str, Link]]:
    snaps = list(snapshots)
    links = link_all(snaps)
    out: dict[str, Family] = {}
    for snap in snaps:
        root = root_of(snap.repo, links)
        out.setdefault(root, Family(root)).members.append(snap.repo)
    for family in out.values():
        family.members.sort()
    return out, links
