"""MR-1: inclusion rules: which Hugging Face models the repository takes in.

The rules live in `catalog/repository_rules.yaml` (see the comments there). `decide` gives every
model a `Decision` with its reasons, so excluded models stay explainable. It runs in two steps,
because the parameter count needs a second API call:

* `decide(listing)`: from the Hub's model list alone: task, license, maker or popularity;
* `decide(listing, parameters)`: the same plus the size cap, once the weight-file metadata is in.

A maker's model is taken in whatever its popularity; anyone else's (community fine-tunes) only
when it passes the popularity threshold (downloads OR likes).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from migration_eval.capture.file_checks import FileRejected

DEFAULT_RULES_PATH = Path("catalog/repository_rules.yaml")


class Popularity(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_downloads: int = Field(ge=0)
    min_likes: int = Field(ge=0)


class InclusionRules(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pipeline_tags: list[str] = Field(min_length=1)
    max_parameters_b: float = Field(gt=0)
    require_safetensors: bool = True
    blocked_licenses: list[str] = []
    makers: list[str] = []
    popularity: Popularity
    popular_scan: int = Field(ge=0)

    def is_maker(self, repo: str) -> bool:
        author = repo.split("/", 1)[0].lower()
        return author in {m.lower() for m in self.makers}


def load_rules(path: Path = DEFAULT_RULES_PATH) -> InclusionRules:
    """Read and validate the rules. Raise FileRejected with what is wrong."""
    try:
        return InclusionRules.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except OSError as e:
        raise FileRejected(f"{path}: cannot be read ({e.strerror}).") from None
    except (yaml.YAMLError, ValidationError) as e:
        raise FileRejected(f"{path}: not valid inclusion rules: {e}") from None


def license_of(listing: Mapping[str, Any]) -> str | None:
    """The license the Hub lists for a model (its `license:<id>` tag), or None."""
    for tag in listing.get("tags") or []:
        if isinstance(tag, str) and tag.startswith("license:"):
            return tag.removeprefix("license:")
    return None


@dataclass
class Decision:
    repo: str
    included: bool
    reasons: list[str] = field(default_factory=list)  # why excluded; or why taken in
    needs_size: bool = False  # passed everything the list shows; the size cap is still to check

    def to_json(self) -> dict[str, Any]:
        return {"repo": self.repo, "included": self.included, "reasons": self.reasons}


CAUSAL_LM_SUFFIX = "ForCausalLM"


def decide(
    rules: InclusionRules,
    listing: Mapping[str, Any],
    parameters: int | None = None,
    has_size: bool = False,
    architectures: list[str] | None = None,
) -> Decision:
    """The decision for one model. `listing` is its entry in the Hub's model list (or its full
    info); `parameters` is the weight files' total (safetensors), and `has_size` says whether
    the details have been looked up at all (False: decide on the list alone).

    A model with no task on the Hub (common on older popular repos, e.g. Mistral-7B-Instruct-
    v0.3) passes the list stage; with its details, it is text generation when its config's
    architecture is a causal language model (`...ForCausalLM`)."""
    repo = str(listing.get("id") or listing.get("modelId") or "")
    excluded: list[str] = []

    task = listing.get("pipeline_tag")
    if task is None and "text-generation" in rules.pipeline_tags:
        if has_size and not any(str(a).endswith(CAUSAL_LM_SUFFIX) for a in architectures or []):
            excluded.append(f"no task on the Hub, and its architecture ({', '.join(architectures or []) or 'unknown'}) isn't a causal language model")
    elif task not in rules.pipeline_tags:
        excluded.append(f"task is {task}, not {' or '.join(rules.pipeline_tags)}")

    license_id = license_of(listing)
    if license_id is not None and license_id in rules.blocked_licenses:
        excluded.append(f"license {license_id} is blocked")

    downloads = int(listing.get("downloads") or 0)
    likes = int(listing.get("likes") or 0)
    maker = rules.is_maker(repo)
    popular = downloads >= rules.popularity.min_downloads or likes >= rules.popularity.min_likes
    if not maker and not popular:
        excluded.append(
            f"not from an allow-listed maker and below the popularity threshold "
            f"({downloads:,} downloads < {rules.popularity.min_downloads:,}, {likes:,} likes < {rules.popularity.min_likes:,})"
        )

    if has_size and not excluded:
        if parameters is None:
            if rules.require_safetensors:
                excluded.append("no parameter count: no safetensors weight metadata (GGUF-only or older formats)")
        elif parameters / 1e9 > rules.max_parameters_b:
            excluded.append(f"{parameters / 1e9:.1f}B parameters, over the {rules.max_parameters_b:g}B cap")

    if excluded:
        return Decision(repo, False, excluded)
    why = [f"maker {repo.split('/', 1)[0]} is allow-listed"] if maker else [f"popular: {downloads:,} downloads, {likes:,} likes"]
    if not has_size:
        return Decision(repo, True, why, needs_size=True)
    if parameters is not None:
        why.append(f"{parameters / 1e9:.1f}B parameters")
    return Decision(repo, True, why)
