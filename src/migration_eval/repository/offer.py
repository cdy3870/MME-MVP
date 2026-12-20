"""MR-8: the synced variants a self-hosting plan may pick, and why the others aren't offered.

A plan picks a variant, not a model: the bf16, FP8 and AWQ copies of one model differ in
weight size, so they size differently (bytes per parameter from the variant's precision).

A variant is offered only when (a minimal stand-in for MR-3's eligibility):

* every fact sizing needs is there: parameters, context length, layers, KV heads, head size,
  and a precision whose bytes per parameter we know (a gated repo synced without a token has
  no config.json, so it waits for one);
* its license is known and not blocked (`blocked_licenses` in repository_rules.yaml);
* its architecture is in catalog/vllm_architectures.yaml (MR-3 will read the installed vLLM).

The others are kept as `Withheld` with their reasons, so the list can be explained.

`RepositoryModels` answers the same questions as `gpu.open_models.OpenModels` (the
hand-written list), so the server can use either: `models`, and `find(name)` by repo id or by
a provider's name for the model (a migration-eval candidate such as `together/Qwen/Qwen3-8B`).
A quantized copy also answers to its parent's name: a run's verdict on the model applies to it.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml
from pydantic import BaseModel, ValidationError

from migration_eval.capture.file_checks import FileRejected
from migration_eval.gpu.sizing import ModelFacts
from migration_eval.repository.extract import ModelEntry
from migration_eval.repository.rules import InclusionRules

DEFAULT_ARCHITECTURES_PATH = Path("catalog/vllm_architectures.yaml")
BYTES_PER_PARAMETER = {"fp32": 4.0, "bf16": 2.0, "fp16": 2.0, "fp8": 1.0, "bnb-8bit": 1.0, "bnb-4bit": 0.5}
SIZING_FACTS = ("parameters", "context_length", "layers", "kv_heads", "head_dim")


def _key(name: str) -> str:
    return name.rsplit("/", 1)[-1].lower()


def bytes_per_parameter(precision: str | None) -> float | None:
    """2 for bf16, 1 for fp8, 0.5 for int4 (awq-int4, gptq-int4, ...); None when unknown."""
    if not precision:
        return None
    if precision in BYTES_PER_PARAMETER:
        return BYTES_PER_PARAMETER[precision]
    bits = re.search(r"int(\d+)$", precision)
    return int(bits.group(1)) / 8 if bits else None


class OfferedModel(BaseModel):
    model: str  # the variant's repo: what vLLM serves
    family: str  # the model it belongs to (its root repo)
    name: str  # the model's display name
    role: str  # base, instruct, quantized, fine-tune
    parent: str | None
    precision: str
    bytes_per_parameter: float
    license: str
    gated: bool | str
    architecture: str
    parameters_b: float
    max_context: int
    layers: int
    kv_heads: int
    head_dim: int
    tool_support: bool | None

    def facts(self) -> ModelFacts:
        return ModelFacts(
            name=self.model, parameters_b=self.parameters_b, bytes_per_parameter=self.bytes_per_parameter,
            layers=self.layers, kv_heads=self.kv_heads, head_dim=self.head_dim, max_context=self.max_context,
        )  # fmt: skip

    def names(self) -> set[str]:
        """What it answers to: its repo, and for a quantized copy its parent's."""
        names = {_key(self.model)}
        if self.role == "quantized" and self.parent:
            names.add(_key(self.parent))
        return names


class Withheld(BaseModel):
    model: str
    family: str
    reasons: list[str]


class RepositoryModels(BaseModel):
    models: list[OfferedModel]
    withheld: list[Withheld] = []

    def find(self, name: str) -> OfferedModel | None:
        """The variant `name` is: its exact repo id first, then by name (repo or parent)."""
        exact = next((m for m in self.models if m.model.lower() == name.lower()), None)
        if exact is not None:
            return exact
        key = _key(name)
        return next((m for m in self.models if _key(m.model) == key), None) or next((m for m in self.models if key in m.names()), None)


def load_architectures(path: Path = DEFAULT_ARCHITECTURES_PATH) -> set[str]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        architectures = data["architectures"]
        if not isinstance(architectures, list) or not all(isinstance(a, str) for a in architectures):
            raise ValueError("architectures must be a list of names")
        return set(architectures)
    except OSError as e:
        raise FileRejected(f"{path}: cannot be read ({e.strerror}).") from None
    except (yaml.YAMLError, KeyError, TypeError, ValueError) as e:
        raise FileRejected(f"{path}: not a list of vLLM architectures: {e}") from None


def offer(entries: list[ModelEntry], rules: InclusionRules, architectures: set[str]) -> RepositoryModels:
    offered: list[OfferedModel] = []
    withheld: list[Withheld] = []
    for entry in entries:
        for v in entry.variants:
            f = {name: fact.value for name, fact in v.facts.items()}
            reasons = [f"no {name.replace('_', ' ')}" + (f" ({v.facts[name].note})" if v.facts.get(name) and v.facts[name].note else "")
                       for name in SIZING_FACTS if f.get(name) is None]  # fmt: skip
            size = bytes_per_parameter(f.get("precision"))
            if size is None:
                reasons.append(f"precision {f.get('precision') or 'unknown'}: bytes per parameter unknown")
            license_id = f.get("license")
            if not license_id:
                reasons.append("license unknown")
            elif license_id in rules.blocked_licenses:
                reasons.append(f"license {license_id} is blocked")
            arch = f.get("architecture")
            if arch not in architectures:
                reasons.append(f"architecture {arch or 'unknown'} isn't in catalog/vllm_architectures.yaml (vLLM support unchecked)")
            if reasons:
                withheld.append(Withheld(model=v.repo, family=entry.id, reasons=reasons))
                continue
            offered.append(OfferedModel(
                model=v.repo, family=entry.id, name=entry.name, role=v.role, parent=v.parent,
                precision=f["precision"], bytes_per_parameter=size, license=license_id, gated=f.get("gated", False),
                architecture=arch, parameters_b=round(f["parameters"] / 1e9, 2), max_context=f["context_length"],
                layers=f["layers"], kv_heads=f["kv_heads"], head_dim=f["head_dim"], tool_support=f.get("tool_support"),
            ))  # fmt: skip
    offered.sort(key=lambda m: (m.name.lower(), ["base", "instruct", "quantized", "fine-tune"].index(m.role), m.model))
    return RepositoryModels(models=offered, withheld=withheld)


def load_entries(data_dir: Path) -> list[ModelEntry]:
    folder = Path(data_dir) / "models"
    if not folder.exists():
        return []
    entries = []
    for path in sorted(folder.glob("*.json")):
        try:
            entries.append(ModelEntry.model_validate_json(path.read_text()))
        except (OSError, ValidationError):
            continue  # a half-written or older file: skipped, not fatal
    return entries
