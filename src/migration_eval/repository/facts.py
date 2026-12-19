"""MR-2: a model variant's facts, read from its files, each with where it came from.

Files over the model card: architecture, parameter count, context length and precision come
from `config.json` and the weight-file metadata (safetensors). The card gives languages and,
in its text, figures that are checked against the files: when the two disagree, the files'
value is kept and the disagreement goes to the curator queue (MR-5) as a `Conflict`.

Every fact is a `Fact`: its value, the source it was read from (URL, the response's content
hash and fetch time, all kept by MR-1's raw store), a confidence, and a verification status:

    "extracted"  read from the files as they are
    "inferred"   worked out, not read: e.g. a quantized copy's parameter count taken from its base
    "conflict"   the files' value, which the card contradicts (see `Conflict`)
    "missing"    the files don't say (value None), e.g. a gated repo's config.json

MR-4 stores these as they are; "verified" and "curated" come later (MR-4's checks, MR-5).
"""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel

from migration_eval.repository.sync import ModelSnapshot

Verification = Literal["extracted", "inferred", "conflict", "missing"]

# Weight dtypes that pack several quantized values per element (AWQ/GPTQ in I32, bitsandbytes
# in U8): the stored element count is not the model's parameter count.
PACKED_DTYPES = {"I32", "U8", "I8", "U4", "I4"}
# RoPE scaling that vLLM doesn't stretch the context window for (the window is already the
# extended one, or the scaling is applied at run time).
UNSCALED_ROPE = {None, "default", "llama3", "longrope", "su", "mrope", "dynamic"}


class Fact(BaseModel):
    value: Any
    source_url: str | None = None
    fetched_at: str | None = None
    content_hash: str | None = None
    confidence: float = 1.0
    verification: Verification = "extracted"
    note: str = ""


class Conflict(BaseModel):
    """The card and the files disagree; the files' value was kept."""

    repo: str
    fact: str
    file_value: Any
    card_value: Any
    card_text: str  # the card's sentence, so a curator sees it in context
    card_source: str | None


class Extracted(BaseModel):
    repo: str
    facts: dict[str, Fact]
    conflicts: list[Conflict] = []


# --- sources --------------------------------------------------------------------------------


def _source(raw: dict[str, Any] | None) -> dict[str, Any]:
    if not raw:
        return {}
    return {"source_url": raw.get("url"), "fetched_at": raw.get("fetched_at"), "content_hash": raw.get("sha256")}


def _sources(snap: ModelSnapshot) -> dict[str, dict[str, Any]]:
    files = {path: _source(ref.raw) for path, ref in snap.files.items() if ref.status == "fetched"}
    info = _source(snap.info_raw)
    return {"config": files.get("config.json") or info, "card": files.get("README.md") or {}, "info": info}


def text_config(config: dict[str, Any] | None) -> dict[str, Any]:
    """The language model's config: nested under `text_config` for multimodal models."""
    config = config or {}
    nested = config.get("text_config")
    return {**config, **nested} if isinstance(nested, dict) else config


# --- single facts ---------------------------------------------------------------------------


def context_length(config: dict[str, Any]) -> tuple[int | None, str]:
    """The context window vLLM would use, and how it was worked out."""
    window = config.get("max_position_embeddings")
    if not isinstance(window, int):
        return None, "no max_position_embeddings"
    rope = config.get("rope_scaling")
    if not isinstance(rope, dict):
        return window, "max_position_embeddings"
    kind = rope.get("rope_type") or rope.get("type")
    factor = rope.get("factor")
    if kind in UNSCALED_ROPE or not isinstance(factor, (int, float)):
        return window, f"max_position_embeddings ({kind} RoPE scaling leaves it as is)"
    if kind == "yarn":
        original = rope.get("original_max_position_embeddings") or window
        return int(original * factor), f"YaRN: original_max_position_embeddings {original} x factor {factor:g}"
    return int(window * factor), f"{kind} RoPE scaling: max_position_embeddings {window} x factor {factor:g}"


def shape(config: dict[str, Any]) -> dict[str, int | None]:
    """The transformer's shape, which sizes the KV cache: layers, attention and KV heads, head
    size. KV heads default to the attention heads (no grouped-query attention); the head size
    to hidden_size / attention heads when the config doesn't give it."""

    def number(key: str) -> int | None:
        value = config.get(key)
        return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None

    heads = number("num_attention_heads")
    head_dim = number("head_dim")
    if head_dim is None and heads and number("hidden_size"):
        head_dim = number("hidden_size") // heads
    return {
        "layers": number("num_hidden_layers"),
        "attention_heads": heads,
        "kv_heads": number("num_key_value_heads") or heads,
        "head_dim": head_dim,
    }


def precision(config: dict[str, Any], dtypes: dict[str, int]) -> tuple[str | None, str | None]:
    """(precision, quantization method): "bf16", "fp8", "awq-int4", "bnb-4bit", ..."""
    qc = config.get("quantization_config")
    if isinstance(qc, dict):
        method = str(qc.get("quant_method") or "unknown")
        bits = qc.get("bits") or qc.get("w_bit")
        if method == "compressed-tensors":
            group = next(iter((qc.get("config_groups") or {}).values()), {})
            weights = group.get("weights") or {}
            bits, kind = weights.get("num_bits"), weights.get("type")
            if kind == "float" and bits == 8:
                return "fp8", method
            return (f"int{bits}" if bits else "compressed-tensors"), method
        if method == "fp8":
            return "fp8", method
        if method == "bitsandbytes":
            return ("bnb-4bit" if qc.get("load_in_4bit") or qc.get("_load_in_4bit") else "bnb-8bit"), method
        return (f"{method}-int{bits}" if bits else method), method
    dtype = str(config.get("torch_dtype") or config.get("dtype") or "")
    named = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}.get(dtype)
    if named:
        return named, None
    if any(d.startswith("F8") for d in dtypes):
        return "fp8", None
    largest = max(dtypes, key=dtypes.get) if dtypes else None
    return (largest.lower() if largest else None), None


def chat_template(hub_config: dict[str, Any] | None) -> str | None:
    tokenizer = (hub_config or {}).get("tokenizer_config") or {}
    template = tokenizer.get("chat_template")
    if isinstance(template, list):  # named templates: [{"name": "default", "template": ...}, ...]
        template = "\n".join(str(t.get("template", "")) for t in template if isinstance(t, dict))
    return template if isinstance(template, str) and template else None


def supports_tools(template: str | None) -> bool | None:
    """Whether the chat template renders a `tools` list; None without a template."""
    if template is None:
        return None
    return bool(re.search(r"\btools\b", template))


def languages(card_data: dict[str, Any]) -> list[str]:
    lang = card_data.get("language")
    if isinstance(lang, str):
        return [lang]
    return [str(x) for x in lang] if isinstance(lang, list) else []


# --- the card's own figures -----------------------------------------------------------------

_PARAMS = re.compile(r"(?:Number of Parameters|Parameters)\s*[:|]\s*([0-9]+(?:\.[0-9]+)?)\s*([BM])\b", re.I)
_CONTEXT = re.compile(r"Context Length\s*[:|]\s*([0-9][0-9,]*)", re.I)


def card_figures(card: str) -> dict[str, tuple[float, str]]:
    """Figures the card states: {"parameters": (8.2e9, line), "context_length": (32768, line)}."""
    body = card.split("\n---", 1)[-1] if card.startswith("---") else card  # skip the YAML front matter
    out: dict[str, tuple[float, str]] = {}
    for line in body.splitlines():
        if "parameters" not in out and (m := _PARAMS.search(line)):
            out["parameters"] = (float(round(float(m.group(1)) * (1e9 if m.group(2).upper() == "B" else 1e6))), line.strip())
        if "context_length" not in out and (m := _CONTEXT.search(line)):
            out["context_length"] = (float(m.group(1).replace(",", "")), line.strip())
    return out


# --- a variant ------------------------------------------------------------------------------


def extract(snap: ModelSnapshot, card: str | None = None) -> Extracted:
    """Every fact of one variant from its snapshot (and its model card text, when fetched)."""
    src = _sources(snap)
    from_file = snap.config_from == "file"
    config = text_config(snap.config)
    facts: dict[str, Fact] = {}
    conflicts: list[Conflict] = []
    config_confidence = 1.0 if from_file else 0.9

    arch = (config.get("architectures") or [None])[0]
    facts["architecture"] = Fact(value=arch, **src["config"], confidence=config_confidence if arch else 0, verification="extracted" if arch else "missing")
    facts["model_type"] = Fact(value=config.get("model_type"), **src["config"], confidence=config_confidence)

    window, how = context_length(config) if from_file else (None, "config.json not readable (gated)")
    facts["context_length"] = Fact(value=window, **src["config"], verification="extracted" if window else "missing", confidence=1.0 if window else 0, note=how)

    for name, value in shape(config if from_file else {}).items():  # MR-8: what sizing needs
        facts[name] = Fact(value=value, **src["config"], verification="extracted" if value else "missing",
                           confidence=1.0 if value else 0, note="" if value else "config.json not readable (gated)" if not from_file else "not in config.json")  # fmt: skip

    label, method = precision(config if from_file else (snap.hub_config or {}), snap.parameters_by_dtype)
    facts["precision"] = Fact(value=label, **src["config"], note=f"quantization: {method}" if method else "", confidence=config_confidence if label else 0, verification="extracted" if label else "missing")
    facts["quantization"] = Fact(value=method, **src["config"], confidence=config_confidence)

    packed = method is not None and bool(PACKED_DTYPES & set(snap.parameters_by_dtype))
    if snap.parameters is None:
        facts["parameters"] = Fact(value=None, **src["info"], verification="missing", confidence=0, note="no safetensors metadata")
    elif packed:
        facts["parameters"] = Fact(value=None, **src["info"], verification="missing", confidence=0,
                                   note=f"packed {method} weights ({', '.join(sorted(PACKED_DTYPES & set(snap.parameters_by_dtype)))}): taken from the base model")  # fmt: skip
    else:
        facts["parameters"] = Fact(value=snap.parameters, **src["info"], note="safetensors weight metadata")
    facts["weights_bytes"] = Fact(value=snap.weights_bytes, **src["info"])

    template = chat_template(snap.hub_config)
    tools = supports_tools(template)
    facts["tool_support"] = Fact(value=tools, **src["info"], verification="missing" if tools is None else "extracted",
                                 confidence=0 if tools is None else 0.9, note="chat template renders `tools`" if tools else ("no chat template" if tools is None else "chat template has no tools"))  # fmt: skip
    facts["languages"] = Fact(value=languages(snap.card_data), **src["info"], confidence=0.8, note="model card metadata")

    card_license = snap.card_data.get("license")
    facts["license"] = Fact(value=snap.license, **src["info"])
    if card_license and snap.license and str(card_license) != snap.license:
        facts["license"].verification = "conflict"
        conflicts.append(Conflict(repo=snap.repo, fact="license", file_value=snap.license, card_value=card_license,
                                  card_text=f"license: {card_license}", card_source=src["card"].get("source_url")))  # fmt: skip
    facts["gated"] = Fact(value=snap.gated, **src["info"])

    if card:
        for name, (card_value, line) in card_figures(card).items():
            fact = facts[name]
            if fact.value is None:
                continue
            tolerance = 0.1 if name == "parameters" else 0  # cards round parameter counts
            if abs(card_value - fact.value) > tolerance * fact.value:
                fact.verification, fact.note = "conflict", (fact.note + "; " if fact.note else "") + f"the card says {card_value:g}"
                conflicts.append(Conflict(repo=snap.repo, fact=name, file_value=fact.value, card_value=card_value,
                                          card_text=line, card_source=src["card"].get("source_url")))  # fmt: skip
    return Extracted(repo=snap.repo, facts=facts, conflicts=conflicts)


def read_card(snap: ModelSnapshot, read_raw) -> str | None:
    """The model card's text from the raw store (`read_raw(sha256) -> bytes`), if fetched."""
    ref = snap.files.get("README.md")
    if ref is None or ref.status != "fetched" or not ref.raw:
        return None
    try:
        return read_raw(ref.raw["sha256"]).decode("utf-8", errors="replace")
    except OSError:
        return None


def to_json(extracted: Extracted) -> str:
    return json.dumps(extracted.model_dump(), indent=2, default=str)
