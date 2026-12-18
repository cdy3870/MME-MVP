"""Facts: what the rules know before any trial (MME, MOD-137).

Symptoms (symptoms.py) change with every trial; facts are fixed for the study: the model,
the GPUs and the partner's traffic. Rules use both. Facts let a rule

* skip an alternative that can't work or would break requests (``if:`` guards: no FP8 below
  compute capability 8.9, never a context window shorter than the longest request);
* predict how much a change helps before running it (``gain:``), which orders the
  proposals.

They come from a context file written by the main package
(``migration_eval.gpu.sizing.study_context``), so the tuner doesn't depend on it:

    diagnosis:
      context: path/to/context.json   # {"version": 1, "facts": {"gpu_memory_gib": 48, ...}}

Derived facts (``kv_tokens_per_gib``, ``typical_seq_tokens``) are computed here from the
others. A rule that needs a fact the context doesn't have is *unknown*, like an unmeasured
symptom.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

GIB = 1024**3


@dataclass(frozen=True)
class Fact:
    name: str
    unit: str
    description: str


FACTS: dict[str, Fact] = {
    f.name: f
    for f in [
        # GPUs
        Fact("gpu_memory_gib", "GiB", "Memory of one GPU."),
        Fact("gpu_count", "GPUs", "GPUs the model is served on."),
        Fact("compute_capability", "", "CUDA compute capability (8.9 Ada, 9.0 Hopper); FP8 needs 8.9+."),
        # Model
        Fact("kv_bytes_per_token", "bytes", "KV cache per token, every layer, BF16."),
        Fact("weights_gib", "GiB", "Model weights."),
        Fact("model_max_context", "tokens", "The model's longest context."),
        # Traffic, in the target model's tokens
        Fact("longest_request_tokens", "tokens", "Longest prompt plus its output limit."),
        Fact("prompt_tokens_p50", "tokens", "Median prompt."),
        Fact("prompt_tokens_p99", "tokens", "p99 prompt."),
        Fact("output_tokens_p50", "tokens", "Median answer."),
        Fact("output_tokens_limit", "tokens", "Largest requested (or recorded) output."),
        Fact("peak_concurrency", "requests", "Most requests in flight at once, at the logged pace."),
        Fact("prefix_share", "fraction", "Share of prompt blocks a prefix cache would reuse."),
        # Derived
        Fact("kv_tokens_per_gib", "tokens", "KV cache tokens one GiB holds (derived)."),
        Fact("typical_seq_tokens", "tokens", "Median prompt plus median answer (derived)."),
    ]
}

DERIVED = ("kv_tokens_per_gib", "typical_seq_tokens")


def derive(facts: Mapping[str, float]) -> dict[str, float]:
    """The given facts plus the derived ones that can be computed from them."""
    out = dict(facts)
    if out.get("kv_bytes_per_token"):
        out["kv_tokens_per_gib"] = GIB / out["kv_bytes_per_token"]
    if "prompt_tokens_p50" in out and "output_tokens_p50" in out:
        out["typical_seq_tokens"] = out["prompt_tokens_p50"] + out["output_tokens_p50"]
    return out


def parse_context(raw: Any, source: str = "context") -> dict[str, float]:
    """Facts from a context mapping; ValueError on unknown names or non-numbers."""
    if not isinstance(raw, dict) or not isinstance(raw.get("facts"), dict):
        raise ValueError(f"{source}: needs a 'facts' mapping")
    facts: dict[str, float] = {}
    for name, value in raw["facts"].items():
        if name not in FACTS or name in DERIVED:
            raise ValueError(f"{source}: unknown fact {name!r}; known: {sorted(set(FACTS) - set(DERIVED))}")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{source}: fact {name!r} must be a number, got {value!r}")
        facts[name] = float(value)
    return derive(facts)


def load_context(path: Optional[str | Path]) -> dict[str, float]:
    """Facts from a context file; {} without one (every rule that needs a fact is unknown)."""
    if not path:
        return {}
    with open(path) as f:
        return parse_context(json.load(f), source=str(path))
