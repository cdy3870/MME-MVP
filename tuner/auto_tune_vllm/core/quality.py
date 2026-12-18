"""Quality check against the baseline trial's answers (MME, MOD-136).

Not in upstream auto-tuning-vllm; see UPSTREAM.md.

Every trial runs with temperature 0 (greedy decoding), so the same settings give the same
answers. The first baseline trial's answers are the reference. For every later trial,
answers to the same prompts are compared with it:

* **exact match**: the share of prompts whose answer is identical;
* **token agreement**: per prompt, the length of the common prefix (in whitespace-separated
  tokens) over the longer answer's length, averaged. Greedy answers diverge at the first
  differing token and rarely re-converge, so this is how much of the answer survived.

Prompts are paired by content (a hash of the request's prompt or messages), not by request
id: a faster trial gets through more prompts in the same time, so trials answer different
but overlapping sets.

A repeated baseline gives the **noise floor**: how much identical settings agree (batching
changes the arithmetic slightly). A trial fails the check when its token agreement is below
``min(min_agreement, noise_floor - noise_margin)``, so the threshold never rejects
differences that identical settings also show.

Settings that shouldn't change answers (memory budget, batch limits, prefix caching, ...)
should stay near 100%. A trial without answer-changing settings (``answer_changing``: FP8,
speculative decoding) that still diverges past ``expected_min_agreement`` is flagged for a
look, not rejected.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

logger = logging.getLogger(__name__)

QUALITY_CONSTRAINT = "quality"

# Trial parameters whose values can change the model's answers, and the values that don't.
DEFAULT_ANSWER_CHANGING = {
    "quantization": [None, "", "none", "None"],
    "kv_cache_dtype": ["auto", None, ""],
    "dtype": ["auto", "bfloat16", None, ""],
    "spec_enabled": [False, None],
    "speculative_config": [None, "", "disabled"],
}


@dataclass
class QualityConfig:
    """The top-level ``quality`` block of a study config."""

    enabled: bool = False
    min_agreement: float = 0.9  # token agreement below this (or the noise floor) fails
    min_pairs: int = 20  # fewer paired prompts than this: too few to judge, fails
    noise_margin: float = 0.02  # how far below the noise floor still counts as noise
    expected_min_agreement: float = 0.98  # flag (not reject) settings that shouldn't diverge
    max_tokens: Optional[int] = 256  # cap greedy answers so trials stay comparable and short
    # MME (MOD-137): compare only each answer's first N words. Under heavy batching identical
    # settings drift apart after a few dozen tokens (the A6000 smoke run's baselines agreed on
    # 54% over 256 tokens), which hides what FP8 or speculative decoding change. None: all.
    compare_tokens: Optional[int] = None
    answer_changing: dict[str, list[Any]] = field(
        default_factory=lambda: {k: list(v) for k, v in DEFAULT_ANSWER_CHANGING.items()}
    )

    def __post_init__(self) -> None:
        for name in ("min_agreement", "expected_min_agreement"):
            value = getattr(self, name)
            if not 0 < value <= 1:
                raise ValueError(f"quality.{name} must be in (0, 1], got {value!r}")
        if not 0 <= self.noise_margin < 1:
            raise ValueError(f"quality.noise_margin must be in [0, 1), got {self.noise_margin!r}")
        if self.min_pairs < 1:
            raise ValueError("quality.min_pairs must be at least 1")
        if self.max_tokens is not None and self.max_tokens < 1:
            raise ValueError("quality.max_tokens must be positive or null")
        if self.compare_tokens is not None and self.compare_tokens < 1:
            raise ValueError("quality.compare_tokens must be positive or null")

    def changes_answers(self, parameters: Mapping[str, Any]) -> bool:
        """True if the trial uses a setting that can change answers (e.g. FP8)."""
        for name, neutral in self.answer_changing.items():
            if name in parameters and parameters[name] not in neutral:
                return True
        return False


def parse_quality(raw: Any) -> QualityConfig:
    if raw is None:
        return QualityConfig()
    if not isinstance(raw, dict):
        raise TypeError("quality must be a mapping")
    unknown = set(raw) - set(QualityConfig.__dataclass_fields__)
    if unknown:
        raise ValueError(f"quality has unknown keys {sorted(unknown)}")
    return QualityConfig(**raw)


# --- answers -----------------------------------------------------------------------------


def prompt_key(request_args: Any) -> Optional[str]:
    """A stable key for a request's prompt: sha256 of its prompt or messages, else None."""
    if isinstance(request_args, str):
        try:
            request_args = json.loads(request_args)
        except json.JSONDecodeError:
            return None
    if not isinstance(request_args, dict):
        return None
    body = request_args.get("body", request_args)
    if not isinstance(body, dict):
        return None
    content = body.get("messages", body.get("prompt"))
    if content is None:
        return None
    text = json.dumps(content, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def extract_answers(results: Mapping[str, Any]) -> dict[str, str]:
    """Answers by prompt key from a GuideLLM results JSON (successful requests only).

    GuideLLM keeps each request's prompt and output only when ``--metrics`` has no
    ``sample_size``; with the default sampling, most requests have neither. If a prompt was
    sent more than once, the first answer is kept.
    """
    answers: dict[str, str] = {}
    for benchmark in results.get("benchmarks") or []:
        requests = (benchmark.get("requests") or {}).get("successful") or []
        for request in requests:
            output = request.get("output")
            key = prompt_key(request.get("request_args"))
            if key is None or output is None:
                continue
            answers.setdefault(key, output)
    return answers


def load_answers(results_file: Optional[str]) -> Optional[dict[str, str]]:
    """Answers from a results file on disk; None if it is missing or unreadable."""
    if not results_file:
        return None
    path = Path(results_file)
    try:
        return extract_answers(json.loads(path.read_text()))
    except (OSError, json.JSONDecodeError) as e:
        logger.warning("Could not read answers from %s: %s", path, e)
        return None


# --- comparison --------------------------------------------------------------------------


@dataclass
class Agreement:
    pairs: int
    exact_match: Optional[float]
    token_agreement: Optional[float]


def _prefix_agreement(a: str, b: str, limit: Optional[int] = None) -> float:
    ta, tb = a.split()[:limit], b.split()[:limit]
    longest = max(len(ta), len(tb))
    if longest == 0:
        return 1.0
    common = 0
    for x, y in zip(ta, tb):
        if x != y:
            break
        common += 1
    return common / longest


def compare(
    reference: Mapping[str, str], candidate: Mapping[str, str], compare_tokens: Optional[int] = None
) -> Agreement:
    """Agreement on the prompts both answered; on each answer's first ``compare_tokens``
    words when set (exact match too)."""
    shared = [k for k in candidate if k in reference]
    if not shared:
        return Agreement(0, None, None)

    def head(text: str) -> list[str]:
        return text.split()[:compare_tokens]

    if compare_tokens is None:
        exact = sum(reference[k] == candidate[k] for k in shared) / len(shared)
    else:
        exact = sum(head(reference[k]) == head(candidate[k]) for k in shared) / len(shared)
    tokens = sum(_prefix_agreement(reference[k], candidate[k], compare_tokens) for k in shared) / len(shared)
    return Agreement(len(shared), exact, tokens)


def threshold(config: QualityConfig, noise_floor: Optional[float]) -> float:
    """The agreement a trial needs: the configured minimum, lowered to the noise floor."""
    if noise_floor is None:
        return config.min_agreement
    return min(config.min_agreement, max(0.0, noise_floor - config.noise_margin))


def constraint_value(config: QualityConfig, agreement: Agreement, needed: float) -> float:
    """Relative shortfall below the needed agreement (<= 0 passes); 1.0 when unjudgeable."""
    if agreement.pairs < config.min_pairs or agreement.token_agreement is None:
        return 1.0
    return (needed - agreement.token_agreement) / needed


def unexpected_divergence(
    config: QualityConfig, agreement: Agreement, parameters: Mapping[str, Any]
) -> bool:
    """A trial whose settings shouldn't change answers, but did beyond the expected level."""
    return (
        agreement.token_agreement is not None
        and not config.changes_answers(parameters)
        and agreement.token_agreement < config.expected_min_agreement
    )
