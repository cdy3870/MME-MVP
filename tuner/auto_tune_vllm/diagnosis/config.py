"""The study's ``diagnosis`` block (MME, MOD-137).

    diagnosis:
      enabled: true
      rulebook: path/to/rulebook.yaml   # optional; default: the packaged rulebook.yaml
      context: path/to/context.json     # optional; facts about the model, GPUs and traffic
                                        # (migration_eval.gpu.sizing.study_context)
      max_rule_trials: 15               # budget for rule-driven trials (ticket decision 1)
      then_search: true                 # hand the rest of n_trials to Optuna's sampler
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from .facts import load_context
from .rules import Rulebook, load_rulebook


@dataclass
class DiagnosisConfig:
    enabled: bool = False
    rulebook: Optional[str] = None
    context: Optional[str] = None
    max_rule_trials: int = 15
    then_search: bool = True
    loaded: Optional[Rulebook] = field(default=None, repr=False, compare=False)
    facts: dict = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.max_rule_trials, int) or self.max_rule_trials < 0:
            raise ValueError(
                f"diagnosis.max_rule_trials must be a non-negative integer, got {self.max_rule_trials!r}"
            )


def parse_diagnosis(raw: Any) -> DiagnosisConfig:
    """Parse the block; when enabled, load the rulebook now so mistakes fail before any run."""
    if raw is None:
        return DiagnosisConfig()
    allowed = {"enabled", "rulebook", "context", "max_rule_trials", "then_search"}
    if not isinstance(raw, dict) or set(raw) - allowed:
        raise ValueError(f"diagnosis must be a mapping with keys {sorted(allowed)}")
    config = DiagnosisConfig(**raw)
    if config.enabled:
        config.loaded = load_rulebook(config.rulebook)
        config.facts = load_context(config.context)
    return config
