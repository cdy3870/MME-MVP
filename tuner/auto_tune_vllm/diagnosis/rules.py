"""The rulebook: format and loader (MME, MOD-137).

Rules are data, not code, so they can be read, reviewed and changed without a release.
Each rule has the same parts:

    - id: kv-pressure
      reference: "rows 2, 5, 1"           # vLLM Tuning Reference row(s) it comes from
      when: "preemptions > 0 or kv_cache_max >= 0.9"
      then: change                         # change | freeze | revert | finding
      try:                                 # alternatives
        - setting: gpu_memory_utilization
          action: raise
          steps: 2                         # options or range steps per move (default 1)
          gain: "(new_value - old_value) * gpu_memory_gib * gpu_count * kv_tokens_per_gib / kv_capacity_tokens"
        - setting: kv_cache_dtype
          action: set
          to: fp8
          if: "compute_capability >= 8.9"  # guard: skip the alternative when false
          gain: "1.0"
        - {setting: max_model_len, action: lower, if: "new_value >= longest_request_tokens"}
      expect:                              # what should move, and which way
        - {symptom: preemptions, goes: zero}
        - {symptom: latency_p95_s, goes: down}
      why: "Requests are evicted for lack of KV cache memory."

``then``:

* ``change``: try the first alternative not yet tried from this parent;
* ``freeze``: the settings in ``try`` don't matter under this traffic; fix them at the
  parent's value and stop searching them;
* ``revert``: undo the parent's last change (e.g. answers changed after FP8);
* ``finding``: report it, change nothing (light traffic, throttling: rows 8, 10 and 12
  change the machine, not vLLM).

``action``: ``raise``/``lower`` move ``steps`` options or range steps through the setting's
search space; ``set`` uses ``to``.

``when``, ``if`` and ``gain`` are expressions (conditions.py) over symptoms (symptoms.py)
and facts (facts.py); ``if`` and ``gain`` may also use ``new_value`` and ``old_value``, the
setting's proposed and current values. ``if`` skips an alternative that can't work or would
break requests. ``gain`` predicts the relative improvement (0.25 = 25%) and orders the
proposals across rules: the largest predicted gain goes first; an alternative without one
ranks after those with one, in rulebook order. A guard or gain that needs an unknown value
skips the alternative (guard) or ranks it last (gain).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

import yaml

from . import conditions
from .facts import FACTS
from .symptoms import SYMPTOMS

CANDIDATE_NAMES = ("new_value", "old_value")

DEFAULT_RULEBOOK = Path(__file__).with_name("rulebook.yaml")

OUTCOMES = ("change", "freeze", "revert", "finding")
ACTIONS = ("raise", "lower", "set")
DIRECTIONS = ("up", "down", "zero")


@dataclass(frozen=True)
class Change:
    setting: str
    action: str
    to: Any = None
    steps: int = 1
    if_: str = ""  # guard ("if" in YAML)
    gain: str = ""

    def __post_init__(self) -> None:
        if self.action not in ACTIONS:
            raise ValueError(f"action must be one of {ACTIONS}, got {self.action!r}")
        if self.action == "set" and self.to is None:
            raise ValueError(f"{self.setting}: action 'set' needs 'to'")
        if not isinstance(self.steps, int) or isinstance(self.steps, bool) or self.steps < 1:
            raise ValueError(f"{self.setting}: steps must be a positive integer, got {self.steps!r}")
        for expression in (self.if_, self.gain):
            if expression:
                _check_names(expression, allow_candidate=True)

    @classmethod
    def from_yaml(cls, raw: Any) -> Change:
        if not isinstance(raw, dict):
            raise ValueError(f"each 'try' entry must be a mapping, got {raw!r}")
        unknown = set(raw) - {"setting", "action", "to", "steps", "if", "gain"}
        if unknown:
            raise ValueError(f"unknown keys {sorted(unknown)} in 'try' entry")
        fields = {k: v for k, v in raw.items() if k not in ("if", "gain")}
        return cls(**fields, if_=str(raw.get("if") or ""), gain=str(raw.get("gain") or ""))

    def describe(self) -> str:
        return f"{self.setting} = {self.to!r}" if self.action == "set" else f"{self.action} {self.setting}"


@dataclass(frozen=True)
class Expectation:
    symptom: str
    goes: str

    def __post_init__(self) -> None:
        if self.goes not in DIRECTIONS:
            raise ValueError(f"goes must be one of {DIRECTIONS}, got {self.goes!r}")


@dataclass(frozen=True)
class Rule:
    id: str
    when: str
    then: str
    reference: str = ""
    why: str = ""
    try_: tuple[Change, ...] = ()
    expect: tuple[Expectation, ...] = ()

    def symptoms_used(self) -> list[str]:
        return conditions.names(self.when)

    def settings(self) -> list[str]:
        return [c.setting for c in self.try_]


@dataclass
class Rulebook:
    rules: list[Rule]
    source: str = ""
    version: int = 1

    def __iter__(self):
        return iter(self.rules)

    def get(self, rule_id: str) -> Optional[Rule]:
        return next((r for r in self.rules if r.id == rule_id), None)

    def settings(self) -> set[str]:
        return {s for r in self.rules for s in r.settings()}


_RULE_KEYS = {"id", "when", "then", "reference", "why", "try", "expect"}


def parse_rule(raw: Any, index: int = 0) -> Rule:
    """One rule from its YAML mapping; ValueError says which rule and what is wrong."""
    where = f"rules[{index}]" + (f" ({raw.get('id')})" if isinstance(raw, dict) and raw.get("id") else "")
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: must be a mapping")
    unknown = set(raw) - _RULE_KEYS
    if unknown:
        raise ValueError(f"{where}: unknown keys {sorted(unknown)}")
    for key in ("id", "when", "then"):
        if not raw.get(key):
            raise ValueError(f"{where}: '{key}' is required")
    if raw["then"] not in OUTCOMES:
        raise ValueError(f"{where}: 'then' must be one of {OUTCOMES}, got {raw['then']!r}")
    try:
        _check_names(str(raw["when"]), allow_candidate=False)
        changes = tuple(Change.from_yaml(c) for c in raw.get("try") or [])
        expect = tuple(Expectation(**e) for e in raw.get("expect") or [])
    except (TypeError, ValueError) as e:
        raise ValueError(f"{where}: {e}") from e
    not_symptoms = [e.symptom for e in expect if e.symptom not in SYMPTOMS]
    if not_symptoms:
        raise ValueError(f"{where}: 'expect' must name measured symptoms; unknown: {not_symptoms}")
    if raw["then"] in ("change", "freeze") and not changes:
        raise ValueError(f"{where}: 'then: {raw['then']}' needs at least one entry in 'try'")
    if raw["then"] == "change" and not expect:
        raise ValueError(f"{where}: 'then: change' needs an 'expect' (what should move)")
    return Rule(
        id=str(raw["id"]),
        when=str(raw["when"]),
        then=raw["then"],
        reference=str(raw.get("reference") or ""),
        why=str(raw.get("why") or ""),
        try_=changes,
        expect=expect,
    )


def _check_names(expression: str, allow_candidate: bool) -> None:
    """ValueError when an expression uses a name that is neither a symptom nor a fact."""
    allowed = set(SYMPTOMS) | set(FACTS) | (set(CANDIDATE_NAMES) if allow_candidate else set())
    unknown = [n for n in conditions.names(expression) if n not in allowed]
    if unknown:
        extra = f" (new_value/old_value only in 'if' and 'gain')" if set(unknown) & set(CANDIDATE_NAMES) else ""
        raise ValueError(f"unknown names {unknown} in {expression!r}{extra}; see symptoms.py and facts.py")


def parse_rulebook(raw: Any, source: str = "") -> Rulebook:
    if not isinstance(raw, dict) or not isinstance(raw.get("rules"), list):
        raise ValueError(f"{source or 'rulebook'}: needs a top-level 'rules' list")
    rules = [parse_rule(r, i) for i, r in enumerate(raw["rules"])]
    ids = [r.id for r in rules]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"{source or 'rulebook'}: duplicate rule ids {duplicates}")
    return Rulebook(rules=rules, source=source, version=int(raw.get("version", 1)))


def load_rulebook(path: Optional[str | Path] = None) -> Rulebook:
    """Load a rulebook file (the packaged default when ``path`` is None)."""
    path = Path(path) if path else DEFAULT_RULEBOOK
    with open(path) as f:
        return parse_rulebook(yaml.safe_load(f), source=str(path))


def check_against_space(rulebook: Rulebook, parameters: Iterable[str]) -> list[str]:
    """Settings the rulebook changes that the study's search space doesn't have.

    Not an error: such alternatives are skipped, and the report says so.
    """
    space = set(parameters)
    return sorted(s for s in rulebook.settings() if s not in space)
