"""Constraints on trial results, and failures the search learns from (MME, MOD-136).

Not in upstream auto-tuning-vllm; see UPSTREAM.md.

Upstream checks constraints on *settings* before vLLM starts, and marks a failed trial
``FAIL``. Optuna's samplers skip failed trials, so the search keeps proposing settings next to
ones that ran out of memory. This module adds:

* **Result constraints**: limits on what a trial measured, e.g. "p95 latency at most 2 s".
  They are expressions over the same metric identifiers objectives use (GuideLLM's
  ``<metric>_<percentile>`` and scraped ``vllm_<prometheus_name>_<stat>``), with a ``max``
  and/or ``min``.
* **Failure as a constraint**: a failed trial is reported COMPLETE with stand-in objective
  values and a violated ``trial_failed`` constraint, so it counts as infeasible instead of
  being ignored.

Constraints reach Optuna through ``Trial.set_constraint`` (Optuna >= 5; it replaces the
deprecated ``constraints_func``). A trial is feasible when every constraint value is <= 0.
TPE ranks infeasible trials below feasible ones, and ``study.best_trial`` /
``study.best_trials`` consider only feasible ones.
"""

from __future__ import annotations

import ast
import math
import operator
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional, Sequence

FAILED_CONSTRAINT = "trial_failed"
# Violation reported for a constraint whose metric is missing from a successful trial: a
# trial we can't judge is not one we can call feasible.
MISSING_METRIC_VIOLATION = 1.0

_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _guidellm_identifiers() -> set[str]:
    from .config import ObjectiveConfig

    return set(ObjectiveConfig.valid_metrics_combined)


# Numeric metrics from GPU capture during the benchmark (execution/gpu_capture.py).
GPU_METRIC_NAMES = frozenset(
    {
        "gpu_util_mean",
        "gpu_util_p50",
        "gpu_memory_used_mib_max",
        "gpu_memory_headroom_pct",
        "gpu_power_w_mean",
        "gpu_power_w_p95",
        "gpu_power_headroom_pct",
        "gpu_sm_clock_mhz_mean",
        "gpu_sm_clock_mhz_min",
        "gpu_sm_clock_mhz_max",
        "gpu_temperature_c_max",
        "gpu_throttle_fraction",
    }
)


def is_extra_identifier(name: str) -> bool:
    """A metric beyond GuideLLM's: scraped vLLM (vllm_<name>_<stat>) or GPU capture (gpu_*)."""
    return name in GPU_METRIC_NAMES or is_vllm_identifier(name)


def is_vllm_identifier(name: str) -> bool:
    """True for a valid ``vllm_<prometheus_name>_<stat>`` identifier."""
    from .config import parse_vllm_log_metric_id

    if not name.startswith("vllm_"):
        return False
    try:
        parse_vllm_log_metric_id(name)
    except ValueError:
        return False
    return True


def metric_names(expression: str) -> list[str]:
    """Metric identifiers referenced in ``expression``, first-seen order, validated.

    Raise ValueError on a syntax error, a construct other than numbers, names and
    + - * / ** (unary +/-), or an identifier that is neither a GuideLLM metric nor a
    ``vllm_<name>_<stat>`` metric.
    """
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as e:
        raise ValueError(f"Invalid metric expression {expression!r}: {e}") from e
    guidellm = _guidellm_identifiers()
    found: list[ast.Name] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if node.id not in guidellm and not is_extra_identifier(node.id):
                raise ValueError(
                    f"Unknown metric {node.id!r} in expression {expression!r}: use a "
                    f"GuideLLM metric ({sorted(guidellm)[0]}, ...), "
                    f"vllm_<prometheus_name>_<stat> or a GPU capture metric "
                    f"({', '.join(sorted(GPU_METRIC_NAMES)[:2])}, ...)"
                )
            found.append(node)
        elif not isinstance(
            node,
            (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Load,
             *(_OPERATORS.keys())),
        ):
            raise ValueError(
                f"Unsupported construct {type(node).__name__} in {expression!r}"
            )
        elif isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            raise ValueError(f"Only numbers are allowed as constants in {expression!r}")
    # ast.walk is breadth-first; report names in reading order.
    names: list[str] = []
    for node in sorted(found, key=lambda n: (n.lineno, n.col_offset)):
        if node.id not in names:
            names.append(node.id)
    return names


def evaluate(expression: str, values: Mapping[str, float]) -> float:
    """Evaluate a metric expression; KeyError names a metric missing from ``values``."""

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in values:
                raise KeyError(node.id)
            return float(values[node.id])
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            return _OPERATORS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
            return _OPERATORS[type(node.op)](_eval(node.operand))
        raise ValueError(f"Unsupported construct {type(node).__name__}")

    return _eval(ast.parse(expression, mode="eval"))


def lookup_values(names: Iterable[str], metrics: Mapping[str, Any]) -> dict[str, float]:
    """Values for ``names`` from a trial's detailed metrics, accepting GuideLLM's bare keys.

    GuideLLM results store the median both as ``<metric>_median`` and as the bare
    ``<metric>``; either is accepted. Missing or non-numeric values are left out.
    """
    out: dict[str, float] = {}
    for name in names:
        raw = metrics.get(name)
        if raw is None and name.endswith("_median"):
            raw = metrics.get(name[: -len("_median")])
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if not math.isnan(value):
            out[name] = value
    return out


@dataclass
class ResultConstraint:
    """A limit on a measured result: ``min <= value(metric) <= max``.

    ``metric`` is an expression over metric identifiers. ``name`` defaults to the
    expression and is the key the constraint is stored under in Optuna.
    """

    metric: str
    max: Optional[float] = None
    min: Optional[float] = None
    name: Optional[str] = None

    def __post_init__(self) -> None:
        if self.max is None and self.min is None:
            raise ValueError(f"Result constraint {self.metric!r} needs a max, a min or both")
        if self.max is not None and self.min is not None and self.min > self.max:
            raise ValueError(f"Result constraint {self.metric!r}: min is above max")
        self.metric_names = metric_names(self.metric)
        if self.name is None:
            self.name = self.metric

    def violation(self, metrics: Mapping[str, Any]) -> float:
        """How far the result is outside its limits, relative to the limit; <= 0 is within.

        Relative, so violations of different constraints add up sensibly when TPE ranks
        infeasible trials by their total.
        """
        values = lookup_values(self.metric_names, metrics)
        try:
            value = evaluate(self.metric, values)
        except (KeyError, ZeroDivisionError):
            return MISSING_METRIC_VIOLATION
        worst = -math.inf
        if self.max is not None:
            worst = max(worst, _relative_excess(value, self.max))
        if self.min is not None:
            worst = max(worst, _relative_excess(self.min, value, scale=self.min))
        return worst


def _relative_excess(value: float, limit: float, scale: Optional[float] = None) -> float:
    """(value - limit) scaled by |limit| (or ``scale``); plain difference when that is 0."""
    denominator = abs(limit if scale is None else scale)
    return (value - limit) / denominator if denominator else value - limit


def parse_result_constraints(raw: Any) -> list[ResultConstraint]:
    """Parse ``optimization.result_constraints`` (a list of mappings) from YAML."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise TypeError("optimization.result_constraints must be a list")
    constraints = []
    for index, entry in enumerate(raw):
        if isinstance(entry, ResultConstraint):
            constraints.append(entry)
            continue
        if not isinstance(entry, dict) or "metric" not in entry:
            raise ValueError(
                f"optimization.result_constraints[{index}] must be a mapping with a "
                "'metric' and a 'max' and/or 'min'"
            )
        unknown = set(entry) - {"metric", "max", "min", "name"}
        if unknown:
            raise ValueError(
                f"optimization.result_constraints[{index}] has unknown keys {sorted(unknown)}"
            )
        constraints.append(ResultConstraint(**entry))
    names = [c.name for c in constraints]
    if len(set(names)) != len(names) or FAILED_CONSTRAINT in names:
        raise ValueError(
            "optimization.result_constraints names must be unique and not "
            f"{FAILED_CONSTRAINT!r}"
        )
    return constraints


def constraint_values(
    constraints: Sequence[ResultConstraint],
    metrics: Optional[Mapping[str, Any]],
    success: bool,
) -> dict[str, float]:
    """Every constraint's value for one trial, including ``trial_failed``.

    A failed trial violates ``trial_failed`` and every result constraint (it measured
    nothing), so it is infeasible however the result constraints are set.
    """
    if not success:
        return {FAILED_CONSTRAINT: 1.0, **{c.name: 1.0 for c in constraints}}
    values = {FAILED_CONSTRAINT: 0.0}
    for c in constraints:
        values[c.name] = c.violation(metrics or {})
    return values


def failure_stand_in_values(
    completed_values: Iterable[Sequence[float]], directions: Sequence[str]
) -> list[float]:
    """Objective values to report for a failed trial: the worst seen so far per objective.

    Infeasible trials are ranked by their constraint violation, not by these values, but
    every COMPLETE trial needs finite values (GP-based samplers fit them, and charts plot
    them); the worst observed keeps them in range. 0.0 before anything has completed.
    """
    columns = list(zip(*[v for v in completed_values if v is not None and len(v) == len(directions)]))
    out = []
    for i, direction in enumerate(directions):
        seen = [x for x in (columns[i] if columns else ()) if math.isfinite(x)]
        if not seen:
            out.append(0.0)
        else:
            out.append(min(seen) if direction == "maximize" else max(seen))
    return out


def report_constraints(trial: Any, values: Mapping[str, float]) -> None:
    """Set each constraint on an Optuna trial (before ``study.tell``)."""
    for key, value in values.items():
        trial.set_constraint(key, float(value))
