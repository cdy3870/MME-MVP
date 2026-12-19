"""The tuning report: one self-contained JSON for the UI (MME, MOD-139). Not in upstream; see
UPSTREAM.md.

``tuning_report.json`` is written next to results.json. It has everything the report screen
shows, so the screen needs nothing else (not the study database, not the config):

* ``study``: the model, objective, result limits, benchmark and GPU;
* ``today`` and ``costs``: the incumbent and the estimated monthly costs, from the study's
  context file (``migration-eval gpu size``);
* ``rows``: baseline, starting points and best found, with their measurements and gains;
* ``recommendation``: the settings to run, each with where it came from (a kept rule change,
  the search, or the static sizing's reason), and the `vllm serve` flags;
* ``confirmation``: reruns and real-or-noise gains;
* ``quality``: the noise floor and each row's agreement;
* ``decision_trail``, ``rule_scorecard``, ``findings``, ``frozen``: the rule phase;
* ``points`` and ``front``: every trial, for the throughput / latency chart.

``schema_version`` is "tuning-v0": the frontend checks it (frontend/src/live/tuning-types.ts).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import optuna

from . import results_table as rt
from .decision_trail import load_context, scorecard, trail

SCHEMA_VERSION = "tuning-v0"

# Search-space names that are vLLM flags, in the order people read them.
FLAGS: dict[str, str] = {
    "max_model_len": "--max-model-len",
    "max_num_seqs": "--max-num-seqs",
    "gpu_memory_utilization": "--gpu-memory-utilization",
    "max_num_batched_tokens": "--max-num-batched-tokens",
    "tensor_parallel_size": "--tensor-parallel-size",
    "dtype": "--dtype",
    "kv_cache_dtype": "--kv-cache-dtype",
    "quantization": "--quantization",
    "enable_prefix_caching": "--enable-prefix-caching",
    "enable_chunked_prefill": "--enable-chunked-prefill",
    "enforce_eager": "--enforce-eager",
    "attention_backend": "--attention-backend",
}


def _flag(name: str, value: Any) -> Optional[str]:
    """`--flag value` for a setting; None when it is left to vLLM's default (None)."""
    flag = FLAGS.get(name, "--" + name.replace("_", "-"))
    if value is None:
        return None
    if isinstance(value, bool):
        return flag if value else flag.replace("--", "--no-", 1)
    return f"{flag} {value}"


def _study_section(study: optuna.Study, config: Any, context: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"name": study.study_name, "direction": study.directions[0].name.lower()}
    if config is None:
        return out
    bench = getattr(config, "benchmark", None)
    opt = getattr(config, "optimization", None)
    objectives = getattr(opt, "objectives", None) or []
    sizing = context.get("sizing") or {}
    out.update({
        "model": getattr(bench, "model", None),
        "objective": objectives[0].metric if objectives else None,
        "limits": [
            {"name": c.name, "metric": c.metric, "max": c.max, "min": c.min}
            for c in (getattr(opt, "result_constraints", None) or [])
        ],
        "benchmark": {
            "type": getattr(bench, "benchmark_type", None),
            "replay_speed": getattr(bench, "replay_speed", None) if getattr(bench, "benchmark_type", None) == "replay" else None,
            "max_seconds": getattr(bench, "max_seconds", None),
        },
        "gpu": f"{sizing['count']} x {sizing['gpu']}" if sizing.get("gpu") else None,
    })  # fmt: skip
    return out


def _recommendation(
    rows: list[rt.Row], trail_rows: list, context: dict[str, Any], params_by_trial: dict[int, dict[str, Any]]
) -> Optional[dict[str, Any]]:
    """The settings to run: the best found, else the best feasible starting point; each setting
    with where it came from."""
    by_label = {r.label: r for r in rows}
    best = by_label.get("best found") or next(
        (r for r in rows if r.feasible and r.label not in ("baseline",) and not r.label.startswith("baseline")), None
    )
    if best is None:
        return None
    start = next((r for r in rows if r.label not in ("baseline", "best found", "current") and not r.label.startswith("baseline")), None)
    # The partner's settings today, when the plan had their GPU report (a "current" starting point).
    current = by_label.get("current")
    reasons = (context.get("sizing") or {}).get("reasons") or {}
    kept = [t for t in trail_rows if t.kept]
    settings = []
    for name in sorted(best.params, key=lambda n: list(FLAGS).index(n) if n in FLAGS else len(FLAGS)):
        if name.startswith("spec_"):
            continue
        value = best.params[name]
        started = start.params.get(name) if start is not None else None
        # Credit a kept rule change only when that rule trial set this very value.
        rule = next(
            (t for t in reversed(kept)
             if (t.change.endswith(f" {name}") or t.change.startswith(f"{name} ="))
             and params_by_trial.get(t.trial, {}).get(name) == value),
            None,
        )  # fmt: skip
        if start is not None and value == started:
            source, why = "starting point", reasons.get(name) or f"kept from the {start.label} starting point"
        elif rule is not None:
            source, why = "rule", f"{rule.rule}: {rule.change} (trial {rule.trial}), kept because it measurably helped"
        else:
            source, why = "search", "chosen by the search among the settings the rules left open"
        settings.append({
            "name": name, "value": value, "flag": _flag(name, value), "started": started,
            "changed": start is not None and value != started, "source": source, "why": why,
            "current": current.params.get(name) if current is not None else None,
        })  # fmt: skip
    return {
        "label": best.label,
        "trial": best.trial,
        "from": start.label if start is not None else None,
        "has_current": current is not None,
        "settings": settings,
        "flags": [s["flag"] for s in settings if s["flag"]],
    }


def build(study: optuna.Study, config: Any = None, context: Optional[dict[str, Any]] = None, notes: Optional[list[str]] = None) -> dict[str, Any]:
    """The tuning report document (module docstring)."""
    from .html_report import pareto_front, trial_points

    context = context if context is not None else load_context(config)
    rows = rt.build_rows(study)
    trail_rows = trail(study)
    points = trial_points(study)
    sizing = context.get("sizing") or {}
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "study": _study_section(study, config, context),
        "today": context.get("incumbent"),
        "costs": {
            "self_hosted_monthly": sizing.get("monthly_cost"),
            "today_monthly": sizing.get("incumbent_monthly_cost"),
            "gpu": sizing.get("gpu"),
            "gpu_count": sizing.get("count"),
        } if sizing else None,
        "counts": rt.counts(study),
        "quality": {"noise_floor": study.user_attrs.get("quality_noise_floor")},
        "rows": [
            {"label": r.label, "trial": r.trial, "feasible": r.feasible, "values": r.values,
             "gains_pct": r.gains, "params": r.params, "note": r.note}
            for r in rows
        ],  # fmt: skip
        "recommendation": _recommendation(rows, trail_rows, context, {p["num"]: p["params"] for p in points}),
        "confirmation": rt.confirmation_summary(study),
        "decision_trail": [r.__dict__ for r in trail_rows],
        "rule_scorecard": scorecard(trail_rows),
        "findings": study.user_attrs.get("diagnosis_findings") or [],
        "frozen": study.user_attrs.get("diagnosis_frozen") or {},
        "points": [{k: v for k, v in p.items() if k != "params"} | {"params": p["params"]} for p in points],
        "front": pareto_front(points),
        "notes": list(notes or []),
    }


def write(study: optuna.Study, out_dir: Path, config: Any = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "tuning_report.json"
    path.write_text(json.dumps(build(study, config), indent=2, default=str))
    return path
