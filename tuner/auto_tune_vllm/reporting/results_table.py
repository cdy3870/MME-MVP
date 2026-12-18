"""The MOD-136 results table: baseline, starting points and the best settings found.

Not in upstream auto-tuning-vllm; see UPSTREAM.md.

Built from the Optuna study alone (every trial keeps its metrics as the ``metrics`` user
attribute), so it works on a finished or resumed study:

    python -m auto_tune_vllm.reporting.results_table --config study.yaml [--out DIR]

writes ``results.md`` and ``results.json`` next to the study database (or into ``--out``).

Rows: every baseline run, every starting point (e.g. GPU-15's settings), the best feasible
trial, and the trial counts. Each row: TTFT, inter-token latency (GuideLLM's TPOT), p95 and
p99 latency, throughput, KV cache use, preemptions, prefix cache hit rate, GPU utilization,
requests the server refused, agreement with the baseline, startup time, and the settings.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import optuna
from optuna.trial import FrozenTrial, TrialState

from ..core.confirmation import is_search_trial

# (key, header, how to get it from a trial, format)
COLUMNS: list[tuple[str, str, str, str]] = [
    ("ttft_p50_ms", "TTFT p50 (ms)", "metrics:time_to_first_token_ms_median", "{:.0f}"),
    ("ttft_p95_ms", "TTFT p95 (ms)", "metrics:time_to_first_token_ms_p95", "{:.0f}"),
    ("itl_p50_ms", "ITL p50 (ms)", "metrics:inter_token_latency_ms_median", "{:.1f}"),
    ("latency_p95_s", "latency p95 (s)", "metrics:request_latency_p95", "{:.2f}"),
    ("latency_p99_s", "latency p99 (s)", "metrics:request_latency_p99", "{:.2f}"),
    ("output_tok_per_s", "out tok/s", "metrics:output_tokens_per_second_mean", "{:.0f}"),
    ("requests_per_s", "req/s", "metrics:requests_per_second_mean", "{:.2f}"),
    ("kv_cache_max", "KV cache max", "metrics:vllm_kv_cache_usage_perc_max", "pct"),
    ("preemptions", "preemptions", "metrics:vllm_num_preemptions_total_max", "{:.0f}"),
    ("prefix_hit_rate", "prefix hits", "derived:prefix_hit_rate", "pct"),
    ("gpu_util_mean", "GPU util", "metrics:gpu_util_mean", "{:.0f}%"),
    ("requests_refused", "refused", "metrics:requests_errored", "{:.0f}"),
    ("agreement", "agreement", "attr:quality_token_agreement", "pct"),
    ("startup_s", "startup (s)", "attr:vllm_startup_duration_seconds", "{:.0f}"),
]


@dataclass
class Row:
    label: str
    trial: int
    feasible: bool
    values: dict[str, Optional[float]]
    params: dict[str, Any]
    note: str = ""
    gains: dict[str, Optional[float]] = field(default_factory=dict)


def _value(trial: FrozenTrial, source: str) -> Optional[float]:
    kind, _, name = source.partition(":")
    metrics = trial.user_attrs.get("metrics") or {}
    if kind == "metrics":
        raw = metrics.get(name)
    elif kind == "attr":
        raw = trial.user_attrs.get(name)
    elif name == "prefix_hit_rate":
        hits = metrics.get("vllm_prefix_cache_hits_total_max")
        queries = metrics.get("vllm_prefix_cache_queries_total_max")
        raw = hits / queries if hits is not None and queries else None
    else:
        raw = None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _feasible(trial: FrozenTrial) -> bool:
    return trial.state == TrialState.COMPLETE and all(v <= 0 for v in trial.constraints.values())


def _row(trial: FrozenTrial, label: str, note: str = "") -> Row:
    reasons = []
    if trial.user_attrs.get("failure_reason"):
        reasons.append(f"failed: {trial.user_attrs['failure_reason'][:80]}")
    broken = [k for k, v in trial.constraints.items() if v > 0 and k != "trial_failed"]
    if broken and not trial.user_attrs.get("failure_reason"):
        reasons.append("breaks " + ", ".join(broken))
    if trial.user_attrs.get("quality_unexpected_divergence"):
        reasons.append("answers changed unexpectedly")
    return Row(
        label=label,
        trial=trial.number,
        feasible=_feasible(trial),
        values={key: _value(trial, source) for key, _, source, _ in COLUMNS},
        params=dict(trial.params),
        note="; ".join([n for n in [note, *reasons] if n]),
    )


def best_trial(study: optuna.Study) -> Optional[FrozenTrial]:
    """The best feasible search trial (not a baseline or a rerun), or None."""
    candidates = [
        t for t in study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
        if _feasible(t) and is_search_trial(t)
    ]
    if not candidates:
        return None
    if len(study.directions) == 1:
        sign = 1 if study.direction == optuna.study.StudyDirection.MAXIMIZE else -1
        return max(candidates, key=lambda t: sign * t.value)
    # Several objectives: the feasible Pareto front's best by the first objective.
    front = {t.number for t in study.best_trials}
    candidates = [t for t in candidates if t.number in front] or candidates
    sign = 1 if study.directions[0] == optuna.study.StudyDirection.MAXIMIZE else -1
    return max(candidates, key=lambda t: sign * t.values[0])


def build_rows(study: optuna.Study) -> list[Row]:
    trials = study.get_trials(deepcopy=False)
    rows: list[Row] = []
    baselines = [t for t in trials if t.user_attrs.get("is_baseline")]
    for t in baselines:
        repeat = t.user_attrs.get("baseline_repeat", 0)
        label = "baseline" if repeat == 0 else f"baseline (repeat {repeat + 1})"
        rows.append(_row(t, label, "quality reference" if t.user_attrs.get("quality_reference") else ""))
    for t in trials:
        if (
            t.user_attrs.get("starting_point")
            and t.state == TrialState.COMPLETE
            and is_search_trial(t)
        ):
            rows.append(_row(t, t.user_attrs["starting_point"]))
    best = best_trial(study)
    if best is not None:
        rows.append(_row(best, "best found"))
    # The reference is the first baseline that ran, even if it broke a constraint (vLLM's
    # defaults missing the latency target is a finding, not a reason to drop the comparison).
    reference = next(
        (r for r in rows if r.label == "baseline" and not r.note.startswith("failed")), None
    )
    if reference is not None:
        for row in rows:
            row.gains = {
                key: _gain(reference.values.get(key), row.values.get(key))
                for key in ("output_tok_per_s", "latency_p95_s", "ttft_p95_ms")
            }
    return rows


def _gain(before: Optional[float], after: Optional[float]) -> Optional[float]:
    if before is None or after is None or before == 0:
        return None
    return (after - before) / before * 100


def counts(study: optuna.Study) -> dict[str, int]:
    trials = [t for t in study.get_trials(deepcopy=False) if is_search_trial(t)]
    return {
        "trials": len(trials),
        "feasible": sum(_feasible(t) for t in trials),
        "failed": sum(bool(t.user_attrs.get("failure_reason")) or t.state == TrialState.FAIL for t in trials),
        "pruned": sum(t.state == TrialState.PRUNED for t in trials),
        "infeasible": sum(
            t.state == TrialState.COMPLETE and not _feasible(t) and not t.user_attrs.get("failure_reason")
            for t in trials
        ),
    }


CONFIRMED_METRICS = [
    ("output_tok_per_s", "out tok/s", True),
    ("latency_p95_s", "latency p95 (s)", False),
    ("ttft_p95_ms", "TTFT p95 (ms)", False),
]


def confirmation_summary(study: optuna.Study) -> list[dict[str, Any]]:
    """Per rerun target: mean, min and max of the key metrics over the reruns that ran (a
    rerun that breaks a constraint still measured something), and
    its gain against the baseline's mean, counted as real only when larger than the
    spread between the baseline's reruns."""
    groups: dict[str, list[FrozenTrial]] = {}
    for t in study.get_trials(deepcopy=False):
        label = t.user_attrs.get("confirmation_of")
        if label:
            groups.setdefault(label, []).append(t)
    summary = []
    for label, trials in groups.items():
        ok = [
            t for t in trials
            if t.state == TrialState.COMPLETE and "failure_reason" not in t.user_attrs
        ]
        entry: dict[str, Any] = {
            "label": label,
            "runs": len(trials),
            "ran": len(ok),
            "feasible": sum(_feasible(t) for t in ok),
            "metrics": {},
        }
        for key, _, _ in CONFIRMED_METRICS:
            source = next(src for k, _, src, _ in COLUMNS if k == key)
            values = [v for v in (_value(t, source) for t in ok) if v is not None]
            entry["metrics"][key] = (
                {"mean": sum(values) / len(values), "min": min(values), "max": max(values), "n": len(values)}
                if values else None
            )
        summary.append(entry)
    baseline = next((e for e in summary if e["label"] == "baseline"), None)
    for entry in summary:
        entry["gains"] = {}
        if baseline is None or entry is baseline:
            continue
        for key, _, higher_is_better in CONFIRMED_METRICS:
            mine, ref = entry["metrics"].get(key), baseline["metrics"].get(key)
            if not mine or not ref or not ref["mean"]:
                continue
            diff = mine["mean"] - ref["mean"]
            gain = diff / ref["mean"] * 100 * (1 if higher_is_better else -1)
            spread = ref["max"] - ref["min"]
            entry["gains"][key] = {
                "gain_pct": gain,
                "real": abs(diff) > spread if ref["n"] >= 2 else None,
            }
    return summary


def _confirmation_markdown(summary: list[dict[str, Any]]) -> list[str]:
    if not summary:
        return []
    lines = [
        "",
        "## Confirmation reruns",
        "",
        "Mean (min–max) over each target's reruns that ran (runs: ran/total, then how "
        "many met every constraint). Gains are positive when better (more throughput, "
        "less latency). A gain is **real** when the "
        "difference from the baseline's mean is larger than the spread between the "
        "baseline's own reruns.",
        "",
        "| target | runs | " + " | ".join(h for _, h, _ in CONFIRMED_METRICS) + " | gain vs baseline |",
        "|---|---|" + "---|" * len(CONFIRMED_METRICS) + "---|",
    ]
    for e in summary:
        cells = []
        for key, _, _ in CONFIRMED_METRICS:
            m = e["metrics"].get(key)
            spec = next(f for k, _, _, f in COLUMNS if k == key)
            cells.append("–" if not m else f"{_fmt(m['mean'], spec)} ({_fmt(m['min'], spec)}–{_fmt(m['max'], spec)})")
        gains = []
        for key, header, _ in CONFIRMED_METRICS:
            g = e["gains"].get(key)
            if g:
                verdict = {True: "real", False: "noise", None: "?"}[g["real"]]
                gains.append(f"{header} {g['gain_pct']:+.0f}% ({verdict})")
        lines.append(
            f"| {e['label']} | {e['ran']}/{e['runs']} ({e['feasible']} feasible) | " + " | ".join(cells)
            + f" | {'; '.join(gains) or '–'} |"
        )
    return lines


def _fmt(value: Optional[float], spec: str) -> str:
    if value is None:
        return "–"
    if spec == "pct":
        return f"{value * 100:.0f}%"
    return spec.format(value)


def machine_readings_markdown(study: optuna.Study, rows: list[Row]) -> list[str]:
    """Rows 8, 10 and 12, recorded not changed: one line per row of the table that has them."""
    trials = {t.number: t for t in study.get_trials(deepcopy=False)}
    lines = []
    for r in rows:
        m = trials[r.trial].user_attrs.get("machine_readings") if r.trial in trials else None
        if not m:
            continue
        lines.append(
            f"| {r.label} | {m.get('max_sm_clock_mhz')} | {m.get('power_limit_w')} | {m.get('persistence_mode')} "
            f"| {m.get('numa_nodes')} | {m.get('serving_pids_outside_gpu_numa')} | {m.get('compute_mode')} "
            f"| {m.get('mps_processes')} | {m.get('mig_mode')} |"
        )
    if not lines:
        return []
    return ["", "## Machine readings (rows 8, 10, 12: recorded, not changed)", "",
            "| row | max SM clock | power limit (W) | persistence | NUMA nodes | serving PIDs off the GPU's node "
            "| compute mode | MPS | MIG |", "|---|---|---|---|---|---|---|---|---|", *lines]  # fmt: skip


def to_markdown(study: optuna.Study, rows: list[Row], context: Optional[dict[str, Any]] = None) -> str:
    c = counts(study)
    lines = [
        f"# Results: {study.study_name}",
        "",
        f"{c['trials']} trials after the baselines: {c['feasible']} feasible, {c['infeasible']} "
        f"broke a constraint, {c['failed']} failed, {c['pruned']} pruned before starting.",
        f"Noise floor (agreement between baseline runs): "
        f"{_fmt(study.user_attrs.get('quality_noise_floor'), 'pct')}.",
        "",
        "| row | trial | " + " | ".join(h for _, h, _, _ in COLUMNS) + " | notes |",
        "|---|---|" + "---|" * len(COLUMNS) + "---|",
    ]
    for r in rows:
        cells = " | ".join(_fmt(r.values.get(k), spec) for k, _, _, spec in COLUMNS)
        status = "" if r.feasible else " ✗"
        lines.append(f"| {r.label}{status} | {r.trial} | {cells} | {r.note} |")
    if any(r.gains for r in rows):
        lines += ["", "## Against the baseline", "",
                  "| row | out tok/s | latency p95 | TTFT p95 |", "|---|---|---|---|"]
        for r in rows:
            if r.label == "baseline":
                continue
            g = r.gains
            cells = " | ".join(
                "–" if g.get(k) is None else f"{g[k]:+.0f}%"
                for k in ("output_tok_per_s", "latency_p95_s", "ttft_p95_ms")
            )
            lines.append(f"| {r.label} | {cells} |")
    lines += _confirmation_markdown(confirmation_summary(study))
    lines += ["", "## Settings", ""]
    for r in rows:
        settings = ", ".join(
            f"`{k}={'default' if v is None else v}`" for k, v in sorted(r.params.items())
        ) or "vLLM defaults"
        lines.append(f"* **{r.label}** (trial {r.trial}): {settings}")
    # MME (MOD-137): the incumbent, the decision trail, scorecard and findings
    from .decision_trail import markdown as trail_markdown

    lines += trail_markdown(study, rows, context)
    lines += machine_readings_markdown(study, rows)
    lines += ["", "✗ = infeasible (failed, or broke a constraint): never chosen as best."]
    return "\n".join(lines) + "\n"


def to_json(study: optuna.Study, rows: list[Row]) -> dict[str, Any]:
    from .decision_trail import scorecard, trail

    trail_rows = trail(study)
    return {
        "decision_trail": [r.__dict__ for r in trail_rows],
        "rule_scorecard": scorecard(trail_rows),
        "findings": study.user_attrs.get("diagnosis_findings") or [],
        "frozen": study.user_attrs.get("diagnosis_frozen") or {},
        "study": study.study_name,
        "counts": counts(study),
        "noise_floor": study.user_attrs.get("quality_noise_floor"),
        "confirmation": confirmation_summary(study),
        "rows": [
            {"label": r.label, "trial": r.trial, "feasible": r.feasible, "values": r.values,
             "gains_pct": r.gains, "params": r.params, "note": r.note}
            for r in rows
        ],
    }


def write(study: optuna.Study, out_dir: Path, config: Any = None) -> Path:
    from .decision_trail import load_context

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = build_rows(study)
    (out_dir / "results.json").write_text(json.dumps(to_json(study, rows), indent=2, default=str))
    path = out_dir / "results.md"
    path.write_text(to_markdown(study, rows, load_context(config)))
    from .tuning_report import write as write_tuning_report  # MME (MOD-139): the UI's report

    write_tuning_report(study, out_dir, config)
    return path


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True, help="The study's YAML config.")
    parser.add_argument("--out", type=Path, help="Directory (default: next to the study database).")
    args = parser.parse_args(argv)

    from ..core.config import StudyConfig
    from ..core.storage.utils import get_storage

    config = StudyConfig.from_file(args.config)
    storage, _ = get_storage(config)
    study = optuna.load_study(study_name=config.study_name, storage=storage)
    out = args.out or (Path(config.storage_file).parent if config.storage_file else Path("."))
    print(f"Wrote {write(study, out, config)}")


if __name__ == "__main__":
    main()
