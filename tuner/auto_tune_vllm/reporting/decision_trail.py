"""Decision trail, rule scorecard and the comparison with today (MME, MOD-137).
Not in upstream; see UPSTREAM.md.

Built from the study alone (rule trials' user attributes, diagnosis/planner.py) plus the
study's context file (``diagnosis.context``, from ``migration-eval gpu size``), like
results_table.py:

* **decision trail**: one row per rule trial: parent, the symptom values that fired the
  rule, the change, the predicted gain, what moved, kept or reverted and why;
* **rule scorecard**: per rule, how often its change was tried, kept and reverted, which
  improves the rulebook over time;
* **findings** and **frozen settings** recorded during the rule phase;
* **against today**: the incumbent (the model the partner calls now, from their
  migration-eval report) next to the target on vLLM's defaults and the best settings found:
  p95 latency measured here against the incumbent's, and the estimated monthly costs.
"""

from __future__ import annotations

import html
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from optuna.trial import TrialState

from ..diagnosis.planner import (
    FINDINGS, FROZEN, RULE, RULE_CHANGE, RULE_GAIN, RULE_PARENT, RULE_SYMPTOMS, RULE_VERDICT,
)  # fmt: skip


@dataclass
class TrailRow:
    trial: int
    rule: str
    change: str
    parent: Optional[int]
    symptoms: dict[str, float]
    kept: Optional[bool]  # None: not judged yet (still running)
    reasons: list[str] = field(default_factory=list)
    gain: Optional[float] = None  # predicted
    moved: dict[str, list] = field(default_factory=dict)  # symptom -> [before, after]


def trail(study: Any) -> list[TrailRow]:
    rows = []
    for t in study.get_trials(deepcopy=False):
        if RULE not in t.user_attrs:
            continue
        verdict = t.user_attrs.get(RULE_VERDICT) or {}
        judged = t.state in (TrialState.COMPLETE, TrialState.PRUNED, TrialState.FAIL) and bool(verdict)
        rows.append(
            TrailRow(
                trial=t.number,
                rule=t.user_attrs[RULE],
                change=t.user_attrs.get(RULE_CHANGE, ""),
                parent=t.user_attrs.get(RULE_PARENT),
                symptoms=t.user_attrs.get(RULE_SYMPTOMS) or {},
                kept=verdict.get("kept") if judged else None,
                reasons=list(verdict.get("reasons") or []),
                gain=t.user_attrs.get(RULE_GAIN),
                moved=verdict.get("moved") or {},
            )
        )
    return rows


def scorecard(rows: list[TrailRow]) -> dict[str, dict[str, int]]:
    """Per rule: trials run, changes kept, reverted, not judged."""
    out: dict[str, dict[str, int]] = {}
    for row in rows:
        s = out.setdefault(row.rule, {"trials": 0, "kept": 0, "reverted": 0, "not_judged": 0})
        s["trials"] += 1
        key = "not_judged" if row.kept is None else "kept" if row.kept else "reverted"
        s[key] += 1
    return out


def load_context(config: Any) -> dict[str, Any]:
    """The study's context file (diagnosis.context), or {} without one."""
    path = getattr(getattr(config, "diagnosis", None), "context", None)
    if not path:
        return {}
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


# --- formatting ------------------------------------------------------------------------------


def _num(v: Any) -> str:
    if v is None:
        return "–"
    return f"{v:.3g}" if isinstance(v, float) else str(v)


def _symptoms(values: dict[str, float]) -> str:
    return ", ".join(f"{k} {_num(v)}" for k, v in values.items()) or "–"


def _moved(moved: dict[str, list]) -> str:
    return ", ".join(f"{k} {_num(a)} → {_num(b)}" for k, (a, b) in moved.items()) or "–"


def _verdict(row: TrailRow) -> str:
    if row.kept is None:
        return "not judged"
    return "kept" if row.kept else "reverted: " + "; ".join(row.reasons)


def _cost(e: Optional[dict]) -> str:
    if not e:
        return "unknown"
    low, high = e.get("low"), e.get("high")
    return f"${low:,.0f}" if low == high else f"${low:,.0f}–{high:,.0f}"


def _today(context: dict[str, Any], rows: list[Any]) -> Optional[dict[str, str]]:
    """Cells for the comparison with the incumbent, or None without one."""
    inc = context.get("incumbent")
    if not inc:
        return None
    sizing = context.get("sizing") or {}
    by_label = {r.label: r for r in rows}
    best = by_label.get("best found")
    base = by_label.get("baseline")

    def p95(row) -> str:
        v = row.values.get("latency_p95_s") if row is not None else None
        return "–" if v is None else f"{v:.2f} s"

    return {
        "incumbent": f"{inc['provider']}/{inc['model']}",
        "incumbent_p95": "–" if inc.get("latency_p95_s") is None else f"{inc['latency_p95_s']:.2f} s",
        "incumbent_cost": _cost(sizing.get("incumbent_monthly_cost")),
        "defaults_p95": p95(base),
        "best_p95": p95(best),
        "self_hosted": f"{sizing['count']} x {sizing['gpu']}" if sizing.get("gpu") else "–",
        "self_hosted_cost": _cost(sizing.get("monthly_cost")),
        "verdict": inc.get("target_verdict") or "not in the run",
    }


# --- results.md ------------------------------------------------------------------------------


def markdown(study: Any, rows: list[Any], context: Optional[dict[str, Any]] = None) -> list[str]:
    """The MOD-137 sections for results.md ([] when the study had no rule phase or context)."""
    lines: list[str] = []
    today = _today(context or {}, rows)
    if today:
        lines += [
            "", f"## Against today: {today['incumbent']}", "",
            "| | p95 latency | cost per month |", "|---|---|---|",
            f"| today ({today['incumbent']}, measured by the migration-eval run) | {today['incumbent_p95']} | {today['incumbent_cost']} (estimate) |",
            f"| target on vLLM defaults (measured here) | {today['defaults_p95']} | |",
            f"| best settings found (measured here) | {today['best_p95']} | {today['self_hosted_cost']} on {today['self_hosted']} (estimate) |",
            "", f"The run's verdict on the target model: {today['verdict']}.",
        ]  # fmt: skip
    trail_rows = trail(study)
    if trail_rows:
        lines += ["", "## Decision trail", "",
                  "| trial | from | rule | symptoms | change | predicted gain | moved | verdict |",
                  "|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for r in trail_rows:
            gain = "–" if r.gain is None else f"{r.gain:+.0%}"
            lines.append(
                f"| {r.trial} | {_num(r.parent)} | {r.rule} | {_symptoms(r.symptoms)} | {r.change} | {gain} "
                f"| {_moved(r.moved)} | {_verdict(r)} |"
            )
        lines += ["", "## Rule scorecard", "", "| rule | tried | kept | reverted | not judged |", "|---|---|---|---|---|"]
        for rule, s in scorecard(trail_rows).items():
            lines.append(f"| {rule} | {s['trials']} | {s['kept']} | {s['reverted']} | {s['not_judged']} |")
    findings = study.user_attrs.get(FINDINGS) or []
    frozen = study.user_attrs.get(FROZEN) or {}
    if findings or frozen:
        lines += ["", "## Findings", ""]
        lines += [f"* **{f['rule']}** (trial {f['trial']}: {_symptoms(f.get('values') or {})}): {f.get('why', '')}" for f in findings]
        lines += [f"* **{k}** frozen at {_num(v)}: it doesn't matter under this traffic" for k, v in frozen.items()]
    return lines


# --- report.html ------------------------------------------------------------------------------


def _e(v: Any) -> str:
    return html.escape(str(v))


def html_sections(study: Any, rows: list[Any], context: Optional[dict[str, Any]] = None) -> str:
    """The MOD-137 sections for report.html ("" when there's nothing to show)."""
    parts: list[str] = []
    today = _today(context or {}, rows)
    if today:
        parts.append(
            f"<h2>Against today: {_e(today['incumbent'])}</h2><table><thead><tr><th></th><th>p95 latency</th>"
            "<th>cost per month</th></tr></thead><tbody>"
            f"<tr><td>today ({_e(today['incumbent'])}), measured by the migration-eval run</td><td>{_e(today['incumbent_p95'])}</td><td>{_e(today['incumbent_cost'])} (estimate)</td></tr>"
            f"<tr><td>target on vLLM defaults, measured here</td><td>{_e(today['defaults_p95'])}</td><td></td></tr>"
            f"<tr><td>best settings found, measured here</td><td>{_e(today['best_p95'])}</td><td>{_e(today['self_hosted_cost'])} on {_e(today['self_hosted'])} (estimate)</td></tr>"
            f"</tbody></table><p class='muted'>The run's verdict on the target model: {_e(today['verdict'])}.</p>"
        )  # fmt: skip
    trail_rows = trail(study)
    if trail_rows:
        body = "".join(
            f"<tr><td>{r.trial}</td><td>{_e(_num(r.parent))}</td><td>{_e(r.rule)}</td><td>{_e(_symptoms(r.symptoms))}</td>"
            f"<td>{_e(r.change)}</td><td>{'–' if r.gain is None else f'{r.gain:+.0%}'}</td><td>{_e(_moved(r.moved))}</td>"
            f"<td class='{'good' if r.kept else 'bad' if r.kept is False else ''}'>{_e(_verdict(r))}</td></tr>"
            for r in trail_rows
        )  # fmt: skip
        card = "".join(
            f"<tr><td>{_e(rule)}</td><td>{s['trials']}</td><td>{s['kept']}</td><td>{s['reverted']}</td><td>{s['not_judged']}</td></tr>"
            for rule, s in scorecard(trail_rows).items()
        )
        parts.append(
            "<h2>Decision trail</h2><table><thead><tr><th>trial</th><th>from</th><th>rule</th><th>symptoms</th>"
            "<th>change</th><th>predicted gain</th><th>moved</th><th>verdict</th></tr></thead>"
            f"<tbody>{body}</tbody></table>"
            "<h3>Rule scorecard</h3><table><thead><tr><th>rule</th><th>tried</th><th>kept</th><th>reverted</th>"
            f"<th>not judged</th></tr></thead><tbody>{card}</tbody></table>"
        )  # fmt: skip
    findings = study.user_attrs.get(FINDINGS) or []
    frozen = study.user_attrs.get(FROZEN) or {}
    if findings or frozen:
        items = [f"<li><b>{_e(f['rule'])}</b> (trial {f['trial']}): {_e(f.get('why', ''))}</li>" for f in findings]
        items += [f"<li><b>{_e(k)}</b> frozen at {_e(_num(v))}: it doesn't matter under this traffic</li>" for k, v in frozen.items()]
        parts.append(f"<h2>Findings</h2><ul>{''.join(items)}</ul>")
    return "".join(parts)
