"""The study's HTML report (MME, MOD-136). Not in upstream auto-tuning-vllm; see UPSTREAM.md.

Adapted from kryvokhyzha/vllm-tuner's ``reporting/html.py`` (MIT, see THIRD_PARTY_LICENSES.md):
the page layout, summary cards, baseline-vs-best table, Plotly charts per trial, Optuna's
analysis charts and the trial table. Rebuilt on this fork's data (each trial's ``metrics``
user attribute and reporting/results_table.py), with:

* feasibility visible everywhere: failed trials and trials that broke a constraint (latency
  target, quality) are drawn apart and never chosen as best; the trade-off chart's front
  runs through feasible trials only;
* GPU-15's starting point beside the baseline and the best trial;
* quality agreement, KV cache use and preemptions per trial;
* the confirmation reruns with their real/noise verdicts;
* why each failed trial failed.

Self-contained: with the ``plotly`` package installed, Plotly.js is embedded in the page and
it opens offline; otherwise it is loaded from the CDN.

    python -m auto_tune_vllm.reporting.html_report --config study.yaml [--out DIR]
"""

from __future__ import annotations

import argparse
import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import optuna
from optuna.trial import FrozenTrial, TrialState

from ..core.confirmation import is_search_trial
from . import results_table as rt

PLOTLY_CDN = "https://cdn.plot.ly/plotly-2.35.2.min.js"


def _esc(value: object) -> str:
    return html.escape(str(value))


def _script_safe(text: str) -> str:
    """JSON text safe inside an inline <script>: no "<", ">" or "&" for the HTML parser to see
    ("</script>", "<!--" and "<script" all change how a script element is parsed)."""
    return text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def _json_for_script(data: Any) -> str:
    """JSON safe to embed inside a <script> element."""
    return _script_safe(json.dumps(data, default=str))


def _plotly_script_tag() -> str:
    try:
        from plotly.offline import get_plotlyjs

        return f"<script>{get_plotlyjs()}</script>"
    except ImportError:
        return f'<script src="{PLOTLY_CDN}"></script>'


# --- data -------------------------------------------------------------------------------------


def _status(trial: FrozenTrial) -> str:
    if trial.state == TrialState.PRUNED:
        return "pruned"
    if trial.user_attrs.get("failure_reason") or trial.state == TrialState.FAIL:
        return "failed"
    if trial.state != TrialState.COMPLETE:
        return trial.state.name.lower()
    broken = [k for k, v in trial.constraints.items() if v > 0 and k != "trial_failed"]
    return "broke " + ", ".join(broken) if broken else "feasible"


def _kind(trial: FrozenTrial) -> str:
    if trial.user_attrs.get("is_baseline"):
        return "baseline"
    if "confirmation_of" in trial.user_attrs:
        return "rerun"
    if trial.user_attrs.get("starting_point"):
        return "starting point"
    return "search"


def trial_points(study: optuna.Study) -> list[dict[str, Any]]:
    """One record per trial for the charts and the trial table."""
    points = []
    for t in study.get_trials(deepcopy=False):
        values = {key: rt._value(t, source) for key, _, source, _ in rt.COLUMNS}
        points.append(
            {
                "num": t.number,
                "kind": _kind(t),
                "label": t.user_attrs.get("starting_point")
                or t.user_attrs.get("confirmation_of")
                or ("baseline" if t.user_attrs.get("is_baseline") else ""),
                "status": _status(t),
                "feasible": rt._feasible(t),
                "objective": (t.values or [None])[0] if t.state == TrialState.COMPLETE and "failure_reason" not in t.user_attrs else None,
                "params": dict(t.params),
                "reason": t.user_attrs.get("failure_reason", ""),
                "unexpected_divergence": bool(t.user_attrs.get("quality_unexpected_divergence")),
                **values,
            }
        )
    return points


def pareto_front(points: list[dict[str, Any]]) -> list[int]:
    """Feasible search trials not beaten on both throughput (higher) and p95 latency (lower)."""
    candidates = [
        p for p in points
        if p["feasible"] and p["kind"] in ("search", "starting point")
        and p["output_tok_per_s"] is not None and p["latency_p95_s"] is not None
    ]
    front = []
    for p in candidates:
        dominated = any(
            q is not p
            and q["output_tok_per_s"] >= p["output_tok_per_s"]
            and q["latency_p95_s"] <= p["latency_p95_s"]
            and (q["output_tok_per_s"] > p["output_tok_per_s"] or q["latency_p95_s"] < p["latency_p95_s"])
            for q in candidates
        )
        if not dominated:
            front.append(p["num"])
    return sorted(front, key=lambda n: next(p["output_tok_per_s"] for p in candidates if p["num"] == n))


def _optuna_charts(study: optuna.Study) -> list[tuple[str, str]]:
    """Optuna's own analysis charts as Plotly JSON, using search trials only."""
    try:
        import optuna.visualization as vis
    except ImportError:
        return []
    search = [
        t for t in study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
        if is_search_trial(t) and "failure_reason" not in t.user_attrs and t.params
    ]
    if len(search) < 3:
        return []
    view = optuna.create_study(directions=study.directions)
    view.add_trials(search)
    charts = []
    for title, make in (
        ("Which settings mattered (importance)", vis.plot_param_importances),
        ("Settings of every trial (parallel coordinates)", vis.plot_parallel_coordinate),
        ("Objective against each setting", vis.plot_slice),
    ):
        try:
            charts.append((title, make(view).to_json()))
        except Exception:  # missing optional dependency, or too few distinct values
            continue
    return charts


# --- page -------------------------------------------------------------------------------------


def _cards(rows: list[rt.Row], counts: dict[str, int]) -> str:
    best = next((r for r in rows if r.label == "best found"), None)
    base = next((r for r in rows if r.label == "baseline"), None)

    def card(value: str, label: str, css: str = "") -> str:
        return f'<div class="card"><div class="value {css}">{_esc(value)}</div><div class="label">{_esc(label)}</div></div>'

    def gain(key: str) -> tuple[str, str]:
        if not best or best.gains.get(key) is None:
            return "–", ""
        g = best.gains[key]
        better = g > 0 if key == "output_tok_per_s" else g < 0
        return f"{g:+.0f}%", "good" if better else "bad"

    tok, tok_css = gain("output_tok_per_s")
    p95, p95_css = gain("latency_p95_s")
    return '<div class="cards">' + "".join(
        [
            card(rt._fmt(best.values.get("output_tok_per_s"), "{:.0f}") if best else "–", "best: output tok/s"),
            card(tok, "throughput vs baseline", tok_css),
            card(p95, "p95 latency vs baseline", p95_css),
            card(f"#{best.trial}" if best else "–", "best trial"),
            card(f"{counts['feasible']}/{counts['trials']}", "feasible trials"),
            card(str(counts["failed"]), "failed trials", "bad" if counts["failed"] else ""),
            card(rt._fmt(base.values.get("startup_s"), "{:.0f} s") if base else "–", "vLLM startup (baseline)"),
        ]
    ) + "</div>"


def _comparison_table(rows: list[rt.Row]) -> str:
    wanted = [r for r in rows if not r.label.startswith("baseline (repeat")]
    if not wanted:
        return "<p>No completed baseline or trials yet.</p>"
    head = "".join(f"<th>{_esc(r.label)}{'' if r.feasible else ' ✗'}<br><small>trial {r.trial}</small></th>" for r in wanted)
    body = []
    for key, header, _, spec in rt.COLUMNS:
        cells = []
        for r in wanted:
            text = rt._fmt(r.values.get(key), spec)
            g = r.gains.get(key) if r.label != "baseline" else None
            if g is not None:
                better = g > 0 if key == "output_tok_per_s" else g < 0
                text += f' <span class="{"good" if better else "bad"}">({g:+.0f}%)</span>'
            cells.append(f"<td>{text}</td>")
        body.append(f"<tr><th class='rowhead'>{_esc(header)}</th>{''.join(cells)}</tr>")
    notes = "".join(f"<td>{_esc(r.note)}</td>" for r in wanted)
    body.append(f"<tr><th class='rowhead'>notes</th>{notes}</tr>")
    return f"<table class='compare'><thead><tr><th></th>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def _settings_table(rows: list[rt.Row]) -> str:
    wanted = [r for r in rows if not r.label.startswith("baseline (repeat")]
    names = sorted({k for r in wanted for k in r.params})
    if not names:
        return ""
    head = "".join(f"<th>{_esc(r.label)}</th>" for r in wanted)
    body = "".join(
        "<tr><th class='rowhead'>" + _esc(n) + "</th>"
        + "".join(
            f"<td><code>{_esc('default' if r.params.get(n) is None else r.params[n])}</code></td>"
            for r in wanted
        )
        + "</tr>"
        for n in names
    )
    return f"<h3>Settings</h3><table class='compare'><thead><tr><th></th>{head}</tr></thead><tbody>{body}</tbody></table>"


def _confirmation_section(summary: list[dict[str, Any]]) -> str:
    if not summary:
        return ""
    body = []
    for e in summary:
        cells = [_esc(e["label"]), f"{e['ran']}/{e['runs']} <small>({e['feasible']} feasible)</small>"]
        for key, _, _ in rt.CONFIRMED_METRICS:
            m = e["metrics"].get(key)
            spec = next(f for k, _, _, f in rt.COLUMNS if k == key)
            cells.append(
                "–" if not m
                else f"{rt._fmt(m['mean'], spec)} <small>({rt._fmt(m['min'], spec)}–{rt._fmt(m['max'], spec)})</small>"
            )
        verdicts = []
        for key, header, _ in rt.CONFIRMED_METRICS:
            g = e["gains"].get(key)
            if g:
                css = {True: "good" if g["gain_pct"] > 0 else "bad", False: "muted", None: "muted"}[g["real"]]
                word = {True: "real", False: "noise", None: "?"}[g["real"]]
                verdicts.append(f"<span class='{css}'>{_esc(header)} {g['gain_pct']:+.0f}% ({word})</span>")
        cells.append("<br>".join(verdicts) or "–")
        body.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    body = "".join(body)
    heads = "".join(f"<th>{_esc(h)}</th>" for h in ["target", "runs", *[h for _, h, _ in rt.CONFIRMED_METRICS], "gain vs baseline"])
    return (
        "<h2>Confirmation reruns</h2><p>Mean (min–max) over each target's reruns that ran. "
        "Gains are positive when better (more throughput, less latency). "
        "A gain is <b>real</b> when it is larger than the spread between the baseline's own "
        f"reruns.</p><table><thead><tr>{heads}</tr></thead><tbody>{body}</tbody></table>"
    )


def _trials_table(points: list[dict[str, Any]]) -> str:
    cols = [("output_tok_per_s", "{:.0f}"), ("latency_p95_s", "{:.2f}"), ("ttft_p95_ms", "{:.0f}"),
            ("kv_cache_max", "pct"), ("preemptions", "{:.0f}"), ("agreement", "pct"), ("gpu_util_mean", "{:.0f}%")]
    heads = ["#", "kind", "status", "objective", "out tok/s", "p95 (s)", "TTFT p95 (ms)",
             "KV max", "preempt", "agreement", "GPU util", "settings", "reason"]
    body = []
    for p in points:
        css = "feasible" if p["feasible"] else ("failed" if p["status"] == "failed" else "infeasible")
        cells = [
            str(p["num"]), _esc(p["kind"] + (f": {p['label']}" if p["label"] and p["kind"] != "baseline" else "")),
            _esc(p["status"] + (" · answers changed" if p["unexpected_divergence"] else "")),
            "–" if p["objective"] is None else f"{p['objective']:.4g}",
            *[rt._fmt(p[k], spec) for k, spec in cols],
            "<code>" + _esc(", ".join(f"{k}={v}" for k, v in sorted(p["params"].items())) or "defaults") + "</code>",
            _esc(p["reason"][:160]),
        ]
        body.append(f"<tr class='{css}'>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    return "<table class='trials'><thead><tr>" + "".join(f"<th>{h}</th>" for h in heads) + f"</tr></thead><tbody>{''.join(body)}</tbody></table>"


def _study_section(config: Any) -> str:
    if config is None:
        return ""
    b = config.benchmark
    rows = [
        ("model", b.model),
        ("traffic", f"{b.dataset or 'synthetic prompts'}, {b.rate:g} concurrent, {b.max_seconds} s per trial"),
        ("objective", "; ".join(f"{o.direction} {o.metric}" for o in config.optimization.objectives or [])),
        ("result constraints", "; ".join(
            f"{c.metric}" + (f" ≤ {c.max:g}" if c.max is not None else "") + (f" ≥ {c.min:g}" if c.min is not None else "")
            for c in config.optimization.result_constraints) or "none"),
        ("quality check", f"on, agreement ≥ {config.quality.min_agreement:g} (or the noise floor)" if config.quality.enabled else "off"),
        ("search space", ", ".join(n for n, p in config.parameters.items() if p.enabled)),
    ]
    body = "".join(f"<tr><th class='rowhead'>{_esc(k)}</th><td>{_esc(v)}</td></tr>" for k, v in rows)
    return f"<table class='compare'><tbody>{body}</tbody></table>"


def _trail_sections(study: optuna.Study, rows: list[rt.Row], config: Any) -> str:
    """MME (MOD-137): the incumbent, decision trail, rule scorecard and findings."""
    from .decision_trail import html_sections, load_context

    return html_sections(study, rows, load_context(config))


def render(study: optuna.Study, config: Any = None) -> str:
    rows = rt.build_rows(study)
    counts = rt.counts(study)
    points = trial_points(study)
    front = pareto_front(points)
    summary = rt.confirmation_summary(study)
    charts = _optuna_charts(study)
    generated = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    noise = study.user_attrs.get("quality_noise_floor")

    optuna_divs = "".join(
        f"<div class='chart'><h3>{_esc(title)}</h3><div id='optuna-{i}'></div></div>"
        for i, (title, _) in enumerate(charts)
    )
    safe_specs = [_script_safe(spec) for _, spec in charts]
    optuna_js = "".join(
        f"(function(){{var s={spec};Plotly.newPlot('optuna-{i}',s.data,mmeTheme(s.layout),{{responsive:true}});}})();"
        for i, spec in enumerate(safe_specs)
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>vLLM tuning report: {_esc(study.study_name)}</title>
{_plotly_script_tag()}
<style>{_CSS}</style>
</head>
<body>
<header>
  <h1>vLLM tuning report</h1>
  <p class="muted">Study <b>{_esc(study.study_name)}</b> · generated {_esc(generated)}</p>
  {_study_section(config)}
  {_cards(rows, counts)}
  <p class="muted">{counts['trials']} search trials: {counts['feasible']} feasible, {counts['infeasible']} broke a constraint,
  {counts['failed']} failed, {counts['pruned']} pruned before starting. Noise floor (agreement between baseline runs):
  {rt._fmt(noise, 'pct')}. ✗ marks an infeasible row: never chosen as best.</p>
</header>

<h2>Baseline, starting points and the best settings found</h2>
{_comparison_table(rows)}
{_settings_table(rows)}
{_confirmation_section(summary)}
{_trail_sections(study, rows, config)}

<h2>Trials</h2>
<div class="chart"><h3>Trade-off: throughput against p95 latency</h3><div id="c-tradeoff"></div>
<p class="muted">The line joins feasible trials no other feasible trial beats on both. Hollow markers broke a constraint.</p></div>
<div class="chart"><h3>Objective by trial</h3><div id="c-objective"></div></div>
<div class="grid2">
  <div class="chart"><h3>KV cache use and preemptions</h3><div id="c-kv"></div></div>
  <div class="chart"><h3>Agreement with the baseline's answers</h3><div id="c-quality"></div></div>
</div>
<div class="chart"><h3>GPU utilization</h3><div id="c-gpu"></div></div>
{"<h2>Optuna analysis</h2>" + optuna_divs if charts else ""}

<h2>All trials</h2>
{_trials_table(points)}

<footer>auto-tune-vllm (MME fork) · layout adapted from kryvokhyzha/vllm-tuner (MIT)</footer>

<script>
// Charts follow the page's light/dark colours.
function mmeTheme(layout) {{
  var css = getComputedStyle(document.documentElement);
  var fg = css.getPropertyValue("--text").trim(), grid = css.getPropertyValue("--line").trim();
  var l = Object.assign({{}}, layout, {{paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: Object.assign({{}}, (layout || {{}}).font, {{color: fg}})}});
  Object.keys(l).forEach(function(k) {{
    if (/^[xy]axis\d*$/.test(k)) l[k] = Object.assign({{}}, l[k], {{gridcolor: grid, zerolinecolor: grid, linecolor: grid}});
  }});
  if (l.title && typeof l.title === "object") l.title = Object.assign({{}}, l.title, {{font: {{color: fg}}}});
  return l;
}}
(function() {{
var P = {_json_for_script(points)};
var FRONT = {_json_for_script(front)};
var NOISE = {_json_for_script(noise)};
var MIN_AGREE = {_json_for_script(getattr(getattr(config, 'quality', None), 'min_agreement', None))};
var COLORS = {{"baseline": "#7f8c8d", "starting point": "#8e44ad", "search": "#2e86de", "rerun": "#f39c12"}};
var base = {{margin: {{t: 10, r: 10}}, hovermode: "closest", legend: {{orientation: "h", y: 1.12}}}};
function lay(extra) {{ return mmeTheme(Object.assign({{}}, base, extra)); }}
function hover(p) {{
  var s = Object.keys(p.params).sort().map(function(k) {{ return k + "=" + p.params[k]; }}).join("<br>");
  return "trial " + p.num + " (" + p.kind + (p.label ? ": " + p.label : "") + ")<br>" + p.status + (s ? "<br>" + s : "");
}}
var ok = P.filter(function(p) {{ return p.status !== "failed" && p.status !== "pruned"; }});

// trade-off
var kinds = ["baseline", "starting point", "search", "rerun"];
var traces = kinds.map(function(k) {{
  var pts = ok.filter(function(p) {{ return p.kind === k && p.output_tok_per_s !== null && p.latency_p95_s !== null; }});
  return {{x: pts.map(function(p) {{ return p.output_tok_per_s; }}), y: pts.map(function(p) {{ return p.latency_p95_s; }}),
    mode: "markers", name: k, text: pts.map(hover), hovertemplate: "%{{text}}<extra></extra>",
    marker: {{size: 10, color: COLORS[k], symbol: pts.map(function(p) {{ return p.feasible ? "circle" : "circle-open"; }}),
      line: {{width: 2, color: COLORS[k]}}}}}};
}});
var fp = FRONT.map(function(n) {{ return P.find(function(p) {{ return p.num === n; }}); }});
traces.push({{x: fp.map(function(p) {{ return p.output_tok_per_s; }}), y: fp.map(function(p) {{ return p.latency_p95_s; }}),
  mode: "lines", name: "trade-off front", line: {{color: "#27ae60", dash: "dot"}}, hoverinfo: "skip"}});
Plotly.newPlot("c-tradeoff", traces, lay({{xaxis: {{title: {{text: "output tokens/s (higher is better)"}}}}, yaxis: {{title: {{text: "p95 latency, s (lower is better)"}}}}}}), {{responsive: true}});

// objective by trial
Plotly.newPlot("c-objective", kinds.map(function(k) {{
  var pts = ok.filter(function(p) {{ return p.kind === k && p.objective !== null; }});
  return {{x: pts.map(function(p) {{ return p.num; }}), y: pts.map(function(p) {{ return p.objective; }}), mode: "markers", name: k,
    text: pts.map(hover), hovertemplate: "%{{text}}<br>objective %{{y:.4g}}<extra></extra>",
    marker: {{size: 9, color: COLORS[k], symbol: pts.map(function(p) {{ return p.feasible ? "circle" : "circle-open"; }}), line: {{width: 2, color: COLORS[k]}}}}}};
}}), lay({{xaxis: {{title: {{text: "trial"}}}}, yaxis: {{title: {{text: "objective"}}}}}}), {{responsive: true}});

// KV cache and preemptions
var kv = ok.filter(function(p) {{ return p.kv_cache_max !== null || p.preemptions !== null; }});
Plotly.newPlot("c-kv", [
  {{x: kv.map(function(p) {{ return p.num; }}), y: kv.map(function(p) {{ return p.kv_cache_max === null ? null : p.kv_cache_max * 100; }}),
    type: "bar", name: "KV cache max %", marker: {{color: "#2e86de", opacity: 0.7}}, text: kv.map(hover), textposition: "none", hovertemplate: "%{{text}}<br>%{{y:.0f}}%<extra></extra>"}},
  {{x: kv.map(function(p) {{ return p.num; }}), y: kv.map(function(p) {{ return p.preemptions; }}), mode: "markers", yaxis: "y2",
    name: "preemptions", marker: {{color: "#e74c3c", size: 9}}, hovertemplate: "trial %{{x}}: %{{y}} preemptions<extra></extra>"}}
], lay({{margin: {{t: 10, r: 60}}, xaxis: {{title: {{text: "trial"}}}}, yaxis: {{title: {{text: "KV cache max %"}}, range: [0, 100]}},
  yaxis2: {{title: {{text: "preemptions", standoff: 8}}, overlaying: "y", side: "right", rangemode: "tozero", tickformat: "d", showgrid: false}}}}), {{responsive: true}});

// quality
var q = ok.filter(function(p) {{ return p.agreement !== null; }});
var shapes = [];
if (MIN_AGREE !== null) shapes.push({{type: "line", xref: "paper", x0: 0, x1: 1, y0: MIN_AGREE * 100, y1: MIN_AGREE * 100, line: {{color: "#e74c3c", dash: "dash"}}}});
if (NOISE !== null) shapes.push({{type: "line", xref: "paper", x0: 0, x1: 1, y0: NOISE * 100, y1: NOISE * 100, line: {{color: "#7f8c8d", dash: "dot"}}}});
Plotly.newPlot("c-quality", [{{x: q.map(function(p) {{ return p.num; }}), y: q.map(function(p) {{ return p.agreement * 100; }}), mode: "markers",
  text: q.map(hover), hovertemplate: "%{{text}}<br>%{{y:.1f}}%<extra></extra>",
  marker: {{size: 9, color: q.map(function(p) {{
    var needed = MIN_AGREE === null ? 0 : Math.min(MIN_AGREE, NOISE === null ? 1 : NOISE - 0.02);
    return p.agreement >= needed ? "#27ae60" : "#e74c3c"; }})}}, name: "token agreement"}}],
  lay({{xaxis: {{title: {{text: "trial"}}}}, yaxis: {{title: {{text: "token agreement %"}}}}, shapes: shapes, showlegend: false}}), {{responsive: true}});

// GPU
var g = ok.filter(function(p) {{ return p.gpu_util_mean !== null; }});
Plotly.newPlot("c-gpu", [{{x: g.map(function(p) {{ return p.num; }}), y: g.map(function(p) {{ return p.gpu_util_mean; }}), type: "bar",
  marker: {{color: g.map(function(p) {{ return COLORS[p.kind]; }})}}, text: g.map(hover), textposition: "none", hovertemplate: "%{{text}}<br>%{{y:.0f}}%<extra></extra>"}}],
  lay({{xaxis: {{title: {{text: "trial"}}}}, yaxis: {{title: {{text: "GPU utilization %"}}, range: [0, 100]}}, showlegend: false}}), {{responsive: true}});
}})();
{optuna_js}
</script>
</body>
</html>
"""


def write(study: optuna.Study, out_dir: Path, config: Any = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "report.html"
    path.write_text(render(study, config), encoding="utf-8")
    return path


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Write the study's HTML report.")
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


_CSS = """
:root { --bg: #f6f7f9; --card: #fff; --text: #1f2933; --muted: #6b7785; --line: #e3e7ec; --head: #24303d; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #14181d; --card: #1d232a; --text: #e6e9ed; --muted: #98a2ad; --line: #2c343d; --head: #2c3a48; }
}
* { box-sizing: border-box; }
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; max-width: 1400px;
  margin: 0 auto; padding: 24px; background: var(--bg); color: var(--text); }
h1 { margin: 0 0 4px; } h2 { margin-top: 36px; border-bottom: 2px solid #2e86de; padding-bottom: 6px; }
h3 { margin: 0 0 8px; font-size: 15px; }
header, .chart { background: var(--card); border-radius: 8px; padding: 20px; margin-bottom: 16px;
  box-shadow: 0 1px 3px rgba(0,0,0,.08); }
.muted, small { color: var(--muted); font-size: 13px; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin: 16px 0; }
.card { background: var(--bg); border-radius: 8px; padding: 14px; }
.card .value { font-size: 24px; font-weight: 600; font-variant-numeric: tabular-nums; }
.card .label { color: var(--muted); font-size: 12px; margin-top: 2px; }
.good { color: #1e9e57; } .bad { color: #d64545; }
table { width: 100%; border-collapse: collapse; margin: 12px 0; background: var(--card); font-size: 13px; }
th, td { padding: 7px 9px; text-align: left; border-bottom: 1px solid var(--line); vertical-align: top;
  font-variant-numeric: tabular-nums; }
thead th { background: var(--head); color: #fff; font-weight: 600; }
th.rowhead { background: transparent; color: var(--muted); font-weight: 500; white-space: nowrap; }
tr.failed td { color: #d64545; } tr.infeasible td { color: var(--muted); }
code { font-size: 12px; word-break: break-word; }
.grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(480px, 1fr)); gap: 16px; }
footer { text-align: center; color: var(--muted); font-size: 12px; margin: 40px 0 10px; }
"""


if __name__ == "__main__":
    main()
