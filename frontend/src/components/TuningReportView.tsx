import type { Confirmation, ConfirmedMetric, TrailStep, TrialPoint, TuningReport, TuningRow } from "../live/tuning-types";
import { Estimated, Measured, Tile, formatEstimate } from "./GpuReportView";

// MOD-139: the tuning report. In the order a partner reads it: against today, what to run and why,
// whether the gains are real, answer quality, how the settings were found, and the details.

const whole = new Intl.NumberFormat(undefined, { maximumFractionDigits: 0 });
const tokS = (x: number | null | undefined) => (x == null ? "—" : `${whole.format(x)} tok/s`);
const secs = (x: number | null | undefined) => (x == null ? "—" : `${x.toFixed(2)} s`);
const pct = (x: number | null | undefined) => (x == null ? "—" : `${Math.round(x * 100)}%`);
const signed = (x: number | null | undefined) => (x == null ? "—" : `${x > 0 ? "+" : x < 0 ? "−" : ""}${Math.abs(x).toFixed(0)}%`);
const setting = (v: unknown) => (v == null ? "vLLM's default" : typeof v === "boolean" ? (v ? "on" : "off") : String(v));
const num = (v: number | null | undefined) => (v == null ? "—" : Number.isInteger(v) ? String(v) : v.toPrecision(3));

const row = (report: TuningReport, label: string): TuningRow | undefined => report.rows.find((r) => r.label === label);

/** The recommended settings as YAML (vLLM's own config file takes the flags' names). */
export function recommendedYaml(report: TuningReport): string {
  const rec = report.recommendation;
  if (!rec) return "";
  const lines = [`# ${report.study.model ?? "model"}: settings found by tuning (trial ${rec.trial})`, `model: ${report.study.model ?? ""}`];
  for (const s of rec.settings) {
    if (s.value == null) continue; // vLLM's default
    lines.push(`${s.name.replace(/_/g, "-")}: ${typeof s.value === "string" ? JSON.stringify(s.value) : String(s.value)}`);
  }
  return lines.join("\n") + "\n";
}

function download(name: string, text: string, type = "text/plain") {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  URL.revokeObjectURL(url);
}

/** `vllm serve` with the recommended flags. */
export function recommendedCommand(report: TuningReport): string {
  return ["vllm serve", report.study.model ?? "<model>", ...(report.recommendation?.flags ?? [])].join(" \\\n  ");
}

function Overview({ report }: { report: TuningReport }) {
  const best = row(report, "best found");
  const base = row(report, "baseline");
  const costs = report.costs;
  return (
    <section aria-label="Overview">
      <div className="tiles four">
        <Tile
          label="Throughput, tuned"
          value={tokS(best?.values.output_tok_per_s)}
          note={best?.gains_pct.output_tok_per_s != null ? `${signed(best.gains_pct.output_tok_per_s)} over vLLM's defaults` : `defaults: ${tokS(base?.values.output_tok_per_s)}`}
          badge={<Measured />}
        />
        <Tile
          label="p95 latency, tuned"
          value={secs(best?.values.latency_p95_s)}
          note={report.today?.latency_p95_s != null ? `today: ${secs(report.today.latency_p95_s)} (${report.today.provider}/${report.today.model})` : undefined}
          badge={<Measured />}
        />
        <Tile
          label="Self-hosted"
          value={costs?.self_hosted_monthly ? formatEstimate(costs.self_hosted_monthly) : "—"}
          note={report.study.gpu ?? undefined}
          badge={costs?.self_hosted_monthly ? <Estimated estimate={costs.self_hosted_monthly} /> : undefined}
        />
        <Tile
          label="Today"
          value={costs?.today_monthly ? formatEstimate(costs.today_monthly) : "—"}
          note={report.today ? `${report.today.provider}/${report.today.model}` : "No run picked"}
          badge={costs?.today_monthly ? <Estimated estimate={costs.today_monthly} /> : undefined}
        />
      </div>
    </section>
  );
}

function AgainstToday({ report }: { report: TuningReport }) {
  const today = report.today;
  if (!today) return null;
  const base = row(report, "baseline");
  const best = row(report, "best found");
  const limit = report.study.limits?.find((l) => l.metric === "request_latency_p95")?.max;
  return (
    <section aria-labelledby="tr-today-h">
      <h2 id="tr-today-h">Against today</h2>
      <div className="card table-wrap">
        <table>
          <thead>
            <tr>
              <th scope="col" />
              <th scope="col" className="num">Throughput</th>
              <th scope="col" className="num">p95 latency</th>
              <th scope="col" className="num">Cost a month</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">
                Today: {today.provider}/{today.model}
                <span className="sub">measured by the migration-eval run</span>
              </th>
              <td className="num">—</td>
              <td className="num">{secs(today.latency_p95_s)}</td>
              <td className="num">{report.costs?.today_monthly ? formatEstimate(report.costs.today_monthly) : "—"}</td>
            </tr>
            <tr>
              <th scope="row">
                {report.study.model ?? "Target"} on vLLM&rsquo;s defaults
                <span className="sub">measured here</span>
              </th>
              <td className="num">{tokS(base?.values.output_tok_per_s)}</td>
              <td className="num">{secs(base?.values.latency_p95_s)}</td>
              <td className="num">—</td>
            </tr>
            <tr>
              <th scope="row">
                Tuned settings
                <span className="sub">measured here{report.study.gpu ? `, on ${report.study.gpu}` : ""}</span>
              </th>
              <td className="num">{tokS(best?.values.output_tok_per_s)}</td>
              <td className="num">{secs(best?.values.latency_p95_s)}</td>
              <td className="num">{report.costs?.self_hosted_monthly ? formatEstimate(report.costs.self_hosted_monthly) : "—"}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p className="section-note" style={{ marginTop: 8 }}>
        {limit != null ? `Every tuned setting had to keep p95 latency within ${secs(limit)}. ` : ""}
        {today.target_verdict
          ? `The run's verdict on ${today.target}: ${today.target_verdict.replace(/_/g, " ")}${today.target_agreement == null ? "" : ` (${pct(today.target_agreement)} agreement)`}.`
          : "The run didn't try this model, so whether its answers are good enough for this traffic is unknown."}{" "}
        Latency here is the whole call; the two models&rsquo; answers can differ in length.
      </p>
    </section>
  );
}

const SOURCE_LABEL = { "starting point": "Static plan", rule: "Rule", search: "Search" } as const;

function RecommendationSection({ report }: { report: TuningReport }) {
  const rec = report.recommendation;
  if (!rec) {
    return (
      <section aria-labelledby="tr-rec-h">
        <h2 id="tr-rec-h">What to run</h2>
        <p className="empty">No setting met every limit, so there is nothing to recommend. See the trials below for what broke.</p>
      </section>
    );
  }
  return (
    <section aria-labelledby="tr-rec-h">
      <h2 id="tr-rec-h">
        What to run <Measured />
      </h2>
      <p className="section-note">
        The {rec.label} (trial {rec.trial}){rec.from ? `, compared with the ${rec.from} starting point` : ""}. Settings not listed stay at vLLM&rsquo;s defaults.
      </p>
      <div className="card table-wrap">
        <table>
          <thead>
            <tr>
              <th scope="col">Setting</th>
              <th scope="col">Run with</th>
              {rec.from && <th scope="col">Started at</th>}
              {rec.has_current && <th scope="col">Yours now</th>}
              <th scope="col">From</th>
              <th scope="col">Why</th>
            </tr>
          </thead>
          <tbody>
            {rec.settings.map((s) => (
              <tr key={s.name}>
                <th scope="row">
                  <code>{s.name}</code>
                </th>
                <td>
                  <strong>{setting(s.value)}</strong>
                </td>
                {rec.from && <td>{s.changed ? setting(s.started) : "same"}</td>}
                {rec.has_current && <td>{s.current === s.value ? "same" : setting(s.current)}</td>}
                <td>{SOURCE_LABEL[s.source]}</td>
                <td>{s.why}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <pre className="card" style={{ marginTop: 12, overflowX: "auto" }}>
        <code>{recommendedCommand(report)}</code>
      </pre>
      <div className="actions" style={{ justifyContent: "flex-start" }}>
        <button type="button" className="btn" onClick={() => download("serve.sh", `#!/bin/sh\n${recommendedCommand(report)}\n`)}>
          Download the command
        </button>
        <button type="button" className="btn" onClick={() => download("vllm-settings.yaml", recommendedYaml(report), "application/yaml")}>
          Download the settings (YAML)
        </button>
      </div>
    </section>
  );
}

const CONFIRMED: { key: "output_tok_per_s" | "latency_p95_s" | "ttft_p95_ms"; label: string; fmt: (m: ConfirmedMetric) => string }[] = [
  { key: "output_tok_per_s", label: "Throughput", fmt: (m) => `${whole.format(m.mean)} (${whole.format(m.min)}–${whole.format(m.max)})` },
  { key: "latency_p95_s", label: "p95 latency (s)", fmt: (m) => `${m.mean.toFixed(2)} (${m.min.toFixed(2)}–${m.max.toFixed(2)})` },
  { key: "ttft_p95_ms", label: "TTFT p95 (ms)", fmt: (m) => `${whole.format(m.mean)} (${whole.format(m.min)}–${whole.format(m.max)})` },
];

function gainCell(c: Confirmation, key: (typeof CONFIRMED)[number]["key"]) {
  const g = c.gains[key];
  if (!g) return null;
  const verdict = g.real == null ? "too few baseline runs to tell" : g.real ? "real" : "within noise";
  return (
    <span className="sub" style={{ color: g.real ? (g.gain_pct >= 0 ? "var(--good-text)" : "var(--critical-text)") : undefined }}>
      {signed(g.gain_pct)}, {verdict}
    </span>
  );
}

function ConfirmationSection({ report }: { report: TuningReport }) {
  if (report.confirmation.length === 0) return null;
  return (
    <section aria-labelledby="tr-confirm-h">
      <h2 id="tr-confirm-h">
        Are the gains real? <Measured />
      </h2>
      <p className="section-note">
        Each setting was run again, interleaved with the defaults. A gain counts as real only when it is larger than the spread between the
        defaults&rsquo; own runs. Mean (min–max) over the reruns.
      </p>
      <div className="card table-wrap">
        <table>
          <thead>
            <tr>
              <th scope="col">Settings</th>
              <th scope="col" className="num">Runs</th>
              {CONFIRMED.map((m) => (
                <th key={m.key} scope="col" className="num">
                  {m.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {report.confirmation.map((c) => (
              <tr key={c.label}>
                <th scope="row">{c.label}</th>
                <td className="num">
                  {c.ran}/{c.runs}
                </td>
                {CONFIRMED.map((m) => {
                  const value = c.metrics[m.key];
                  return (
                    <td key={m.key} className="num">
                      {value ? m.fmt(value) : "—"}
                      {gainCell(c, m.key)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function QualitySection({ report }: { report: TuningReport }) {
  const rows = report.rows.filter((r) => r.values.agreement != null);
  if (report.quality.noise_floor == null && rows.length === 0) return null;
  return (
    <section aria-labelledby="tr-quality-h">
      <h2 id="tr-quality-h">
        Did the answers change? <Measured />
      </h2>
      <p className="section-note">
        Answers compared with those on vLLM&rsquo;s defaults, same prompts, greedy decoding. Two runs of the defaults agree on{" "}
        {pct(report.quality.noise_floor)} (the noise floor): settings that stay near it didn&rsquo;t change the answers.
      </p>
      {rows.length > 0 && (
        <ul className="plain">
          {rows.map((r) => (
            <li key={r.label}>
              {r.label}: {pct(r.values.agreement)} agreement
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

function moved(step: TrailStep): string {
  return Object.entries(step.moved)
    .map(([k, [a, b]]) => `${k} ${num(a)} → ${num(b)}`)
    .join("; ");
}

/** The decision trail, one step per rule trial: what it saw, what it changed, kept or reverted. */
export function TrailList({ steps }: { steps: TrailStep[] }) {
  return (
      <ol className="card trail">
        {steps.map((s) => (
          <li key={s.trial}>
            <p>
              <strong>Trial {s.trial}</strong>
              {s.parent != null && <span className="inline-sub"> from trial {s.parent}</span>} · <code>{s.rule}</code>
            </p>
            <p>
              Saw {Object.entries(s.symptoms).map(([k, v]) => `${k} ${num(v)}`).join(", ") || "—"}, so: <strong>{s.change}</strong>
              {s.gain != null && <span className="inline-sub"> (predicted {signed(s.gain * 100)})</span>}
            </p>
            <p>
              {s.kept == null ? (
                "Not judged yet."
              ) : s.kept ? (
                <span style={{ color: "var(--good-text)" }}>Kept ({moved(s) || "met every expectation"})</span>
              ) : (
                <span style={{ color: "var(--critical-text)" }}>Reverted ({s.reasons.join("; ")})</span>
              )}
            </p>
          </li>
        ))}
      </ol>
  );
}

function TrailSection({ report }: { report: TuningReport }) {
  if (report.decision_trail.length === 0) return null;
  return (
    <section aria-labelledby="tr-trail-h">
      <h2 id="tr-trail-h">How the settings were found</h2>
      <p className="section-note">
        Each step read what the best settings so far measured, applied the rule that fit, and kept the change only if it did what the rule
        expected by more than run-to-run noise.
      </p>
      <TrailList steps={report.decision_trail} />
    </section>
  );
}

function FindingsSection({ report }: { report: TuningReport }) {
  const frozen = Object.entries(report.frozen);
  if (report.findings.length === 0 && frozen.length === 0) return null;
  return (
    <section aria-labelledby="tr-findings-h">
      <h2 id="tr-findings-h">Findings</h2>
      <ul className="plain">
        {report.findings.map((f) => (
          <li key={f.rule}>
            <strong>{f.rule}</strong> (trial {f.trial}): {f.why}
          </li>
        ))}
        {frozen.map(([name, value]) => (
          <li key={name}>
            <code>{name}</code> was fixed at {setting(value)}: under this traffic it doesn&rsquo;t matter, so the search left it alone.
          </li>
        ))}
      </ul>
    </section>
  );
}

const KIND_STYLE: Record<TrialPoint["kind"], { fill: string; label: string }> = {
  baseline: { fill: "var(--muted)", label: "vLLM defaults" },
  "starting point": { fill: "var(--warning)", label: "Starting point" },
  search: { fill: "var(--series-1)", label: "Tried" },
  rerun: { fill: "var(--baseline)", label: "Rerun" }, // not drawn: see the confirmation table
};

const DRAW_ORDER: Record<TrialPoint["kind"], number> = { search: 0, rerun: 0, "starting point": 1, baseline: 2 };

/** Throughput against p95 latency for every trial; the line joins the feasible ones nothing beats on both. */
export function TradeOffChart({ report }: { report: TuningReport }) {
  // Reruns repeat a trial's settings and land on top of it; their spread is in the confirmation table.
  const points = report.points.filter(
    (p): p is TrialPoint & { output_tok_per_s: number; latency_p95_s: number } => p.kind !== "rerun" && p.output_tok_per_s != null && p.latency_p95_s != null,
  );
  if (points.length < 2) return null;
  const W = 960, H = 340, L = 64, B = 44, T = 16, R = 20; // prettier-ignore
  const limit = report.study.limits?.find((l) => l.metric === "request_latency_p95")?.max ?? null;
  const xs = [...points.map((p) => p.latency_p95_s), ...(limit != null ? [limit] : [])];
  const ys = points.map((p) => p.output_tok_per_s);
  const pad = (lo: number, hi: number) => (hi > lo ? [lo - (hi - lo) * 0.1, hi + (hi - lo) * 0.1] : [lo * 0.9, hi * 1.1 || 1]) as [number, number];
  const [x0, x1] = pad(Math.min(...xs), Math.max(...xs));
  const [y0, y1] = pad(Math.min(...ys), Math.max(...ys));
  const x = (v: number) => L + ((v - x0) / (x1 - x0)) * (W - L - R);
  const y = (v: number) => H - B - ((v - y0) / (y1 - y0)) * (H - B - T);
  const front = report.front.map((n) => points.find((p) => p.num === n)).filter((p): p is (typeof points)[number] => !!p);
  const best = row(report, "best found")?.trial;
  return (
    <section aria-labelledby="tr-chart-h">
      <h2 id="tr-chart-h">
        Every trial <Measured />
      </h2>
      <div className="card">
        <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Throughput against p95 latency for every trial" style={{ width: "100%", height: "auto" }}>
          <line x1={L} y1={H - B} x2={W - R} y2={H - B} stroke="var(--baseline)" />
          <line x1={L} y1={T} x2={L} y2={H - B} stroke="var(--baseline)" />
          <text x={(L + W - R) / 2} y={H - 8} textAnchor="middle" fontSize="12" fill="var(--ink-2)">p95 latency (s) — further left is faster</text>
          <text x={14} y={(T + H - B) / 2} textAnchor="middle" fontSize="12" fill="var(--ink-2)" transform={`rotate(-90 14 ${(T + H - B) / 2})`}>
            output tok/s
          </text>
          {[x0, (x0 + x1) / 2, x1].map((v) => (
            <text key={`x${v}`} x={x(v)} y={H - B + 16} textAnchor="middle" fontSize="11" fill="var(--ink-2)">{v.toFixed(2)}</text>
          ))}
          {[y0, (y0 + y1) / 2, y1].map((v) => (
            <text key={`y${v}`} x={L - 6} y={y(v) + 4} textAnchor="end" fontSize="11" fill="var(--ink-2)">{whole.format(v)}</text>
          ))}
          {limit != null && (
            <g>
              <line x1={x(limit)} y1={T} x2={x(limit)} y2={H - B} stroke="var(--critical)" strokeDasharray="4 4" />
              <text x={x(limit) - 4} y={T + 12} textAnchor="end" fontSize="11" fill="var(--critical-text)">latency limit</text>
            </g>
          )}
          {front.length > 1 && (
            <polyline points={front.map((p) => `${x(p.latency_p95_s)},${y(p.output_tok_per_s)}`).join(" ")} fill="none" stroke="var(--series-1)" strokeOpacity="0.5" />
          )}
          {/* Trials first, then the reference points over them, then the recommendation: identical results don't hide them. */}
          {[...points].sort((a, b) => DRAW_ORDER[a.kind] - DRAW_ORDER[b.kind] + (a.num === best ? 10 : 0) - (b.num === best ? 10 : 0)).map((p) => (
            <circle
              key={p.num}
              cx={x(p.latency_p95_s)}
              cy={y(p.output_tok_per_s)}
              r={p.num === best ? 7 : 5}
              fill={p.feasible ? KIND_STYLE[p.kind].fill : "none"}
              stroke={KIND_STYLE[p.kind].fill}
              strokeWidth={p.num === best ? 3 : 1.5}
            >
              <title>
                {`Trial ${p.num}${p.label ? ` (${p.label})` : ""}: ${whole.format(p.output_tok_per_s)} tok/s, ${p.latency_p95_s.toFixed(2)} s p95, ${p.status}`}
              </title>
            </circle>
          ))}
        </svg>
        <p className="fineprint">
          {Object.values(KIND_STYLE).filter((k) => k.label !== "Rerun").map((k) => (
            <span key={k.label} style={{ marginRight: 14 }}>
              <span style={{ color: k.fill }}>●</span> {k.label}
            </span>
          ))}
          Hollow: broke a limit. Larger: the recommendation.
        </p>
      </div>
    </section>
  );
}

/** The tuning report (tuning_report.json, schema "tuning-v0"). */
export function TuningReportView({ report }: { report: TuningReport }) {
  const scorecard = Object.entries(report.rule_scorecard);
  return (
    <main>
      {report.notes.length > 0 && (
        <p className="notice caution" role="note">
          {report.notes.join(" ")}
        </p>
      )}
      <Overview report={report} />
      <AgainstToday report={report} />
      <RecommendationSection report={report} />
      <ConfirmationSection report={report} />
      <QualitySection report={report} />
      <TrailSection report={report} />
      <FindingsSection report={report} />
      <TradeOffChart report={report} />
      <details className="rules">
        <summary>
          Study details: {report.counts.trials} trials ({report.counts.feasible} within every limit, {report.counts.infeasible} broke one,{" "}
          {report.counts.failed} failed)
        </summary>
        <ul>
          <li>Model: {report.study.model ?? "—"}; GPU: {report.study.gpu ?? "—"}</li>
          <li>Goal: {report.study.direction} {report.study.objective ?? "the objective"}</li>
          {report.study.limits?.map((l) => (
            <li key={l.name}>
              Limit {l.name}: {l.metric} {l.max != null ? `≤ ${l.max}` : ""}{l.min != null ? ` ≥ ${l.min}` : ""}
            </li>
          ))}
          {report.study.benchmark && (
            <li>
              Traffic: {report.study.benchmark.type === "replay" ? `your recorded requests at ${report.study.benchmark.replay_speed}× speed` : `${report.study.benchmark.type} benchmark`}
              {report.study.benchmark.max_seconds ? `, ${report.study.benchmark.max_seconds} s per trial` : ""}
            </li>
          )}
          {scorecard.map(([rule, s]) => (
            <li key={rule}>
              Rule <code>{rule}</code>: tried {s.trials}, kept {s.kept}, reverted {s.reverted}
              {s.not_judged ? `, not judged ${s.not_judged}` : ""}
            </li>
          ))}
        </ul>
      </details>
    </main>
  );
}
