import { useEffect, useState } from "react";
import { TrailList } from "../components/TuningReportView";
import { ApiError, cancelTuning, getTuning } from "./api";
import type { FinishedTrial, TrailStep, TuningPhase, TuningStatus } from "./tuning-types";

export interface TuningScreenProps {
  study: TuningStatus;
  onViewReport: (study: TuningStatus) => void; // offered once the study has a report
}

const ACTIVE = ["running", "cancelling"];

const PHASES: { phase: TuningPhase; label: string; note: string }[] = [
  { phase: "baselines", label: "vLLM's defaults", note: "Run twice: the reference answers and how much identical runs vary." },
  { phase: "starting points", label: "Your starting point", note: "The planned settings (and yours, from your GPU report)." },
  { phase: "rules", label: "Diagnosis", note: "Read what the best settings so far measured; change what the measurements point at." },
  { phase: "search", label: "Search", note: "Fine-tune what the rules left open." },
  { phase: "confirmation", label: "Confirmation", note: "Rerun the defaults, the start and the best, interleaved, to check the gains are real." },
];

function clock(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  return h > 0 ? `${h} h ${String(m).padStart(2, "0")} min` : `${m} min`;
}

/** What a finished trial was, in words. */
export function trialWhat(t: FinishedTrial, trail: TrailStep[] = []): string {
  if (t.kind === "baseline") return "vLLM's defaults";
  if (t.kind === "rerun") return `rerun of ${t.label}`;
  if (t.kind === "starting point") return `starting point: ${t.label}`;
  const rule = trail.find((s) => s.trial === t.num);
  return rule ? `rule ${rule.rule}: ${rule.change}` : "suggested by the search";
}

const setting = (v: unknown) => (v == null ? "default" : typeof v === "boolean" ? (v ? "on" : "off") : String(v));

/**
 * MOD-139: watch a tuning study. Polls every few seconds while it runs: the phase, trials done of
 * the total, the trial on the GPU now, and the decision trail as rule trials are judged.
 */
export function TuningScreen({ study: initial, onViewReport }: TuningScreenProps) {
  const [study, setStudy] = useState(initial);
  const [error, setError] = useState<string | null>(null);
  const [confirmStop, setConfirmStop] = useState(false);
  const [now, setNow] = useState(Date.now());

  useEffect(() => {
    let stopped = false;
    let timer: number | undefined;
    async function poll() {
      try {
        const next = await getTuning(initial.id);
        if (stopped) return;
        setStudy(next);
        setNow(Date.now());
        setError(null);
        if (ACTIVE.includes(next.state)) timer = window.setTimeout(poll, 3000);
      } catch (e) {
        if (stopped) return;
        setError(e instanceof ApiError ? e.message : "Lost contact with the server.");
        timer = window.setTimeout(poll, 5000);
      }
    }
    void poll();
    return () => {
      stopped = true;
      window.clearTimeout(timer);
    };
  }, [initial.id]);

  async function stop() {
    try {
      setStudy(await cancelTuning(study.id));
      setConfirmStop(false);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Could not stop the study.");
    }
  }

  const active = ACTIVE.includes(study.state);
  const current = study.phase ? PHASES.findIndex((p) => p.phase === study.phase) : -1;
  const doneIndex = study.state === "done" ? PHASES.length : current;
  const elapsed = ((study.finished_at ? new Date(study.finished_at).getTime() : now) - new Date(study.started_at).getTime()) / 1000;
  const total = study.trials_total ?? 0;
  const share = study.phase === "confirmation" && study.reruns_total ? 1 : total ? Math.min(1, study.trials_done / total) : 0;

  return (
    <main>
      {study.executor === "demo" && (
        <p className="notice caution" role="note">
          Demo mode: an example study is played back. Nothing is running on a GPU.
        </p>
      )}

      <section aria-labelledby="tuning-h">
        <h2 id="tuning-h">
          {study.state === "done"
            ? "Verified"
            : study.state === "failed"
              ? "The study failed"
              : study.state === "cancelled"
                ? "Stopped"
                : study.state === "cancelling"
                  ? "Stopping…"
                  : "Verifying the plan on a GPU"}
        </h2>
        <p className="section-note">
          {study.component} on {study.model}. Running for {clock(elapsed)}
          {active && study.est_minutes ? `, about ${clock(study.est_minutes * 60)} in all` : ""}. You can leave this page; the study keeps
          running.
        </p>

        <div className="card">
        <ol className="stages" aria-label="Phases">
          {PHASES.map((p, i) => {
            const state = i < doneIndex ? "done" : i === current && active ? "current" : "todo";
            return (
              <li key={p.phase} className={`stage ${state}`}>
                <strong>
                  {state === "done" ? "✓ " : state === "current" ? "● " : "○ "}
                  {p.label}
                </strong>
                <span className="sub">{p.note}</span>
                {state === "current" && p.phase === "confirmation" && study.reruns_total != null && (
                  <span className="sub">
                    Rerun {Math.min((study.reruns_done ?? 0) + 1, study.reruns_total)} of {study.reruns_total}
                  </span>
                )}
              </li>
            );
          })}
        </ol>
        </div>

        <div className="progress" style={{ marginTop: 12 }} role="progressbar" aria-valuemin={0} aria-valuemax={total} aria-valuenow={study.trials_done}>
          <div className="progress-fill" style={{ width: `${Math.round(share * 100)}%` }} />
        </div>
        <p className="fineprint">
          {study.trials_done} of {total || "?"} trials done (each starts vLLM and replays your requests: several minutes).
        </p>

        {active && study.current.length > 0 && (
          <div className="card" style={{ marginTop: 12 }}>
            {study.current.map((c) => (
              <div key={c.trial}>
                <p style={{ margin: 0 }}>
                  On the GPU now: <strong>trial {c.trial}</strong>, {c.label}
                </p>
                {Object.keys(c.params).length > 0 && (
                  <p className="fineprint" style={{ margin: "4px 0 0" }}>
                    {Object.entries(c.params)
                      .filter(([k]) => !k.startsWith("spec_"))
                      .map(([k, v]) => `${k} ${setting(v)}`)
                      .join(" · ")}
                  </p>
                )}
              </div>
            ))}
          </div>
        )}

        {study.state === "failed" && study.error && <p className="error" role="alert">{study.error}</p>}
        {error && <p className="error" role="alert">{error}</p>}

        <div className="actions" style={{ justifyContent: "flex-start", marginTop: 12 }}>
          {study.has_report && (
            <button type="button" className="btn primary" onClick={() => onViewReport(study)}>
              View the tuning report
            </button>
          )}
          {study.state === "running" &&
            (confirmStop ? (
              <>
                <span className="fineprint">Stop the study? Trials so far are kept, but there will be no report. </span>
                <button type="button" className="btn danger" onClick={() => void stop()}>
                  Stop
                </button>
                <button type="button" className="btn" onClick={() => setConfirmStop(false)}>
                  Keep running
                </button>
              </>
            ) : (
              <button type="button" className="btn" onClick={() => setConfirmStop(true)}>
                Stop…
              </button>
            ))}
        </div>
      </section>

      {(study.trials ?? []).length > 0 && (
        <section aria-labelledby="tuning-trials-h">
          <h2 id="tuning-trials-h">Trials so far</h2>
          <p className="section-note">Newest first. Measured on the GPU with your requests.</p>
          <div className="card table-wrap">
            <table>
              <thead>
                <tr>
                  <th scope="col">Trial</th>
                  <th scope="col">What</th>
                  <th scope="col" className="num">Throughput</th>
                  <th scope="col" className="num">p95 latency</th>
                  <th scope="col">Result</th>
                </tr>
              </thead>
              <tbody>
                {[...study.trials].reverse().slice(0, 25).map((t) => (
                  <tr key={t.num} style={{ cursor: "default" }}>
                    <td>{t.num}</td>
                    <td>{trialWhat(t, study.trail)}</td>
                    <td className="num">{t.output_tok_per_s == null ? "—" : `${Math.round(t.output_tok_per_s).toLocaleString()} tok/s`}</td>
                    <td className="num">{t.latency_p95_s == null ? "—" : `${t.latency_p95_s.toFixed(2)} s`}</td>
                    <td style={t.feasible ? undefined : { color: "var(--critical-text)" }}>{t.status}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {study.trials.length > 25 && <p className="fineprint">And {study.trials.length - 25} earlier trials.</p>}
        </section>
      )}

      {study.trail.length > 0 && (
        <section aria-labelledby="tuning-trail-h">
          <h2 id="tuning-trail-h">Diagnosis so far</h2>
          <p className="section-note">Each change is kept only if it did what its rule expected, by more than run-to-run noise.</p>
          <TrailList steps={study.trail} />
        </section>
      )}
    </main>
  );
}
