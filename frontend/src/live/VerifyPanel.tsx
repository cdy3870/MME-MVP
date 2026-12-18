import { useCallback, useEffect, useState, type ReactNode } from "react";
import { formatDate } from "../format";
import { ApiError, getTuningExecutor, listTunings, startTuning } from "./api";
import type { ServingPlanInfo } from "./plan-types";
import type { TuningExecutorInfo, TuningStatus } from "./tuning-types";

export interface VerifyPanelProps {
  plan: ServingPlanInfo;
  onStarted: (study: TuningStatus) => void;
  onOpen: (study: TuningStatus) => void;
  byHand?: ReactNode; // the manual route: downloads of the tuner's inputs
}

const MINUTES_PER_TRIAL = 7; // as the server estimates (server/tuning.py)

const STATE_WORDS: Record<TuningStatus["state"], string> = {
  running: "running",
  cancelling: "stopping",
  done: "verified",
  failed: "failed",
  cancelled: "stopped",
};

/**
 * MOD-139: verify a plan by tuning it on a GPU. Says where studies run on this server (a GPU here,
 * a demo, or nowhere yet), lists this plan's studies, and asks before replaying recorded prompts.
 */
export function VerifyPanel({ plan, onStarted, onOpen, byHand }: VerifyPanelProps) {
  const [executor, setExecutor] = useState<TuningExecutorInfo | null>(null);
  const [studies, setStudies] = useState<TuningStatus[]>([]);
  const [trials, setTrials] = useState("20");
  const [confirming, setConfirming] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const [info, all] = await Promise.all([getTuningExecutor(), listTunings()]);
      setExecutor(info);
      setStudies(all.filter((s) => s.plan_id === plan.id));
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Could not reach the server.");
    }
  }, [plan.id]);
  useEffect(() => void load(), [load]);

  const n = Number(trials);
  const problem = !(Number.isInteger(n) && n >= 6 && n <= 100) ? "Between 6 and 100 trials." : plan.replay_requests === 0 ? "This plan kept no requests to replay: make a new plan that keeps some." : null;
  const hours = ((n + 6) * MINUTES_PER_TRIAL) / 60;

  async function start() {
    setBusy(true);
    setError(null);
    try {
      onStarted(await startTuning({ plan_id: plan.id, n_trials: n, confirmed: true }));
    } catch (e) {
      setConfirming(false);
      setError(e instanceof ApiError ? e.message : "Could not start the study.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <section aria-labelledby="plan-next-h">
      <h2 id="plan-next-h">Next: verify it on our GPUs</h2>
      <p className="section-note">
        A tuning study replays {plan.replay_requests} of your recorded requests on a GPU, starting from these settings, and keeps only the
        changes that measurably help without slowing past the latency limit. The result is the tuning report: measured, not estimated.
      </p>

      {studies.length > 0 && (
        <ul className="plain" style={{ marginBottom: 12 }}>
          {studies.map((s) => (
            <li key={s.id}>
              <button type="button" className="link" onClick={() => onOpen(s)}>
                Study started {formatDate(s.started_at)}
              </button>{" "}
              <span className="inline-sub">
                {STATE_WORDS[s.state]}
                {s.executor === "demo" ? " (demo)" : ""}
              </span>
            </li>
          ))}
        </ul>
      )}

      {executor && !executor.available && <p className="notice">{executor.note}</p>}
      {executor?.available && !confirming && (
        <form className="card form" onSubmit={(e) => { e.preventDefault(); if (!problem) setConfirming(true); }}>
          {executor.kind === "demo" && <p className="notice caution">{executor.note}</p>}
          <label>
            Trials
            <input type="number" min="6" max="100" step="1" value={trials} onChange={(e) => setTrials(e.target.value)} />
            <span className="hint">
              Including two runs of vLLM&rsquo;s defaults. About {hours.toFixed(1)} hours with the confirmation reruns.
            </span>
          </label>
          {problem && <p className="hint">{problem}</p>}
          <div className="actions">
            <button type="submit" className="btn primary" disabled={problem !== null}>
              Verify on our GPUs…
            </button>
          </div>
        </form>
      )}

      {confirming && (
        <div className="modal-backdrop" role="presentation" onKeyDown={(e) => e.key === "Escape" && setConfirming(false)}>
          <div className="modal" role="dialog" aria-modal="true" aria-labelledby="verify-confirm-h">
            <h2 id="verify-confirm-h">Replay your recorded prompts on our GPU?</h2>
            <p>
              <strong>{plan.replay_requests}</strong> recorded requests from <strong>{plan.component}</strong> go to {plan.model}, running on{" "}
              {executor?.kind === "demo" ? "nothing: this is a demo" : "this server's GPU"}. Nothing goes to an outside provider.
            </p>
            <p>The answers stay on this server with the study, readable by it only, and are deleted with the study, the plan or the upload.</p>
            <p>
              It takes about <strong>{hours.toFixed(1)} hours</strong> and holds the GPU: one study runs at a time. You can leave the page, and
              stop it whenever you like.
            </p>
            {error && <p className="error" role="alert">{error}</p>}
            <div className="actions">
              <button type="button" className="btn" autoFocus onClick={() => setConfirming(false)}>
                Cancel
              </button>
              <button type="button" className="btn primary" disabled={busy} onClick={() => void start()}>
                {busy ? "Starting…" : "Replay and start"}
              </button>
            </div>
          </div>
        </div>
      )}
      {error && !confirming && <p className="error" role="alert">{error}</p>}

      {byHand && (
        <details className="rules">
          <summary>Run it by hand instead</summary>
          {byHand}
        </details>
      )}
    </section>
  );
}
