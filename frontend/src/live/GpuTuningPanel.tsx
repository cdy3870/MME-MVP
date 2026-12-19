import { useEffect, useState } from "react";
import { formatDate } from "../format";
import { ApiError, getTuningReport, listServingPlans, listTunings } from "./api";
import type { ServingPlanInfo } from "./plan-types";
import type { TuningStatus } from "./tuning-types";

// Under a GPU report: tune on this machine's traffic, and what tuning has verified so far.

interface Verified {
  study: TuningStatus;
  plan: ServingPlanInfo;
  throughput: number | null; // gain over vLLM's defaults, %
  latency: number | null; // p95 gain (positive = faster), %
}

/** Studies of plans made on this GPU report: the running ones, and each finished one's gains. */
export async function loadGpuTuning(reportId: string): Promise<{ verified: Verified[]; running: TuningStatus[] }> {
  const [plans, studies] = await Promise.all([listServingPlans(), listTunings()]);
  const ours = new Map(plans.filter((p) => p.gpu_report_id === reportId).map((p) => [p.id, p]));
  const mine = studies.filter((s) => ours.has(s.plan_id));
  const verified = await Promise.all(
    mine
      .filter((s) => s.state === "done" && s.has_report)
      .map(async (study) => {
        const best = (await getTuningReport(study.id)).rows.find((r) => r.label === "best found");
        return {
          study, plan: ours.get(study.plan_id)!,
          throughput: best?.gains_pct.output_tok_per_s ?? null, latency: best?.gains_pct.latency_p95_s ?? null,
        }; // prettier-ignore
      }),
  );
  return { verified, running: mine.filter((s) => s.state === "running" || s.state === "cancelling") };
}

export interface GpuTuningPanelProps {
  reportId: string;
  onPlan: () => void; // open the plan screen with this GPU report picked
  onOpenStudy: (study: TuningStatus) => void;
}

const pct = (x: number | null) => (x == null ? "—" : `${x > 0 ? "+" : x < 0 ? "−" : ""}${Math.abs(x).toFixed(0)}%`);
// Row gains are raw changes: a negative latency change is faster.
const latencyWords = (x: number | null) => (x == null ? "unchanged" : `${Math.abs(x).toFixed(0)}% ${x <= 0 ? "lower" : "higher"}`);

export function GpuTuningPanel({ reportId, onPlan, onOpenStudy }: GpuTuningPanelProps) {
  const [verified, setVerified] = useState<Verified[]>([]);
  const [running, setRunning] = useState<TuningStatus[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let stopped = false;
    loadGpuTuning(reportId).then(
      (loaded) => {
        if (stopped) return;
        setVerified(loaded.verified);
        setRunning(loaded.running);
      },
      (e) => !stopped && setError(e instanceof ApiError ? e.message : "Could not load the tuning studies."),
    );
    return () => {
      stopped = true;
    };
  }, [reportId]);

  return (
    <section aria-labelledby="gpu-tuning-h">
      <h2 id="gpu-tuning-h">Verify changes by tuning</h2>
      <p className="section-note">
        The changes above are estimates. A tuning study replays this traffic on a GPU of the same type, starting from the settings you run
        today, and keeps only what measurably helps.
      </p>
      {error && <p className="error" role="alert">{error}</p>}
      {running.map((s) => (
        <p key={s.id} className="notice">
          A study of {s.model} for {s.component} is running.{" "}
          <button type="button" className="link" onClick={() => onOpenStudy(s)}>
            Follow it
          </button>
        </p>
      ))}
      {verified.length > 0 && (
        <ul className="plain" style={{ marginBottom: 12 }}>
          {verified.map((v) => (
            <li key={v.study.id}>
              <strong>Verified by tuning</strong>: {v.plan.model} for {v.plan.component}, throughput {pct(v.throughput)} and p95 latency{" "}
              {latencyWords(v.latency)} than on vLLM&rsquo;s defaults ({formatDate(v.study.started_at)}).{" "}
              <button type="button" className="link" onClick={() => onOpenStudy(v.study)}>
                See the report
              </button>
            </li>
          ))}
        </ul>
      )}
      <button type="button" className="btn primary" onClick={onPlan}>
        Tune on this traffic…
      </button>
    </section>
  );
}
