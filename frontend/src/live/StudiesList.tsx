import { useEffect, useState } from "react";
import { formatDate } from "../format";
import { ApiError, listTunings } from "./api";
import type { TuningStatus } from "./tuning-types";

// Tuning studies, wherever a partner might look for one: the self-hosting page and Past runs.

const STATE_LABEL: Record<TuningStatus["state"], string> = {
  running: "Running",
  cancelling: "Stopping",
  done: "Verified",
  failed: "Failed",
  cancelled: "Stopped",
};

/** A study's state in a few words: "Running: diagnosis, 7 of 20 trials", "Verified", ... */
export function studyState(s: TuningStatus): string {
  if (s.state !== "running") return STATE_LABEL[s.state] + (s.executor === "demo" ? " (demo)" : "");
  const phase = s.phase === "rules" ? "diagnosis" : s.phase;
  return `Running${phase ? `: ${phase}` : ""}, ${s.trials_done} of ${s.trials_total ?? "?"} trials${s.executor === "demo" ? " (demo)" : ""}`;
}

export interface StudiesListProps {
  onOpen: (study: TuningStatus) => void;
  title?: string;
  empty?: string; // shown when there are none; nothing at all when not given
}

export function StudiesList({ onOpen, title = "Tuning studies", empty }: StudiesListProps) {
  const [studies, setStudies] = useState<TuningStatus[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    listTunings().then(setStudies, (e) => setError(e instanceof ApiError ? e.message : "Could not load the studies."));
  }, []);

  if (studies !== null && studies.length === 0 && !empty) return null;
  const running = studies?.find((s) => s.state === "running" || s.state === "cancelling");
  return (
    <section aria-labelledby="studies-h">
      <h2 id="studies-h">{title}</h2>
      {error && <p className="error" role="alert">{error}</p>}
      {running && (
        <p className="notice">
          On the GPU now: <strong>{running.component}</strong> on {running.model}, {studyState(running).toLowerCase()}.{" "}
          <button type="button" className="link" onClick={() => onOpen(running)}>
            Follow it
          </button>
        </p>
      )}
      {studies?.length === 0 && empty && <p className="empty">{empty}</p>}
      {studies && studies.length > 0 && (
        <div className="card table-wrap">
          <table>
            <thead>
              <tr>
                <th scope="col">Component</th>
                <th scope="col">Model</th>
                <th scope="col">State</th>
                <th scope="col">Started</th>
              </tr>
            </thead>
            <tbody>
              {studies.map((s) => (
                <tr key={s.id} style={{ cursor: "default" }}>
                  <th scope="row">
                    <button type="button" className="link" onClick={() => onOpen(s)}>
                      {s.component}
                    </button>
                  </th>
                  <td>{s.model}</td>
                  <td>{studyState(s)}</td>
                  <td>{formatDate(s.started_at)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
