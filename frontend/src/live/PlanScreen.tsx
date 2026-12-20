import { useCallback, useEffect, useState } from "react";
import { formatEstimate } from "../components/GpuReportView";
import { formatDate } from "../format";
import { ApiError, createServingPlan, deleteServingPlan, getModelSource, getRun, listGpuReports, listRuns, listSelfHostedModels, listServingPlans, listTunings, listWithheldModels } from "./api";
import type { RunSummary } from "./api-types";
import type { GpuReportInfo } from "./gpu-types";
import { ModelPicker, groupModels } from "./ModelPicker";
import type { ModelSource, SelfHostedModel, ServingPlanInfo, WithheldModel } from "./plan-types";
import { StudiesList, studyState } from "./StudiesList";
import type { TuningStatus } from "./tuning-types";

/** What a plan is made from: an upload's component, and the run that evaluated it when there is one. */
export interface PlanSource {
  uploadId: string;
  component: string;
  runId?: string;
}

export interface PlanScreenProps {
  source?: PlanSource; // set when opened from a run's report
  onOpen: (info: ServingPlanInfo) => void;
  onOpenStudy?: (study: TuningStatus) => void; // MOD-139 follow-up: the studies, on the same page
  gpuReportId?: string; // preselect the partner's GPUs (opened from a GPU report)
}

/** Where the models come from, in words: so a partner can tell how current the list is. */
export function describeSource(source: ModelSource): string {
  if (source.kind === "list") {
    return `${source.models} models from the hand-written list (catalog/self_hosted_models.yaml), not synced from Hugging Face.`;
  }
  const synced = source.synced_at ? `synced from Hugging Face ${formatDate(source.synced_at)}` : "not synced yet";
  const withheld = source.withheld ? `, ${source.withheld} more not offered (see below)` : "";
  return `${source.models} variants from the model repository, ${synced}${withheld}.`;
}

/**
 * MOD-139, step 1: plan self-hosting a model for one component. The server sizes it from the
 * recorded calls (and the run's latency and cost, and the partner's GPUs when picked) right away;
 * every figure is an estimate until a tuning study verifies it on our GPUs.
 */
export function PlanScreen({ source: given, onOpen, onOpenStudy, gpuReportId }: PlanScreenProps) {
  const [source, setSource] = useState<PlanSource | undefined>(given);
  const [runs, setRuns] = useState<RunSummary[] | null>(null);
  const [models, setModels] = useState<SelfHostedModel[] | null>(null);
  const [gpuReports, setGpuReports] = useState<GpuReportInfo[]>([]);
  const [plans, setPlans] = useState<ServingPlanInfo[] | null>(null);
  const [model, setModel] = useState("");
  const [filter, setFilter] = useState("");
  const [withheld, setWithheld] = useState<WithheldModel[]>([]);
  const [modelSource, setModelSource] = useState<ModelSource | null>(null);
  const [gpuReport, setGpuReport] = useState(gpuReportId ?? "");
  const [studies, setStudies] = useState<TuningStatus[]>([]);
  const [costCap, setCostCap] = useState("");
  const [slack, setSlack] = useState("1.0");
  const [sample, setSample] = useState("500");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [confirming, setConfirming] = useState<string | null>(null);

  const fail = (fallback: string) => (e: unknown) => setError(e instanceof ApiError ? e.message : fallback);

  const loadPlans = useCallback(() => listServingPlans().then(setPlans, fail("Could not load the plans.")), []);
  useEffect(() => {
    void loadPlans();
    listGpuReports().then(setGpuReports, () => setGpuReports([]));
    listWithheldModels().then(setWithheld, () => setWithheld([]));
    getModelSource().then(setModelSource, () => setModelSource(null));
    listTunings().then(setStudies, () => setStudies([]));
    if (!given) listRuns().then((all) => setRuns(all.filter((r) => r.state === "done")), fail("Could not load the runs."));
  }, [given, loadPlans]);

  useEffect(() => {
    // The list straight away; again with the run's verdicts once a run is picked.
    listSelfHostedModels(source?.runId).then((list) => {
      setModels(list);
      // Prefer a model the run found safe to swap.
      const best = list.find((m) => m.run_verdict === "safe_to_swap") ?? list.find((m) => m.run_verdict) ?? list[0];
      setModel(best?.model ?? "");
    }, fail("Could not load the models."));
  }, [source]);

  async function pickRun(id: string) {
    if (!id) return setSource(undefined);
    try {
      const run = await getRun(id);
      setSource({ uploadId: run.upload_id, component: run.component, runId: run.id });
    } catch (e) {
      fail("Could not open that run.")(e);
    }
  }

  const problem =
    !source ? "Pick a finished run first."
    : !model ? "Pick a model."
    : costCap !== "" && !(Number(costCap) > 0) ? "The monthly cost cap must be more than 0 (or left empty)."
    : !(Number(slack) >= 0.5 && Number(slack) <= 5) ? "The latency allowance must be between 0.5 and 5."
    : !(Number.isInteger(Number(sample)) && Number(sample) >= 0 && Number(sample) <= 5000) ? "Keep between 0 and 5000 requests for the replay."
    : null;

  async function make() {
    if (!source || problem) return;
    setBusy(true);
    setError(null);
    try {
      onOpen(
        await createServingPlan({
          upload_id: source.uploadId, component: source.component, model, run_id: source.runId ?? null,
          gpu_report_id: gpuReport || null, max_monthly_cost_usd: costCap === "" ? null : Number(costCap),
          latency_slack: Number(slack), replay_sample: Number(sample),
        }),
      );
    } catch (e) {
      fail("Could not make the plan.")(e);
    } finally {
      setBusy(false);
    }
  }

  async function remove(id: string) {
    try {
      await deleteServingPlan(id);
      setConfirming(null);
      await loadPlans();
    } catch (e) {
      fail("Could not delete the plan.")(e);
    }
  }

  return (
    <main>
      <section aria-labelledby="plan-h">
        <h2 id="plan-h">Plan self-hosting{source ? ` for ${source.component}` : ""}</h2>
        <p className="section-note">
          Size a self-hosted vLLM deployment of an open model for this component&rsquo;s traffic: GPU type and count, monthly cost next to
          today&rsquo;s bill, and starting vLLM settings with the reason for each. Every figure is an estimate; tuning on our GPUs verifies it.
        </p>

        <form className="card form" onSubmit={(e) => { e.preventDefault(); void make(); }}>
          {!given && (
            <label>
              Finished run
              <select value={source?.runId ?? ""} onChange={(e) => void pickRun(e.target.value)}>
                <option value="">Choose a run…</option>
                {runs?.map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.component}, {formatDate(r.started_at)}
                  </option>
                ))}
              </select>
              <span className="hint">The run gives today&rsquo;s latency and cost, and its verdict on each model it tried.</span>
            </label>
          )}

          <label>
            Model to self-host
            {modelSource && <span className="hint">{describeSource(modelSource)}</span>}
            <ModelPicker
              models={models}
              value={model}
              onChange={setModel}
              filter={filter}
              onFilter={(next) => {
                setFilter(next);
                // Keep a choice the filter still shows; otherwise take the first one it shows.
                const shown = models ? groupModels(models, next).flatMap((g) => g.models) : [];
                if (!shown.some((m) => m.model === model)) setModel(shown[0]?.model ?? "");
              }}
              withheld={withheld}
            />
            {models?.find((m) => m.model === model && m.run_verdict === "do_not_swap") && (
              <span className="hint">The run found this model not good enough for this traffic; tuning can&rsquo;t change that.</span>
            )}
          </label>

          <label>
            GPUs
            <select value={gpuReport} onChange={(e) => setGpuReport(e.target.value)}>
              <option value="">Ours: the cheapest priced GPU that fits</option>
              {gpuReports.map((g) => (
                <option key={g.id} value={g.id}>
                  Yours: {g.hostname} ({g.gpu_count} × {g.gpu_names.join(", ")})
                </option>
              ))}
            </select>
            <span className="hint">With your GPU report, the plan uses your GPU type and starts from your current vLLM settings.</span>
          </label>

          <label>
            Most to spend a month (USD, optional)
            <input type="number" min="0" step="1" value={costCap} onChange={(e) => setCostCap(e.target.value)} />
          </label>

          <label>
            Latency allowance
            <input type="number" min="0.5" max="5" step="0.1" value={slack} onChange={(e) => setSlack(e.target.value)} />
            <span className="hint">Tuning keeps p95 latency within today&rsquo;s times this: 1.0 means no slower than now.</span>
          </label>

          <label>
            Requests kept for the tuning replay
            <input type="number" min="0" max="5000" step="1" value={sample} onChange={(e) => setSample(e.target.value)} />
            <span className="hint">
              These recorded prompts stay on this server, readable by it only, and are deleted with the plan or the upload. Nothing is sent
              anywhere yet.
            </span>
          </label>

          {error && <p className="error" role="alert">{error}</p>}
          {problem && !error && <p className="hint">{problem}</p>}

          <div className="actions">
            <button type="submit" className="btn primary" disabled={problem !== null || busy}>
              {busy ? "Sizing…" : "Make the plan"}
            </button>
          </div>
        </form>
      </section>

      <section aria-labelledby="plans-h">
        <h2 id="plans-h">Earlier plans</h2>
        {plans === null && !error && <p className="muted-text">Loading…</p>}
        {plans?.length === 0 && <p className="empty">None yet.</p>}
        {plans && plans.length > 0 && (
          <div className="card table-wrap">
            <table>
              <thead>
                <tr>
                  <th scope="col">Component</th>
                  <th scope="col">Model</th>
                  <th scope="col">GPUs</th>
                  <th scope="col">Cost a month</th>
                  <th scope="col">Latest study</th>
                  <th scope="col">Created</th>
                  <th scope="col"><span className="visually-hidden">Actions</span></th>
                </tr>
              </thead>
              <tbody>
                {plans.map((p) => (
                  <tr key={p.id} style={{ cursor: "default" }}>
                    <th scope="row">
                      <button type="button" className="link" onClick={() => onOpen(p)}>
                        {p.component}
                      </button>
                      {p.incumbent && <span className="sub">today: {p.incumbent}</span>}
                    </th>
                    <td>{p.model}</td>
                    <td>{p.gpu ? `${p.gpu_count} × ${p.gpu}` : "none chosen"}</td>
                    <td>{p.monthly_cost ? formatEstimate(p.monthly_cost) : "—"}</td>
                    <td>
                      {(() => {
                        const latest = studies.find((s) => s.plan_id === p.id); // newest first
                        if (!latest) return "none yet";
                        return onOpenStudy ? (
                          <button type="button" className="link" onClick={() => onOpenStudy(latest)}>
                            {studyState(latest)}
                          </button>
                        ) : (
                          studyState(latest)
                        );
                      })()}
                    </td>
                    <td>{formatDate(p.created_at)}</td>
                    <td className="num">
                      {confirming === p.id ? (
                        <>
                          <span className="fineprint">Delete the plan and its kept prompts? </span>
                          <button type="button" className="btn danger" onClick={() => void remove(p.id)}>
                            Delete
                          </button>{" "}
                          <button type="button" className="btn" onClick={() => setConfirming(null)}>
                            Keep
                          </button>
                        </>
                      ) : (
                        <button type="button" className="btn" onClick={() => setConfirming(p.id)}>
                          Delete
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
      {onOpenStudy && <StudiesList onOpen={onOpenStudy} />}
    </main>
  );
}
