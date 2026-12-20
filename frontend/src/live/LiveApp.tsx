import { useEffect, useState } from "react";
import type { Report } from "../../../ts/report.v0";
import { ReportHeader, ReportView } from "../components/ReportView";
import { urlParams } from "../theme";
import { GpuReportView } from "../components/GpuReportView";
import { PlanView } from "../components/PlanView";
import { TuningReportView } from "../components/TuningReportView";
import { TUNING_EXAMPLES } from "../tuning-examples";
import { formatDate } from "../format";
import { ApiError, getGpuReport, getReport, getRun, getServingPlan, getTuning, getTuningReport } from "./api";
import type { RunStatus, RunSummary, UploadInfo } from "./api-types";
import { ConfigureScreen } from "./ConfigureScreen";
import type { GpuReport } from "./gpu-types";
import { GpuScreen } from "./GpuScreen";
import { GpuTuningPanel } from "./GpuTuningPanel";
import { PlanScreen, type PlanSource } from "./PlanScreen";
import type { ServingPlan } from "./plan-types";
import type { TuningReport, TuningStatus } from "./tuning-types";
import { TuningScreen } from "./TuningScreen";
import { VerifyPanel } from "./VerifyPanel";
import { RunScreen } from "./RunScreen";
import { RunsScreen } from "./RunsScreen";
import { UploadScreen } from "./UploadScreen";

// A run whose report is ready to read: finished, or stopped with what it had.
const READABLE = ["done", "cancelled"];

// Where the user is in the flow. The report step shows the existing viewer, so it does not change.
export type Step =
  | { name: "upload" }
  | { name: "configure"; upload: UploadInfo; component: string }
  | { name: "run"; run: RunStatus }
  | { name: "report"; run: RunStatus; report: Report }
  | { name: "runs" }
  | { name: "gpu" }
  | { name: "gpuReport"; id: string; report: GpuReport; createdAt?: string }
  | { name: "plan"; source?: PlanSource; gpuReportId?: string } // MOD-139: self-hosting plans
  | { name: "planView"; serving: ServingPlan }
  | { name: "tuning"; study: TuningStatus } // MOD-139: a study running (or ended without a report)
  | { name: "tuningReport"; report: TuningReport; example?: string; study?: TuningStatus }; // MOD-139

// Keep `?live=1` (and the theme) in the address bar, plus `?run=<id>` while a run is open,
// `?gpu=<id>` while a GPU report is, or `?plan=<id>` while a self-hosting plan is, so a refresh or a
// shared link comes back to the same place.
function setAddress(open?: { run?: string; gpu?: string; plan?: string; tuning?: string; study?: string; view?: string }) {
  const next = new URLSearchParams({ live: "1" });
  const theme = urlParams.get("theme");
  if (theme) next.set("theme", theme);
  if (open?.run) next.set("run", open.run);
  if (open?.gpu) next.set("gpu", open.gpu);
  if (open?.plan) next.set("plan", open.plan);
  if (open?.tuning) next.set("tuning", open.tuning);
  if (open?.study) next.set("study", open.study);
  if (open?.view) next.set("view", open.view);
  window.history.replaceState(null, "", `?${next.toString()}`);
}

/**
 * The live mode: upload an export, run it, read the report. Open it with `?live=1`; `?run=<id>` opens
 * a particular run (its report when it has one, its progress otherwise).
 */
export function LiveApp() {
  const [step, setStep] = useState<Step>({ name: "upload" });
  const [error, setError] = useState<string | null>(null);

  async function openRun(id: string) {
    try {
      const run = await getRun(id);
      if (run.has_report && READABLE.includes(run.state)) {
        setStep({ name: "report", run, report: await getReport(id) });
      } else {
        setStep({ name: "run", run });
      }
      setAddress({ run: id });
      setError(null);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Could not open that run.");
      setStep({ name: "upload" });
      setAddress();
    }
  }

  async function openGpuReport(id: string, createdAt?: string) {
    try {
      setStep({ name: "gpuReport", id, report: await getGpuReport(id), createdAt });
      setAddress({ gpu: id });
      setError(null);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Could not open that GPU report.");
      setStep({ name: "gpu" });
      setAddress();
    }
  }

  async function openPlan(id: string) {
    try {
      setStep({ name: "planView", serving: await getServingPlan(id) });
      setAddress({ plan: id });
      setError(null);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Could not open that plan.");
      setStep({ name: "plan" });
      setAddress();
    }
  }

  // A study: its report once it has one, its progress otherwise.
  async function openTuning(id: string) {
    try {
      const study = await getTuning(id);
      if (study.state === "done" && study.has_report) {
        setStep({ name: "tuningReport", report: await getTuningReport(id), study });
      } else {
        setStep({ name: "tuning", study });
      }
      setAddress({ study: id });
      setError(null);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Could not open that study.");
      setStep({ name: "plan" });
      setAddress();
    }
  }

  useEffect(() => {
    const run = urlParams.get("run");
    const gpu = urlParams.get("gpu");
    const plan = urlParams.get("plan");
    const tuning = urlParams.get("tuning");
    const study = urlParams.get("study");
    const view = urlParams.get("view"); // links to the pages without an id of their own
    const example = TUNING_EXAMPLES.find((e) => e.name === tuning);
    if (run) void openRun(run);
    else if (gpu) void openGpuReport(gpu);
    else if (plan) void openPlan(plan);
    else if (study) void openTuning(study);
    else if (view === "runs") go({ name: "runs" });
    else if (view === "selfhosting") go({ name: "plan" });
    else if (view === "gpu") go({ name: "gpu" });
    else if (example) {
      // Tuning reports come from tuning jobs (not built yet); until then, the bundled examples.
      setStep({ name: "tuningReport", report: example.report, example: example.name });
      setAddress({ tuning: example.name });
    } else setAddress();
  }, []);

  function go(next: Step) {
    setError(null);
    setStep(next);
    if (next.name === "run" || next.name === "report") setAddress({ run: next.run.id });
    else if (next.name === "gpuReport") setAddress({ gpu: next.id });
    else if (next.name === "planView") setAddress({ plan: next.serving.info.id });
    else if (next.name === "tuning") setAddress({ study: next.study.id });
    else if (next.name === "runs") setAddress({ view: "runs" });
    else if (next.name === "plan" && !next.source && !next.gpuReportId) setAddress({ view: "selfhosting" });
    else if (next.name === "gpu") setAddress({ view: "gpu" });
    else setAddress();
  }

  const navButtons = (
    <>
      <button type="button" className="btn" onClick={() => go({ name: "upload" })}>New upload</button>
      <button type="button" className="btn" onClick={() => go({ name: "runs" })}>Past runs</button>
      <button type="button" className="btn" onClick={() => go({ name: "gpu" })}>GPU report</button>
      <button type="button" className="btn" onClick={() => go({ name: "plan" })}>Self-hosting</button>
    </>
  );
  const nav = <div className="controls">{navButtons}</div>;

  return (
    <div className="page">
      {step.name === "report" ? (
        <ReportHeader report={step.report}>
          <div className="controls">
            {navButtons}
            <button
              type="button"
              className="btn primary"
              onClick={() => go({ name: "plan", source: { uploadId: step.run.upload_id, component: step.run.component, runId: step.run.id } })}
            >
              Plan self-hosting
            </button>
          </div>
        </ReportHeader>
      ) : step.name === "tuning" ? (
        <header className="top">
          <div>
            <p className="eyebrow">Tuning study{step.study.executor === "demo" ? " (demo)" : ""}</p>
            <h1>
              {step.study.component} on {step.study.model}
            </h1>
            <p className="meta">Started {formatDate(step.study.started_at)}.</p>
          </div>
          {nav}
        </header>
      ) : step.name === "tuningReport" ? (
        <header className="top">
          <div>
            <p className="eyebrow">Tuning report{step.example ? " (example)" : ""}</p>
            <h1>
              {step.report.study.model ?? step.report.study.name}
              {step.report.study.gpu ? ` on ${step.report.study.gpu.replace(" x ", " × ")}` : ""}
            </h1>
            <p className="meta">
              {step.report.counts.trials} trials, generated {formatDate(step.report.generated_at)}
              {step.report.today ? `, against ${step.report.today.provider}/${step.report.today.model} today` : ""}.
            </p>
          </div>
          {nav}
        </header>
      ) : step.name === "plan" || step.name === "planView" ? (
        <header className="top">
          <div>
            <p className="eyebrow">Self-hosting plan</p>
            <h1>{step.name === "planView" ? `${step.serving.info.component} on ${step.serving.info.model}` : "Run it yourself"}</h1>
            <p className="meta">
              {step.name === "planView"
                ? `Sized ${formatDate(step.serving.info.created_at)}${step.serving.info.incumbent ? `, against ${step.serving.info.incumbent} today` : ""}. Estimates until tuning verifies them.`
                : "Size a vLLM deployment of an open model for a component's traffic, and compare it with today's bill."}
            </p>
          </div>
          {nav}
        </header>
      ) : step.name === "gpu" || step.name === "gpuReport" ? (
        <header className="top">
          <div>
            <p className="eyebrow">GPU report</p>
            <h1>{step.name === "gpuReport" ? step.report.hostname : "Your GPU serving setup"}</h1>
            <p className="meta">
              {step.name === "gpuReport"
                ? `${step.report.assessment.gpu_count} GPU${step.report.assessment.gpu_count === 1 ? "" : "s"}${step.createdAt ? `, report built ${formatDate(step.createdAt)}` : ""}`
                : "Performance, configuration changes and cost, from one capture on your GPU machine."}
            </p>
          </div>
          {nav}
        </header>
      ) : (
        <header className="top">
          <div>
            <p className="eyebrow">Model migration</p>
            <h1>Evaluate a model swap</h1>
            <p className="meta">Upload your logged calls, replay them against other models, and read the report.</p>
          </div>
          {nav}
        </header>
      )}

      {error && <p className="error" role="alert">{error}</p>}

      {step.name === "upload" && (
        <UploadScreen onChoose={(upload, component) => go({ name: "configure", upload, component })} />
      )}
      {step.name === "configure" && (
        <ConfigureScreen
          upload={step.upload}
          component={step.component}
          onStarted={(run) => go({ name: "run", run })}
          onBack={() => go({ name: "upload" })}
        />
      )}
      {step.name === "run" && <RunScreen key={step.run.id} run={step.run} onViewReport={(run) => void openRun(run.id)} />}
      {step.name === "runs" && (
        <RunsScreen onOpen={(run: RunSummary) => void openRun(run.id)} onBack={() => go({ name: "upload" })} onOpenStudy={(study) => void openTuning(study.id)} />
      )}
      {step.name === "gpu" && <GpuScreen onOpen={(info) => void openGpuReport(info.id, info.created_at)} />}
      {step.name === "gpuReport" && (
        <GpuReportView report={step.report}>
          <GpuTuningPanel
            reportId={step.id}
            onPlan={() => go({ name: "plan", gpuReportId: step.id })}
            onOpenStudy={(study) => void openTuning(study.id)}
          />
        </GpuReportView>
      )}
      {step.name === "plan" && (
        <PlanScreen
          key={step.source?.runId ?? step.gpuReportId ?? "any"}
          source={step.source}
          gpuReportId={step.gpuReportId}
          onOpen={(info) => void openPlan(info.id)}
          onOpenStudy={(study) => void openTuning(study.id)}
        />
      )}
      {step.name === "planView" && (
        <PlanView
          serving={step.serving}
          verify={(byHand) => (
            <VerifyPanel
              plan={step.serving.info}
              byHand={byHand}
              onStarted={(study) => go({ name: "tuning", study })}
              onOpen={(study) => void openTuning(study.id)}
            />
          )}
        />
      )}
      {step.name === "tuning" && <TuningScreen key={step.study.id} study={step.study} onViewReport={(study) => void openTuning(study.id)} />}
      {step.name === "tuningReport" && <TuningReportView report={step.report} />}
      {step.name === "report" && (
        <>
          {step.run.state === "cancelled" && <p className="notice">This run was stopped early, so candidates that had not finished are marked &ldquo;insufficient data&rdquo;.</p>}
          <ReportView report={step.report} />
        </>
      )}
    </div>
  );
}
