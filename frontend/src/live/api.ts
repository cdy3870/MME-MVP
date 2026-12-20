// The browser's side of the server's API (see src/migration_eval/server/app.py for the routes).
// Every call goes to a relative /api path: the Vite dev server proxies it to the Python server, and a
// built frontend is served by that same server, so there is one origin and no CORS.

import type { Report } from "../../../ts/report.v0";
import type { ProviderStatus, RunRequest, RunStatus, RunSummary, UploadInfo } from "./api-types";
import type { GpuReport, GpuReportInfo } from "./gpu-types";
import type { ModelSource, SelfHostedModel, ServingPlan, ServingPlanInfo, ServingPlanRequest, WithheldModel } from "./plan-types";
import type { TuningExecutorInfo, TuningReport, TuningRequest, TuningStatus } from "./tuning-types";

/** A failed request. `message` is the server's `detail`, already worded for the user. */
export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

// The one place requests are made: send `init`, return the parsed JSON, and on a non-2xx answer throw
// an ApiError built from the body's `detail` (fall back to the status text when there is none). A 204
// has no body. Nothing but the path and the user's own input goes into a request.
async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch {
    throw new ApiError("Could not reach the server. Is `migration-eval serve` running?", 0);
  }

  if (!response.ok) {
    let message = response.statusText || `The request failed (${response.status}).`;
    try {
      const body: { detail?: unknown } = await response.json();
      if (typeof body.detail === "string") {
        message = body.detail;
      } else if (Array.isArray(body.detail)) {
        // FastAPI's own validation errors: a list of {loc, msg}
        message = body.detail.map((d: { loc?: unknown[]; msg?: string }) => `${(d.loc ?? []).slice(1).join(".")}: ${d.msg ?? "invalid"}`).join("; ");
      }
    } catch {
      // not JSON: keep the status text
    }
    throw new ApiError(message, response.status);
  }

  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

const post = (body?: unknown): RequestInit => ({
  method: "POST",
  headers: { "content-type": "application/json" },
  body: body === undefined ? undefined : JSON.stringify(body),
});

/** GET /api/providers: which providers have a key set on the server. */
export const getProviders = (): Promise<ProviderStatus[]> => request("/api/providers");

/** POST /api/uploads with the file as multipart form data. Rejects with the reason when the archive is refused. */
export function uploadArchive(file: File): Promise<UploadInfo> {
  const form = new FormData();
  form.append("file", file);
  return request("/api/uploads", { method: "POST", body: form }); // the browser sets the multipart boundary
}

/** GET /api/uploads/{id}. */
export const getUpload = (id: string): Promise<UploadInfo> => request(`/api/uploads/${id}`);

/** DELETE /api/uploads/{id}. */
export const deleteUpload = (id: string): Promise<void> => request(`/api/uploads/${id}`, { method: "DELETE" });

/** POST /api/runs. The server refuses it unless `confirmed` is true. */
export const startRun = (body: RunRequest): Promise<RunStatus> => request("/api/runs", post(body));

/** GET /api/runs: past runs, newest first. */
export const listRuns = (): Promise<RunSummary[]> => request("/api/runs");

/** GET /api/runs/{id}: poll this while a run is queued, running or cancelling. */
export const getRun = (id: string): Promise<RunStatus> => request(`/api/runs/${id}`);

/** POST /api/runs/{id}/cancel. */
export const cancelRun = (id: string): Promise<RunStatus> => request(`/api/runs/${id}/cancel`, post());

/** GET /api/runs/{id}/report: the report the viewer draws. */
export const getReport = (id: string): Promise<Report> => request(`/api/runs/${id}/report`);

/** DELETE /api/runs/{id}: removes the run and its report from the server. */
export const deleteRun = (id: string): Promise<void> => request(`/api/runs/${id}`, { method: "DELETE" });

/**
 * POST /api/gpu/reports with gpu_profile.json as multipart form data; the server builds and stores the
 * GPU report. `uploadId` (an export already uploaded) lets the costs use its token counts.
 */
export function uploadGpuProfile(file: File, uploadId?: string): Promise<GpuReportInfo> {
  const form = new FormData();
  form.append("file", file);
  if (uploadId) form.append("upload_id", uploadId);
  return request("/api/gpu/reports", { method: "POST", body: form });
}

/** GET /api/gpu/reports: stored GPU reports, newest first. */
export const listGpuReports = (): Promise<GpuReportInfo[]> => request("/api/gpu/reports");

/** GET /api/gpu/reports/{id}. */
export const getGpuReport = (id: string): Promise<GpuReport> => request(`/api/gpu/reports/${id}`);

/** DELETE /api/gpu/reports/{id}. */
export const deleteGpuReport = (id: string): Promise<void> => request(`/api/gpu/reports/${id}`, { method: "DELETE" });

// --- MOD-139: self-hosting plans ---------------------------------------------------------------

/** GET /api/self-hosted-models; with a run, each model carries the run's verdict on it. */
export const listSelfHostedModels = (runId?: string): Promise<SelfHostedModel[]> =>
  request(`/api/self-hosted-models${runId ? `?run_id=${encodeURIComponent(runId)}` : ""}`);

/** GET /api/self-hosted-models/source: the model repository or the hand-written list, and how current (MR-8). */
export const getModelSource = (): Promise<ModelSource> => request("/api/self-hosted-models/source");

/** GET /api/self-hosted-models/withheld: synced variants that aren't offered, and why (MR-8). */
export const listWithheldModels = (): Promise<WithheldModel[]> => request("/api/self-hosted-models/withheld");

/** POST /api/serving-plans: size a self-hosted deployment and store the plan. */
export const createServingPlan = (body: ServingPlanRequest): Promise<ServingPlanInfo> => request("/api/serving-plans", post(body));

/** GET /api/serving-plans: stored plans, newest first. */
export const listServingPlans = (): Promise<ServingPlanInfo[]> => request("/api/serving-plans");

/** GET /api/serving-plans/{id}. */
export const getServingPlan = (id: string): Promise<ServingPlan> => request(`/api/serving-plans/${id}`);

/** DELETE /api/serving-plans/{id} (its replay workload with it). */
export const deleteServingPlan = (id: string): Promise<void> => request(`/api/serving-plans/${id}`, { method: "DELETE" });

// --- MOD-139: tuning studies --------------------------------------------------------------------

/** GET /api/tuning/executor: can this server run a study, and where (a GPU here, or a demo). */
export const getTuningExecutor = (): Promise<TuningExecutorInfo> => request("/api/tuning/executor");

/** POST /api/tuning: start verifying a plan on a GPU. */
export const startTuning = (body: TuningRequest): Promise<TuningStatus> => request("/api/tuning", post(body));

/** GET /api/tuning: every study, newest first. */
export const listTunings = (): Promise<TuningStatus[]> => request("/api/tuning");

/** GET /api/tuning/{id}: phase, trials, the trial running, the decision trail so far. */
export const getTuning = (id: string): Promise<TuningStatus> => request(`/api/tuning/${id}`);

/** POST /api/tuning/{id}/cancel. */
export const cancelTuning = (id: string): Promise<TuningStatus> => request(`/api/tuning/${id}/cancel`, post());

/** GET /api/tuning/{id}/report: the tuning report, once the study has one. */
export const getTuningReport = (id: string): Promise<TuningReport> => request(`/api/tuning/${id}/report`);

/** DELETE /api/tuning/{id}. */
export const deleteTuning = (id: string): Promise<void> => request(`/api/tuning/${id}`, { method: "DELETE" });
