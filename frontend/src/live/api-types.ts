// The server's request and response shapes, mirrored by hand from src/migration_eval/server/models.py.
// FastAPI publishes the real ones at /api/openapi.json, so these can be generated from that instead
// (an open decision); keep the two in step until then. The report itself uses ../../../ts/report.v0.

export type RunState = "queued" | "running" | "cancelling" | "done" | "failed" | "cancelled";
export type Tier = "smoke" | "full";

export interface ProviderStatus {
  name: string; // "openai", "anthropic", "gemini"
  key_variable: string; // the environment variable the server reads, e.g. "ANTHROPIC_API_KEY"
  key_configured: boolean; // never the key itself
  key_source: "environment" | "secret"; // the server's environment, or the partner's secret (AWS Batch)
  key_secret: string | null; // the secret's name when key_source is "secret"
}

export interface ComponentInfo {
  name: string;
  records: number;
  replay_grade: number;
  incumbent_provider: string | null;
  incumbent_model: string | null;
}

export interface UploadInfo {
  id: string;
  filename: string;
  size_bytes: number;
  record_count: number;
  first_started_at: string | null;
  last_started_at: string | null;
  components: ComponentInfo[];
}

export interface RunRequest {
  upload_id: string;
  component: string;
  tier: Tier;
  spending_cap_usd: number;
  allow: string[]; // at least one provider
  cost_cap_usd: number | null;
  replay_speed: number; // 1 is the logged pace; higher compresses the gaps (latency is only comparable at 1)
  confirmed: boolean; // true only after the user has seen what will be sent and where
  judge: boolean; // EVL-9: Claude labels every output's correctness (needs ANTHROPIC_API_KEY on the server)
  judge_rubric: string | null; // the component's own rubric for the judge
  judge_provider: string; // "anthropic", or "openrouter" for a judge outside the candidates' model family
  judge_model: string | null; // required unless anthropic (its pinned judge)
  judge_agreement: boolean; // the judge also decides agreement (EVL-5); false: identical text
}

export interface RunStatus {
  id: string;
  upload_id: string;
  component: string;
  state: RunState;
  // "prepare", "candidates", "baseline", "candidate <provider>/<model>", "report"; on AWS Batch,
  // first "waiting for a machine" and "starting the worker"
  stage: string | null;
  stages_done: string[];
  spent_usd: number | null; // read live while the run is going
  calls_done: number | null; // replayed requests of the current stage (baseline or a candidate)
  calls_total: number | null; // null in stages that replay nothing
  spending_cap_usd: number | null;
  started_at: string;
  finished_at: string | null;
  error: string | null;
  has_report: boolean;
  batch_job_id: string | null; // set when the run executes as an AWS Batch job
}

export interface RunSummary {
  id: string;
  component: string;
  state: RunState;
  started_at: string;
  verdicts: Record<string, number> | null;
}
