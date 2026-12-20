// The tuning report (MOD-139): tuning_report.json, written by the tuner next to its results
// (tuner/auto_tune_vllm/reporting/tuning_report.py). Mirrored by hand; keep them in step.

import type { Estimate } from "./gpu-types";
import type { IncumbentTargets } from "./plan-types";

export type MetricKey =
  | "ttft_p50_ms" | "ttft_p95_ms" | "itl_p50_ms" | "latency_p95_s" | "latency_p99_s" | "output_tok_per_s"
  | "requests_per_s" | "kv_cache_max" | "preemptions" | "prefix_hit_rate" | "gpu_util_mean"
  | "requests_refused" | "agreement" | "startup_s";

export interface TuningRow {
  label: string; // "baseline", "baseline (repeat 2)", a starting point's name, "best found"
  trial: number;
  feasible: boolean;
  values: Partial<Record<MetricKey, number | null>>;
  gains_pct: Partial<Record<MetricKey, number | null>>; // positive = better
  params: Record<string, unknown>;
  note: string;
}

export interface RecommendedSetting {
  name: string; // search-space name, e.g. "max_num_seqs"
  value: unknown;
  flag: string | null; // "--max-num-seqs 128"; null = vLLM's default
  started: unknown; // the starting point's value
  changed: boolean;
  source: "starting point" | "rule" | "search";
  why: string;
  current?: unknown; // what the partner runs today (when the plan had their GPU report)
}

export interface Recommendation {
  label: string;
  trial: number;
  from: string | null; // the starting point it is compared with
  has_current?: boolean; // the partner's current settings are known
  settings: RecommendedSetting[];
  flags: string[];
}

export interface ConfirmedMetric {
  mean: number;
  min: number;
  max: number;
  n: number;
}

export interface Confirmation {
  label: string;
  runs: number;
  ran: number;
  feasible: number;
  metrics: Partial<Record<"output_tok_per_s" | "latency_p95_s" | "ttft_p95_ms", ConfirmedMetric | null>>;
  gains: Partial<Record<"output_tok_per_s" | "latency_p95_s" | "ttft_p95_ms", { gain_pct: number; real: boolean | null }>>;
}

export interface TrailStep {
  trial: number;
  rule: string;
  change: string;
  parent: number | null;
  symptoms: Record<string, number>;
  kept: boolean | null; // null: not judged yet
  reasons: string[];
  gain: number | null; // predicted
  moved: Record<string, [number | null, number | null]>;
}

export interface TrialPoint {
  num: number;
  kind: "baseline" | "rerun" | "starting point" | "search";
  label: string;
  status: string; // "feasible", "broke <limit>", "failed", "pruned"
  feasible: boolean;
  objective: number | null;
  output_tok_per_s: number | null;
  latency_p95_s: number | null;
  params: Record<string, unknown>;
  [metric: string]: unknown;
}

export interface TuningReport {
  schema_version: "tuning-v0";
  generated_at: string;
  study: {
    name: string;
    direction: string;
    model?: string | null;
    objective?: string | null;
    limits?: { name: string; metric: string; max: number | null; min: number | null }[];
    benchmark?: { type: string | null; replay_speed: number | null; max_seconds: number | null };
    gpu?: string | null; // "1 x L40 48GB"
  };
  today: IncumbentTargets | null;
  costs: { self_hosted_monthly: Estimate | null; today_monthly: Estimate | null; gpu: string | null; gpu_count: number | null } | null;
  counts: { trials: number; feasible: number; infeasible: number; failed: number; pruned: number };
  quality: { noise_floor: number | null };
  rows: TuningRow[];
  recommendation: Recommendation | null;
  confirmation: Confirmation[];
  decision_trail: TrailStep[];
  rule_scorecard: Record<string, { trials: number; kept: number; reverted: number; not_judged: number }>;
  findings: { rule: string; trial: number; values: Record<string, number>; why: string }[];
  frozen: Record<string, unknown>;
  points: TrialPoint[];
  front: number[];
  notes: string[];
}

/** A light guard for a tuning report loaded from disk or the API. */
export function looksLikeTuningReport(value: unknown): value is TuningReport {
  const r = value as Partial<TuningReport> | null;
  return !!r && typeof r === "object" && r.schema_version === "tuning-v0" && Array.isArray(r.rows) && Array.isArray(r.points);
}

// --- the study as it runs (src/migration_eval/server/models.py: TuningStatus) ----------------

export type TuningState = "running" | "cancelling" | "done" | "failed" | "cancelled";
export type TuningPhase = "baselines" | "starting points" | "rules" | "search" | "confirmation" | "done";

export interface TuningExecutorInfo {
  available: boolean;
  kind: "local" | "demo" | null;
  note: string;
}

export interface TuningRequest {
  plan_id: string;
  n_trials?: number;
  max_rule_trials?: number;
  confirmed: boolean;
}

export interface CurrentTrial {
  trial: number;
  kind: "baseline" | "starting point" | "rule" | "search" | "rerun";
  label: string;
  params: Record<string, unknown>;
}

/** A finished trial, compactly (the tuner's progress file). */
export interface FinishedTrial {
  num: number;
  kind: "baseline" | "rerun" | "starting point" | "search";
  label: string;
  status: string; // "feasible", "broke <limit>", "failed", "pruned"
  feasible: boolean;
  output_tok_per_s: number | null;
  latency_p95_s: number | null;
  ttft_p95_ms: number | null;
}

export interface TuningStatus {
  id: string;
  plan_id: string;
  component: string;
  model: string;
  executor: "local" | "demo";
  state: TuningState;
  phase: TuningPhase | null;
  trials_done: number;
  trials_total: number | null;
  reruns_done: number | null;
  reruns_total: number | null;
  current: CurrentTrial[];
  trail: TrailStep[];
  trials: FinishedTrial[]; // what has run so far
  started_at: string;
  finished_at: string | null;
  est_minutes: number | null;
  error: string | null;
  has_report: boolean;
}
