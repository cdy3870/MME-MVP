// Self-hosting plans (MOD-139), mirrored by hand from src/migration_eval/server/models.py
// (SelfHostedModel, ServingPlanRequest, ServingPlanInfo, ServingPlan) and the sizing models in
// src/migration_eval/gpu/sizing.py (StudyPlan and what it holds). Keep them in step.

import type { Estimate } from "./gpu-types";

export interface SelfHostedModel {
  model: string; // Hugging Face id of what vLLM serves, e.g. "Qwen/Qwen3-8B-FP8"
  parameters_b: number;
  max_context: number;
  // From the model repository (MR-8); null from the hand-written list.
  family?: string | null; // the model the variant belongs to (its root repo)
  name?: string | null; // the model's display name, e.g. "Qwen3-8B"
  role?: string | null; // base, instruct, quantized, fine-tune
  precision?: string | null; // bf16, fp8, awq-int4, ...
  license?: string | null;
  tool_support?: boolean | null;
  run_candidate: string | null; // with ?run_id=, the run's candidate for this model, e.g. "together/Qwen/Qwen3-8B"
  run_verdict: string | null;
  run_agreement: number | null;
}

/** Where the self-hosting models come from, and how current they are (MR-8). */
export interface ModelSource {
  kind: "repository" | "list"; // the model repository, or catalog/self_hosted_models.yaml
  models: number;
  withheld: number;
  synced_at: string | null;
  extracted_at: string | null;
}

/** A synced variant that isn't offered, and why (MR-8). */
export interface WithheldModel {
  model: string;
  family: string;
  reasons: string[];
}

export interface ServingPlanRequest {
  upload_id: string;
  component: string;
  model: string;
  run_id?: string | null;
  gpu_report_id?: string | null;
  max_monthly_cost_usd?: number | null;
  latency_slack?: number; // the tuning limit: today's p95 latency times this
  replay_sample?: number; // recorded requests kept for the tuning replay
}

export interface ServingPlanInfo {
  id: string;
  created_at: string;
  upload_id: string;
  component: string;
  model: string;
  run_id: string | null;
  gpu_report_id: string | null;
  gpu: string | null;
  gpu_count: number | null;
  monthly_cost: Estimate | null;
  monthly_savings: Estimate | null;
  incumbent: string | null;
  replay_requests: number;
}

export interface TrafficProfile {
  requests: number;
  prompt_tokens_p50: number;
  prompt_tokens_p99: number;
  prompt_tokens_max: number;
  output_tokens_p50: number | null;
  output_tokens_max: number | null;
  output_tokens_requested_max: number | null;
  peak_concurrency: number;
  prefix_hit_share: number | null; // null without a tokenizer
  length_sources: Record<string, number>; // "run", "tokenizer", "scaled usage", "usage (unscaled)"
  missing: string[];
}

export interface ModelFacts {
  name: string;
  parameters_b: number;
  bytes_per_parameter: number;
  layers: number;
  kv_heads: number;
  head_dim: number;
  max_context: number;
}

export interface GpuPrice {
  gpu: string;
  match: string[];
  hourly_usd_low: number;
  hourly_usd_high: number;
  memory_gib: number;
  as_of: string;
  source_url: string;
}

/** vLLM settings (the GPU-4 ServingSettings); null = not set, vLLM's default applies. */
export interface ServingSettings {
  max_model_len: number | null;
  max_num_seqs: number | null;
  gpu_memory_utilization: number | null;
  max_num_batched_tokens: number | null;
  tensor_parallel_size: number | null;
  dtype: string | null;
  quantization: string | null;
  kv_cache_dtype: string | null;
  enable_prefix_caching: boolean | null;
  enable_chunked_prefill: boolean | null;
  [other: string]: unknown;
}

export interface ServingSizing {
  gpu: GpuPrice | null; // null when nothing priced fits
  count: number | null;
  monthly_cost: Estimate | null;
  weights_gib: number;
  kv_cache_gib: Estimate;
  settings: ServingSettings;
  reasons: Record<string, string>; // setting -> why
  missing: string[];
}

export interface IncumbentTargets {
  provider: string;
  model: string;
  latency_p50_s: number | null;
  latency_p95_s: number | null;
  latency_calls: number;
  cost_per_request_usd: number | null;
  target: string | null;
  target_verdict: string | null;
  target_agreement: number | null;
  notes: string[];
}

export interface StudyPlan {
  component: string;
  traffic: TrafficProfile;
  model: ModelFacts;
  sizing: ServingSizing;
  incumbent: IncumbentTargets | null;
  incumbent_monthly_cost: Estimate | null;
  monthly_savings: Estimate | null;
  annual_savings: Estimate | null;
  current: ServingSettings | null; // the partner's settings, from their GPU report
  context: Record<string, unknown>; // the tuner's context.json
  study_inputs: Record<string, unknown>; // blocks for the tuner's study YAML
}

export interface ServingPlan {
  info: ServingPlanInfo;
  plan: StudyPlan;
}
