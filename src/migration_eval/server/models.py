"""The API's request and response shapes: the contract between the server and the screens.

`frontend/src/live/api-types.ts` mirrors these by hand for now. FastAPI publishes them as an
OpenAPI document at /openapi.json, so the TypeScript side can be generated from that instead;
that is an open decision, and the reason these are plain, simple models.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from migration_eval.gpu.labels import Estimate
from migration_eval.gpu.sizing import StudyPlan

RunState = Literal["queued", "running", "cancelling", "done", "failed", "cancelled"]
Tier = Literal["smoke", "full"]


class ApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a misspelt field is an error, not silently ignored


class ProviderStatus(ApiModel):
    name: str  # "openai", "anthropic", "gemini"
    key_variable: str  # the environment variable the server reads, e.g. "ANTHROPIC_API_KEY"
    key_configured: bool  # never the key itself
    # Where the key is kept: the server's environment (local runs), or the partner's Secrets
    # Manager secret (runs on AWS Batch), named in key_secret.
    key_source: Literal["environment", "secret"] = "environment"
    key_secret: str | None = None


class ComponentInfo(ApiModel):
    name: str
    records: int
    replay_grade: int
    incumbent_provider: str | None = None
    incumbent_model: str | None = None


class UploadInfo(ApiModel):
    id: str
    filename: str  # shown to the user only; never used as a path
    size_bytes: int
    record_count: int
    first_started_at: datetime | None = None
    last_started_at: datetime | None = None
    components: list[ComponentInfo]


class RunRequest(ApiModel):
    upload_id: str
    component: str
    tier: Tier = "smoke"
    spending_cap_usd: float = Field(gt=0)
    allow: list[str] = Field(min_length=1)  # providers candidates may be called on; none is refused
    cost_cap_usd: float | None = Field(default=None, gt=0)
    # 1 replays at the logged pace, so a week of logged traffic takes a week. A higher number
    # compresses the gaps between requests; latency is only comparable at 1 (see run.RunConfig).
    replay_speed: float = Field(default=1.0, gt=0)
    # The UI sets this only after the user has seen what will be sent and to which providers.
    # A request without it is refused, exactly as the CLI refuses to start without confirmation.
    confirmed: bool


class RunStatus(ApiModel):
    id: str
    upload_id: str
    component: str
    state: RunState
    stage: str | None = None  # "prepare", "candidates", "baseline", "candidate <provider>/<model>", "report"
    stages_done: list[str] = []
    spent_usd: float | None = None  # read live from the run's spend meter while it is going
    # Replayed requests of the current stage (the baseline or a candidate), while it is going;
    # None in stages that replay nothing. Early stopping can end a candidate below the total.
    calls_done: int | None = None
    calls_total: int | None = None
    spending_cap_usd: float | None = None
    started_at: datetime
    finished_at: datetime | None = None
    error: str | None = None  # why a run failed, in words the user can act on
    has_report: bool = False
    batch_job_id: str | None = None  # set when the run executes as an AWS Batch job


class RunSummary(ApiModel):
    """One row of the list of past runs."""

    id: str
    component: str
    state: RunState
    started_at: datetime
    verdicts: dict[str, int] | None = None  # e.g. {"safe_to_swap": 1, "do_not_swap": 2}, once done


class GpuReportInfo(ApiModel):
    """One stored GPU report (GPU-5 to GPU-9), built from an uploaded gpu_profile.json."""

    id: str
    filename: str  # shown to the user only; never used as a path
    hostname: str
    created_at: datetime
    gpu_count: int
    gpu_names: list[str]  # distinct models, e.g. ["NVIDIA H100 80GB HBM3"]
    recommendations: int
    has_costs: bool
    upload_id: str | None = None  # the export whose token counts priced cost per million tokens, if one was picked


# --- MOD-139: self-hosting plans (static sizing; tuning comes later) -----------------------


class SelfHostedModel(ApiModel):
    """An open-weight model a plan can be made for: from the model repository (MR-8, `serve
    --model-repository`), one entry per variant; else from catalog/self_hosted_models.yaml."""

    model: str  # Hugging Face id of what vLLM serves, e.g. "Qwen/Qwen3-8B-FP8"
    parameters_b: float
    max_context: int
    # From the model repository (None from the hand-written list):
    family: str | None = None  # the model the variant belongs to (its root repo)
    name: str | None = None  # the model's display name, e.g. "Qwen3-8B"
    role: str | None = None  # base, instruct, quantized, fine-tune
    precision: str | None = None  # bf16, fp8, awq-int4, ...
    license: str | None = None
    tool_support: bool | None = None
    # With ?run_id=: the run's verdict on this model when it was one of the run's candidates
    # (e.g. served by an API provider), so the screen can say whether swapping is safe.
    run_candidate: str | None = None  # "together/Qwen/Qwen3-8B"
    run_verdict: str | None = None  # safe_to_swap, swap_with_caveats, do_not_swap, insufficient_data
    run_agreement: float | None = None


class ModelSource(ApiModel):
    """Where the self-hosting models come from, and how current they are (MR-8)."""

    kind: Literal["repository", "list"]  # the model repository, or catalog/self_hosted_models.yaml
    models: int
    withheld: int = 0
    synced_at: datetime | None = None  # the last `repository sync` that finished
    extracted_at: datetime | None = None  # the last `repository extract`


class WithheldModel(ApiModel):
    """A synced variant that isn't offered, and why (MR-8)."""

    model: str
    family: str
    reasons: list[str]


class ServingPlanRequest(ApiModel):
    upload_id: str
    component: str
    model: str  # one of the self-hosted models
    run_id: str | None = None  # the migration-eval run: today's latency and cost, verdict on the model
    gpu_report_id: str | None = None  # the partner's own GPUs and current vLLM settings
    max_monthly_cost_usd: float | None = Field(default=None, gt=0)
    latency_slack: float = Field(default=1.0, ge=0.5, le=5)  # the tuning limit: today's p95 x this
    replay_sample: int = Field(default=500, ge=0, le=5000)  # requests kept for the tuning replay


class ServingPlanInfo(ApiModel):
    """One row of the list of plans."""

    id: str
    created_at: datetime
    upload_id: str
    component: str
    model: str
    run_id: str | None = None
    gpu_report_id: str | None = None
    gpu: str | None = None  # "L40 48GB"; None when nothing priced fits
    gpu_count: int | None = None
    monthly_cost: Estimate | None = None
    monthly_savings: Estimate | None = None  # against today's bill, with a run
    incumbent: str | None = None  # "openai/gpt-4o", with a run
    replay_requests: int = 0  # requests kept for the tuning replay


class ServingPlan(ApiModel):
    info: ServingPlanInfo
    plan: StudyPlan


# --- MOD-139: tuning studies ------------------------------------------------------------------

TuningState = Literal["running", "cancelling", "done", "failed", "cancelled"]


class TuningExecutorInfo(ApiModel):
    """Whether this server can run a tuning study, and where."""

    available: bool
    kind: Literal["local", "demo"] | None = None
    note: str


class TuningRequest(ApiModel):
    plan_id: str
    n_trials: int = Field(default=20, ge=6, le=100)  # includes the 2 baseline runs
    max_rule_trials: int = Field(default=10, ge=0, le=50)
    # The UI sets this only after the user has seen that the plan's recorded prompts will be
    # replayed on our GPU, as RunRequest.confirmed does for sending prompts to providers.
    confirmed: bool


class TuningStatus(ApiModel):
    id: str
    plan_id: str
    component: str
    model: str
    executor: Literal["local", "demo"]
    state: TuningState
    phase: str | None = None  # baselines, starting points, rules, search, confirmation, done
    trials_done: int = 0
    trials_total: int | None = None
    reruns_done: int | None = None  # during confirmation
    reruns_total: int | None = None
    current: list[dict] = []  # the trial(s) running: {trial, kind, label, params}
    trail: list[dict] = []  # decision trail so far, as in the tuning report
    trials: list[dict] = []  # finished trials: {num, kind, label, status, feasible, output_tok_per_s, latency_p95_s, ttft_p95_ms}
    started_at: datetime
    finished_at: datetime | None = None
    est_minutes: int | None = None  # rough, from the trial count
    error: str | None = None
    has_report: bool = False
