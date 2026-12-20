"""MOD-139: make a self-hosting plan from what the server already has.

The upload gives the component's recorded calls; a finished run gives today's latency and cost
and the run's verdict on the model; a GPU report gives the partner's own GPUs and current vLLM
settings. `gpu.sizing.plan_study` does the sizing; this module only gathers its inputs, checks
them, and stores the result.

The server has no tokenizer, so lengths come from the source provider's token counts (labelled
in the plan's notes) and prefix sharing is unknown. The tuning study measures both.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from migration_eval.gpu.open_models import OpenModels
from migration_eval.repository.offer import RepositoryModels
from migration_eval.gpu.prices import PriceTable
from migration_eval.gpu.sizing import Targets, plan_study
from migration_eval.profile import records_for_component
from migration_eval.server.jobs import RequestRejected
from migration_eval.server.models import ServingPlanInfo, ServingPlanRequest
from migration_eval.server.store import Store

# Relative names in the stored plan's study inputs: the tuning job puts the files side by side.
CONTEXT_FILE = "context.json"
WORKLOAD_FILE = "workload.jsonl"


def make_plan(store: Store, request: ServingPlanRequest, models: OpenModels | RepositoryModels, prices: PriceTable) -> ServingPlanInfo:
    """Size the plan and store it. Raise `RequestRejected` (400) when an input doesn't fit, and
    `NotFound` for an unknown upload, run or GPU report."""
    model = models.find(request.model)
    if model is None:
        raise RequestRejected(f"{request.model} is not one of the self-hosted models.", 400)
    records = records_for_component(store.load_records(request.upload_id), request.component)
    if not records:
        raise RequestRejected(f"The upload has no calls for {request.component}.", 400)

    report = None
    if request.run_id is not None:
        report = store.get_report(request.run_id)
        if report.component != request.component:
            raise RequestRejected(f"That run is for {report.component}, not {request.component}.", 400)

    profile = None
    if request.gpu_report_id is not None:
        profile = store.get_gpu_profile(request.gpu_report_id)
        if profile is None:
            raise RequestRejected(
                "That GPU report was made before profiles were kept. Upload its gpu_profile.json again.", 400
            )

    try:
        plan = plan_study(
            records, request.component, model.facts(), prices,
            report=report, gpu_profile=profile,
            targets=Targets(max_monthly_cost_usd=request.max_monthly_cost_usd),
            latency_slack=request.latency_slack, context_path=CONTEXT_FILE,
            replay_sample=request.replay_sample, workload_path=WORKLOAD_FILE,
        )  # fmt: skip
    except ValueError as e:
        raise RequestRejected(str(e), 400) from None

    info = ServingPlanInfo(
        id=uuid.uuid4().hex,
        created_at=datetime.now(timezone.utc),
        upload_id=request.upload_id,
        component=request.component,
        model=model.model,
        run_id=request.run_id,
        gpu_report_id=request.gpu_report_id,
        gpu=plan.sizing.gpu.gpu if plan.sizing.gpu else None,
        gpu_count=plan.sizing.count,
        monthly_cost=plan.sizing.monthly_cost,
        monthly_savings=plan.monthly_savings,
        incumbent=f"{report.incumbent.provider}/{report.incumbent.model}" if report else None,
        replay_requests=len(plan.workload.items) if plan.workload else 0,
    )
    store.save_plan(info, plan)
    return info
