"""Write the example tuning report the frontend shows without a GPU (MME, MOD-139).

Runs the rule phase end to end on the simulated GPU from tests/diagnosis/test_rule_phase.py
(KV capacity grows with the memory budget, demand with max_num_seqs), with a fixed seed, and
writes its tuning_report.json to schema/examples/tuning/simulated_rule_phase.json. The numbers
are illustrative, and the report's notes say so.

    cd tuner && python scripts/make_example_tuning_report.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import optuna

TUNER = Path(__file__).resolve().parents[1]
OUT = TUNER.parent / "schema" / "examples" / "tuning" / "simulated_rule_phase.json"
sys.path.insert(0, str(TUNER))

from auto_tune_vllm.core.confirmation import ConfirmationConfig  # noqa: E402
from auto_tune_vllm.core.outcomes import parse_result_constraints  # noqa: E402
from auto_tune_vllm.core.study_controller import StudyController  # noqa: E402
from auto_tune_vllm.reporting import tuning_report  # noqa: E402
from tests.diagnosis.test_rule_phase import SimulatedGpu, _config  # noqa: E402

CONTEXT = {
    "incumbent": {
        "provider": "openai", "model": "gpt-4o", "latency_p50_s": 3.4, "latency_p95_s": 6.0,
        "latency_calls": 447, "cost_per_request_usd": 0.0075, "target": "together/Qwen/Qwen3-8B",
        "target_verdict": "safe_to_swap", "target_agreement": 0.96, "notes": [],
    },
    "sizing": {
        "gpu": "L40 48GB", "count": 1,
        "monthly_cost": {"basis": "estimated", "low": 584.0, "high": 876.0, "unit": "USD/month",
                         "assumptions": ["L40 48GB at $0.8-1.2 per GPU-hour", "730 hours per month, running all the time"]},
        "incumbent_monthly_cost": {"basis": "estimated", "low": 1642.5, "high": 1642.5, "unit": "USD/month",
                                   "assumptions": ["219,000 requests per month at the logged rate"]},
        "settings": {"max_num_seqs": 64, "gpu_memory_utilization": 0.9},
        "reasons": {
            "max_num_seqs": "peak concurrency in the logs (64)",
            "gpu_memory_utilization": "vLLM's default (0.9); the live loop raises it if the KV cache runs out",
        },
    },
}  # fmt: skip


def main() -> None:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with tempfile.TemporaryDirectory() as tmp:
        config = _config(Path(tmp))
        path = Path(config.diagnosis.context)
        path.write_text(json.dumps({**json.loads(path.read_text()), **CONTEXT}))
        config.optimization.result_constraints = [
            *config.optimization.result_constraints,
            *parse_result_constraints([{"metric": "request_latency_p95", "max": 6.0, "name": "latency_p95_vs_incumbent"}]),
        ]
        config.benchmark.model = "Qwen/Qwen3-8B"
        config.confirmation = ConfirmationConfig(enabled=True, repeats=2)
        study = optuna.create_study(study_name="simulated example", direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=7))  # fmt: skip
        StudyController(backend=SimulatedGpu(), study=study, config=config).run_optimization(
            max_concurrent_trials=1, poll_interval=0
        )
        doc = tuning_report.build(study, config, notes=[
            "Example: a simulated GPU (tests/diagnosis/test_rule_phase.py), not a real run. The numbers are illustrative.",
        ])  # fmt: skip
    doc["generated_at"] = "2026-12-16T00:00:00+00:00"  # stable, so the file only changes with the code
    OUT.write_text(json.dumps(doc, indent=2, default=str) + "\n")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
