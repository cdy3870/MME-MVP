"""MOD-139: tuning studies, which verify a self-hosting plan on a GPU.

`TuningManager.start` turns a stored plan into a study folder and hands it to an executor:

    <data_dir>/tuning/<id>/state.json             the `TuningStatus`
    <data_dir>/tuning/<id>/study/study.yaml       the tuner's config, built from the plan
    <data_dir>/tuning/<id>/study/context.json     the plan's facts, incumbent and sizing
    <data_dir>/tuning/<id>/study/workload.jsonl   the recorded requests to replay (partner data)
    <data_dir>/tuning/<id>/study/progress.json    written by the tuner as it goes
    <data_dir>/tuning/<id>/study/tuning_report.json   written by the tuner at the end

Executors (`serve --tuner ...` / `--tuner-demo`):

* `LocalTuner`: runs `auto-tune-vllm optimize` in the study folder on this machine, which must
  have the GPU (and vLLM in its own environment, `AUTO_TUNE_VLLM_PYTHON`).
* `DemoTuner`: plays a bundled example report back over a few minutes, so the screens can be
  seen without a GPU. Its report says it is a demo.

Without either, starting a study is refused (503) with what to set. GPU workers on AWS Batch
(MOD-135) are the next executor.

One study at a time: a study holds the GPU for hours. Status is refreshed when asked for: the
progress file for the phase and trials, the executor for whether the process is still alive,
and the report file once it has ended. A study the server lost track of (a restart during a
local run) is marked failed at start-up.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import yaml

from migration_eval.gpu.sizing import StudyPlan
from migration_eval.server.jobs import RequestRejected
from migration_eval.server.models import ServingPlanInfo, TuningExecutorInfo, TuningRequest, TuningStatus
from migration_eval.server.store import NotFound, Store

MINUTES_PER_TRIAL = 7  # vLLM start-up plus a 5-minute replay, on a 8B model (the smoke run: 6-7)
ACTIVE = ("running", "cancelling")

# The single-GPU search space (MOD-136's study), around the plan's starting point.
SEARCH_SPACE: dict[str, Any] = {
    "gpu_memory_utilization": {"min": 0.85, "max": 0.95, "step": 0.01},
    "max_num_seqs": {"options": [16, 32, 64, 128, 256, 512]},
    "max_num_batched_tokens": {"options": [2048, 4096, 8192, 16384]},
    "enable_prefix_caching": {"options": [None, False]},
    "kv_cache_dtype": {"options": ["auto", "fp8"]},
}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _context_windows(plan: StudyPlan) -> list[int]:
    """max_model_len options: the plan's, double it, and the model's maximum (never below the
    plan's, which already covers the longest request)."""
    start = plan.sizing.settings.max_model_len or plan.model.max_context
    return sorted({start, min(start * 2, plan.model.max_context), plan.model.max_context})


def study_config(plan: StudyPlan, info: ServingPlanInfo, tuning_id: str, request: TuningRequest) -> dict[str, Any]:
    """The tuner's study YAML: the plan's study inputs plus the search space and our defaults.
    Paths are relative: the tuner runs in the study folder."""
    inputs = plan.study_inputs
    benchmark = dict(inputs.get("benchmark") or {})
    if not benchmark:
        raise RequestRejected("This plan kept no recorded requests to replay. Make a new plan with some.", 400)
    benchmark["replay_workload"] = "workload.jsonl"
    benchmark.setdefault("model", info.model)
    return {
        "study": {"name": f"tuning-{tuning_id}", "storage_file": "./study.db"},
        "optimization": {
            "objective": {"metric": "output_tokens_per_second_mean", "direction": "maximize"},
            "sampler": "tpe",
            "n_trials": request.n_trials,
            "n_startup_trials": 3,
            "result_constraints": (inputs.get("optimization") or {}).get("result_constraints", []),
            "log_metrics": ["request_latency_p95", "time_to_first_token_ms_p95", "inter_token_latency_ms_p99"],
        },
        "benchmark": benchmark,
        "static_environment_variables": {"VLLM_STARTUP_TIMEOUT": "900"},
        "static_parameters": {"dtype": plan.sizing.settings.dtype or "auto", "enable_request_id_headers": True},
        "parameters": {"max_model_len": {"options": _context_windows(plan)}, **SEARCH_SPACE},
        "baseline": {"repeats": 2},
        "starting_points": inputs.get("starting_points") or [],
        "diagnosis": {"enabled": True, "context": "context.json", "max_rule_trials": request.max_rule_trials, "then_search": True},
        "quality": {"enabled": True, "min_agreement": 0.9, "max_tokens": 256, "compare_tokens": 64},
        "confirmation": {"enabled": True, "repeats": 2},
        "metrics_scraping": {"vllm": {"scrape_interval_seconds": 2, "diagnostics": True}},
        "logging": {"file_path": "./logs", "log_level": "INFO"},
    }


# --- executors -----------------------------------------------------------------------------------


class Executor(Protocol):
    kind: str  # "local" or "demo"

    def launch(self, tuning_id: str, study_dir: Path) -> None: ...
    def alive(self, tuning_id: str) -> bool | None: ...  # None: this executor doesn't know the study
    def returncode(self, tuning_id: str) -> int | None: ...
    def cancel(self, tuning_id: str) -> None: ...


class LocalTuner:
    """`auto-tune-vllm optimize` on this machine, in the study folder."""

    kind = "local"

    def __init__(self, command: list[str]) -> None:
        self.command = command
        self._procs: dict[str, subprocess.Popen] = {}

    def launch(self, tuning_id: str, study_dir: Path) -> None:
        cmd = [*self.command, "optimize", "--config", "study.yaml", "--max-concurrent-trials", "1", "--progress-file", "progress.json"]
        with open(study_dir / "tuner.log", "wb") as log:
            self._procs[tuning_id] = subprocess.Popen(
                cmd, cwd=study_dir, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=os.environ.copy()
            )

    def alive(self, tuning_id: str) -> bool | None:
        proc = self._procs.get(tuning_id)
        return None if proc is None else proc.poll() is None

    def returncode(self, tuning_id: str) -> int | None:
        proc = self._procs.get(tuning_id)
        return None if proc is None else proc.poll()

    def cancel(self, tuning_id: str) -> None:
        proc = self._procs.get(tuning_id)
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)  # the tuner stops its vLLM server on SIGTERM
            except ProcessLookupError:
                pass


class DemoTuner:
    """Plays a bundled example report back, so the screens can be seen without a GPU."""

    kind = "demo"

    def __init__(self, example: Path, step_seconds: float = 3.0) -> None:
        self.example = example
        self.step_seconds = step_seconds
        self._threads: dict[str, threading.Thread] = {}
        self._stop: dict[str, threading.Event] = {}

    def launch(self, tuning_id: str, study_dir: Path) -> None:
        stop = threading.Event()
        self._stop[tuning_id] = stop
        thread = threading.Thread(target=self._play, args=(study_dir, stop), daemon=True, name=f"tuning-demo-{tuning_id}")
        self._threads[tuning_id] = thread
        thread.start()

    def _play(self, study_dir: Path, stop: threading.Event) -> None:
        report = json.loads(self.example.read_text())
        trail, points = report["decision_trail"], report["points"]
        total = report["counts"]["trials"] + sum(1 for p in points if p["kind"] == "baseline")
        reruns = [p for p in points if p["kind"] == "rerun"]
        done = 0

        finished: list[dict] = []

        def write(phase: str, current: list[dict], shown_trail: list[dict], reruns_done: int | None = None) -> bool:
            _write_json(study_dir / "progress.json", {
                "phase": phase, "trials_done": done, "trials_total": total, "current": current, "trail": shown_trail,
                "trials": list(finished),
                "reruns_done": reruns_done, "reruns_total": len(reruns) if reruns_done is not None else None,
                "updated_at": _now().isoformat(),
            })  # fmt: skip
            return not stop.wait(self.step_seconds)

        def current(p: dict, kind: str, label: str) -> list[dict]:
            return [{"trial": p["num"], "kind": kind, "label": label, "params": p.get("params", {})}]

        by_trial = {s["trial"]: s for s in trail}
        for p in sorted((p for p in points if p["kind"] != "rerun"), key=lambda p: p["num"]):
            step = by_trial.get(p["num"])
            if p["kind"] == "baseline":
                phase, kind, label = "baselines", "baseline", "vLLM's defaults"
            elif p["kind"] == "starting point":
                phase, kind, label = "starting points", "starting point", p["label"]
            elif step is not None:
                phase, kind, label = "rules", "rule", step["change"]
            else:
                phase, kind, label = "search", "search", "suggested by the search"
            shown = [s for s in trail if s["trial"] < p["num"]]
            if not write(phase, current(p, kind, label), shown):
                return
            done += 1
            finished.append({k: p.get(k) for k in ("num", "kind", "label", "status", "feasible", "output_tok_per_s", "latency_p95_s", "ttft_p95_ms")})
        for i, p in enumerate(reruns):
            if not write("confirmation", current(p, "rerun", f"rerun of {p['label']}"), trail, reruns_done=i):
                return
            finished.append({k: p.get(k) for k in ("num", "kind", "label", "status", "feasible", "output_tok_per_s", "latency_p95_s", "ttft_p95_ms")})
        report["notes"] = [
            "Demo: this report is a bundled example played back by `serve --tuner-demo`; nothing ran on a GPU.",
            *report.get("notes", []),
        ]
        _write_json(study_dir / "tuning_report.json", report)
        _write_json(study_dir / "progress.json", {
            "phase": "done", "trials_done": done, "trials_total": total, "current": [], "trail": trail, "trials": finished,
            "reruns_done": None, "reruns_total": None, "updated_at": _now().isoformat(),
        })  # fmt: skip

    def alive(self, tuning_id: str) -> bool | None:
        thread = self._threads.get(tuning_id)
        return None if thread is None else thread.is_alive()

    def returncode(self, tuning_id: str) -> int | None:
        alive = self.alive(tuning_id)
        return None if alive is None or alive else (1 if self._stop[tuning_id].is_set() else 0)

    def cancel(self, tuning_id: str) -> None:
        if tuning_id in self._stop:
            self._stop[tuning_id].set()


def _write_json(path: Path, data: Any) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, default=str))
    os.replace(temp, path)


# --- the manager ---------------------------------------------------------------------------------


class TuningManager:
    def __init__(self, store: Store, executor: Executor | None) -> None:
        self.store = store
        self.executor = executor
        self._mark_lost_studies_failed()

    def executor_info(self) -> TuningExecutorInfo:
        if self.executor is None:
            return TuningExecutorInfo(available=False, note="No GPU worker is set up: start the server with --tuner (a GPU on this machine) or --tuner-demo.")
        if self.executor.kind == "demo":
            return TuningExecutorInfo(available=True, kind="demo", note="Demo mode: an example is played back; nothing runs on a GPU.")
        return TuningExecutorInfo(available=True, kind="local", note="Studies run on this machine's GPU.")

    def _mark_lost_studies_failed(self) -> None:
        for status in self.store.list_tunings():
            if status.state in ACTIVE:
                self.store.save_tuning(status.model_copy(update={
                    "state": "failed", "finished_at": _now(), "error": "The server restarted while the study was running.",
                }))  # fmt: skip

    def start(self, request: TuningRequest) -> TuningStatus:
        if not request.confirmed:
            raise RequestRejected("Confirm that the recorded prompts may be replayed on our GPU first.", 400)
        if self.executor is None:
            raise RequestRejected(self.executor_info().note, 503)
        if any(s.state in ACTIVE for s in self.store.list_tunings()):
            raise RequestRejected("Another study is running on the GPU. Wait for it or stop it first.", 409)
        serving = self.store.get_plan(request.plan_id)
        workload = self.store.plan_workload_path(request.plan_id)
        if workload is None:
            raise RequestRejected("This plan kept no recorded requests to replay. Make a new plan with some.", 400)

        tuning_id = uuid.uuid4().hex
        config = study_config(serving.plan, serving.info, tuning_id, request)
        study_dir = self.store.tuning_study_dir(tuning_id)
        (study_dir / "study.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        (study_dir / "context.json").write_text(json.dumps(serving.plan.context, indent=2))
        shutil.copyfile(workload, study_dir / "workload.jsonl")
        os.chmod(study_dir / "workload.jsonl", 0o600)

        status = TuningStatus(
            id=tuning_id, plan_id=request.plan_id, component=serving.info.component, model=serving.info.model,
            executor=self.executor.kind, state="running", phase="baselines", trials_total=request.n_trials,
            started_at=_now(), est_minutes=(request.n_trials + 6) * MINUTES_PER_TRIAL,
        )  # fmt: skip
        self.store.save_tuning(status)
        self.executor.launch(tuning_id, study_dir)
        return status

    def status(self, tuning_id: str) -> TuningStatus:
        status = self.store.get_tuning(tuning_id)
        if status.state not in ACTIVE:
            return status
        study_dir = self.store.tuning_study_dir(tuning_id)
        changes: dict[str, Any] = {}
        try:
            progress = json.loads((study_dir / "progress.json").read_text())
            changes.update({k: progress.get(k) for k in ("phase", "trials_done", "trials_total", "reruns_done", "reruns_total", "current", "trail", "trials")})
            changes["trials_done"] = changes["trials_done"] or 0
            changes["current"] = changes["current"] or []
            changes["trail"] = changes["trail"] or []
            changes["trials"] = changes["trials"] or []
        except (OSError, ValueError):
            pass
        alive = self.executor.alive(tuning_id) if self.executor else None
        if alive is not True:
            report = (study_dir / "tuning_report.json").exists()
            code = self.executor.returncode(tuning_id) if self.executor else None
            if status.state == "cancelling":
                changes.update(state="cancelled", current=[])
            elif report and code in (0, None):
                changes.update(state="done", phase="done", current=[])
            else:
                changes.update(state="failed", current=[], error=self._failure(study_dir, code))
            changes.update(finished_at=_now(), has_report=report)
        status = status.model_copy(update=changes)
        self.store.save_tuning(status)
        return status

    @staticmethod
    def _failure(study_dir: Path, code: int | None) -> str:
        if code is None:
            return "The study stopped without a report (the server lost track of it)."
        try:
            tail = (study_dir / "tuner.log").read_text(errors="replace").strip().splitlines()[-3:]
        except OSError:
            tail = []
        return f"The tuner stopped (exit code {code}) without a report." + (f" Last lines: {' / '.join(tail)}" if tail else "")

    def cancel(self, tuning_id: str) -> TuningStatus:
        status = self.status(tuning_id)
        if status.state != "running":
            raise RequestRejected("The study isn't running.", 409)
        status = status.model_copy(update={"state": "cancelling"})
        self.store.save_tuning(status)
        if self.executor is not None:
            self.executor.cancel(tuning_id)
        return status

    def report(self, tuning_id: str) -> dict[str, Any]:
        self.status(tuning_id)
        path = self.store.tuning_study_dir(tuning_id) / "tuning_report.json"
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError):
            raise NotFound(tuning_id) from None

    def list(self) -> list[TuningStatus]:
        return [self.status(s.id) if s.state in ACTIVE else s for s in self.store.list_tunings()]

    def delete(self, tuning_id: str) -> None:
        status = self.status(tuning_id)
        if status.state in ACTIVE:
            raise RequestRejected("Stop the study before deleting it.", 409)
        self.store.delete_tuning(tuning_id)

    def wait(self, tuning_id: str, timeout: float = 30.0) -> TuningStatus:
        """For tests and the CLI: poll until the study is no longer active."""
        deadline = time.monotonic() + timeout
        while True:
            status = self.status(tuning_id)
            if status.state not in ACTIVE or time.monotonic() > deadline:
                return status
            time.sleep(0.05)
