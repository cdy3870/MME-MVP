"""Where the server keeps uploads, run state and reports: one data directory, owner-only.

    <data_dir>/uploads/<id>/records.jsonl       the validated records (not the archive itself)
    <data_dir>/uploads/<id>/info.json           an `UploadInfo`
    <data_dir>/runs/<id>/state.json             a `RunStatus`
    <data_dir>/runs/<id>/report.json            the finished `Report`
    <data_dir>/runs/<id>/correctness.jsonl      the judge's label per output (EVL-9): partner data, like the records
    <data_dir>/gpu/<id>/report.json             a `GpuReport` (GPU-5 to GPU-9)
    <data_dir>/gpu/<id>/info.json               its `GpuReportInfo`
    <data_dir>/gpu/<id>/profile.json            the uploaded `GpuProfile` (for self-hosting plans)
    <data_dir>/plans/<id>/plan.json             a self-hosting `StudyPlan` (MOD-139)
    <data_dir>/plans/<id>/workload.jsonl        its replay workload: recorded prompts
    <data_dir>/plans/<id>/info.json             its `ServingPlanInfo`
    <data_dir>/tuning/<id>/state.json            a tuning study's `TuningStatus` (server/tuning.py)
    <data_dir>/tuning/<id>/study/                its tuner folder: config, workload copy, results

Ids are random (`uuid4().hex`) and are the only thing ever used to build a path: `_checked_id`
rejects anything else, so a request cannot reach outside the data directory. The directory and
every file in it are readable by the owner only (0700 and 0600), because they hold partner data.

Open decisions (see the notes on RUN-7):
    * how long uploads are kept. The MVP deletes only when the user asks; RUN-7's rule for the
      hosted service is to delete the worker's data once the report is written.
    * a run that was `running` when the server stopped has no process behind it any more; on
      start-up `Store.list_runs` callers should mark such runs `failed` ("the server restarted")
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

from migration_eval.archive import component_summaries
from migration_eval.capture.sink import record_to_json
from migration_eval.gpu.profile import GpuProfile
from migration_eval.gpu.report import GpuReport
from migration_eval.gpu.sizing import StudyPlan
from migration_eval.models import CallRecord, Report
from migration_eval.run import write_report
from migration_eval.server.models import (
    ComponentInfo,
    GpuReportInfo,
    RunStatus,
    ServingPlan,
    ServingPlanInfo,
    TuningStatus,
    UploadInfo,
)

_ID = re.compile(r"[0-9a-f]{32}")
MAX_FILENAME_SHOWN = 200


class NotFound(LookupError):
    """No upload or run with that id."""


def _checked_id(value: str) -> str:
    """The id if it is one of ours, else NotFound: ids are the only thing used to build a path."""
    if not _ID.fullmatch(value):
        raise NotFound(value)
    return value


def _private_dir(path: Path) -> Path:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.chmod(0o700)  # mkdir's mode is cut down by the umask and ignored for an existing folder
    return path


def _write_private(path: Path, data: bytes) -> None:
    """Write `data` to `path` (owner-only) through a temporary file, so a reader never sees half of it."""
    fd, temp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")  # created 0600
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(temp, path)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise


def _display_name(filename: str) -> str:
    """The upload's name for the screen only: no folders, no control characters, not too long."""
    name = Path(filename.replace("\\", "/")).name
    return "".join(ch for ch in name if ch.isprintable())[:MAX_FILENAME_SHOWN] or "upload"


class Store:
    def __init__(self, data_dir: Path) -> None:
        """Create `data_dir` with its `uploads` and `runs` folders, mode 0700, if they are missing."""
        self.root = _private_dir(Path(data_dir))
        self._uploads = _private_dir(self.root / "uploads")
        self._runs = _private_dir(self.root / "runs")
        self._gpu = _private_dir(self.root / "gpu")
        self._plans = _private_dir(self.root / "plans")  # MOD-139
        self._tuning = _private_dir(self.root / "tuning")  # MOD-139

    def _folder(self, base: Path, item_id: str) -> Path:
        folder = base / _checked_id(item_id)
        if not folder.is_dir():
            raise NotFound(item_id)
        return folder

    # uploads
    def save_upload(self, filename: str, size_bytes: int, records: list[CallRecord]) -> UploadInfo:
        """Give the upload a new id, write its records and its `UploadInfo` (via
        `archive.component_summaries`), and return the info."""
        upload_id = uuid.uuid4().hex
        folder = _private_dir(self._uploads / upload_id)
        started = [r.started_at for r in records]
        info = UploadInfo(
            id=upload_id,
            filename=_display_name(filename),
            size_bytes=size_bytes,
            record_count=len(records),
            first_started_at=min(started, default=None),
            last_started_at=max(started, default=None),
            components=[
                ComponentInfo(
                    name=c.name,
                    records=c.records,
                    replay_grade=c.replay_grade,
                    incumbent_provider=c.incumbent.provider if c.incumbent else None,
                    incumbent_model=c.incumbent.model if c.incumbent else None,
                )
                for c in component_summaries(records)
            ],
        )
        _write_private(folder / "records.jsonl", "".join(record_to_json(r) + "\n" for r in records).encode("utf-8"))
        _write_private(folder / "info.json", info.model_dump_json().encode("utf-8"))  # last: its presence means "complete"
        return info

    def get_upload(self, upload_id: str) -> UploadInfo:
        """The stored info. Raise `NotFound`."""
        folder = self._folder(self._uploads, upload_id)
        try:
            return UploadInfo.model_validate_json((folder / "info.json").read_bytes())
        except OSError:
            raise NotFound(upload_id) from None

    def load_records(self, upload_id: str) -> list[CallRecord]:
        """The upload's records, for starting a run. Raise `NotFound`."""
        folder = self._folder(self._uploads, upload_id)
        try:
            lines = (folder / "records.jsonl").read_text(encoding="utf-8").splitlines()
        except OSError:
            raise NotFound(upload_id) from None
        return [CallRecord.model_validate_json(line) for line in lines if line.strip()]

    def read_records_bytes(self, upload_id: str) -> bytes:
        """The upload's records file as stored (v0 JSONL), for handing to a remote worker. Raise `NotFound`."""
        folder = self._folder(self._uploads, upload_id)
        try:
            return (folder / "records.jsonl").read_bytes()
        except OSError:
            raise NotFound(upload_id) from None

    def delete_upload(self, upload_id: str) -> None:
        """Remove the upload's folder, and the self-hosting plans made from it (their replay
        workloads are its recorded prompts). Raise `NotFound`."""
        shutil.rmtree(self._folder(self._uploads, upload_id))
        for info in self.list_plans():
            if info.upload_id == upload_id:
                self.delete_plan(info.id)

    # runs
    def save_run(self, status: RunStatus) -> None:
        """Write (replace) `runs/<id>/state.json`. Called on every stage change, so write to a
        temporary file and rename it: a reader never sees half a file."""
        folder = _private_dir(self._runs / _checked_id(status.id))
        _write_private(folder / "state.json", status.model_dump_json().encode("utf-8"))

    def get_run(self, run_id: str) -> RunStatus:
        """Raise `NotFound`."""
        folder = self._folder(self._runs, run_id)
        try:
            return RunStatus.model_validate_json((folder / "state.json").read_bytes())
        except OSError:
            raise NotFound(run_id) from None

    def list_runs(self) -> list[RunStatus]:
        """Every run, newest first."""
        runs: list[RunStatus] = []
        for folder in self._runs.iterdir():
            try:
                runs.append(self.get_run(folder.name))
            except (NotFound, ValueError):  # a folder with no or damaged state is skipped, not fatal
                continue
        return sorted(runs, key=lambda r: r.started_at, reverse=True)

    def save_report(self, run_id: str, report: Report) -> None:
        """Write the report with `run.write_report` (owner-only)."""
        write_report(report, self._folder(self._runs, run_id) / "report.json")

    def get_report(self, run_id: str) -> Report:
        """Raise `NotFound` until the run has one."""
        folder = self._folder(self._runs, run_id)
        try:
            return Report.model_validate_json((folder / "report.json").read_bytes())
        except OSError:
            raise NotFound(run_id) from None

    def save_correctness_labels(self, run_id: str, data: bytes) -> None:
        """The judge's labels as JSON lines (`correctness.label_rows`), owner-only."""
        _write_private(self._folder(self._runs, run_id) / "correctness.jsonl", data)

    def get_correctness_labels(self, run_id: str) -> bytes:
        """Raise `NotFound` when the run has none (not judged, or not finished)."""
        try:
            return (self._folder(self._runs, run_id) / "correctness.jsonl").read_bytes()
        except OSError:
            raise NotFound(run_id) from None

    def delete_run(self, run_id: str) -> None:
        """Remove the run's folder, its report included. Raise `NotFound`."""
        shutil.rmtree(self._folder(self._runs, run_id))

    # GPU reports
    def save_gpu_report(
        self, filename: str, report: GpuReport, upload_id: str | None = None, profile: GpuProfile | None = None
    ) -> GpuReportInfo:
        """Give the report a new id, write it and its `GpuReportInfo`, and return the info."""
        report_id = uuid.uuid4().hex
        folder = _private_dir(self._gpu / report_id)
        info = GpuReportInfo(
            id=report_id,
            filename=_display_name(filename),
            hostname=report.hostname,
            created_at=datetime.now(timezone.utc),
            gpu_count=report.assessment.gpu_count,
            gpu_names=sorted({u.name for u in report.assessment.usage}),
            recommendations=len(report.recommendations),
            has_costs=report.costs is not None,
            upload_id=upload_id,
        )
        _write_private(folder / "report.json", report.model_dump_json().encode("utf-8"))
        if profile is not None:  # MOD-139: a self-hosting plan sizes on these GPUs and settings
            _write_private(folder / "profile.json", profile.model_dump_json().encode("utf-8"))
        _write_private(folder / "info.json", info.model_dump_json().encode("utf-8"))  # last: its presence means "complete"
        return info

    def get_gpu_profile(self, report_id: str) -> GpuProfile | None:
        """The profile the report was built from; None for reports stored before profiles were kept.
        Raise `NotFound` for an unknown report."""
        folder = self._folder(self._gpu, report_id)
        try:
            return GpuProfile.model_validate_json((folder / "profile.json").read_bytes())
        except OSError:
            return None

    def get_gpu_report(self, report_id: str) -> GpuReport:
        """Raise `NotFound`."""
        folder = self._folder(self._gpu, report_id)
        try:
            return GpuReport.model_validate_json((folder / "report.json").read_bytes())
        except OSError:
            raise NotFound(report_id) from None

    def list_gpu_reports(self) -> list[GpuReportInfo]:
        """Every GPU report, newest first. A folder without a readable info.json is skipped."""
        infos: list[GpuReportInfo] = []
        for folder in self._gpu.iterdir():
            try:
                infos.append(GpuReportInfo.model_validate_json((folder / "info.json").read_bytes()))
            except (OSError, ValueError):
                continue
        return sorted(infos, key=lambda i: i.created_at, reverse=True)

    def delete_gpu_report(self, report_id: str) -> None:
        """Remove the report's folder. Raise `NotFound`."""
        shutil.rmtree(self._folder(self._gpu, report_id))

    # self-hosting plans (MOD-139)
    def save_plan(self, info: ServingPlanInfo, plan: StudyPlan) -> None:
        """Write the plan, its replay workload (recorded prompts: owner-only, deleted with the
        plan) and its `ServingPlanInfo`."""
        folder = _private_dir(self._plans / _checked_id(info.id))
        _write_private(folder / "plan.json", plan.model_dump_json().encode("utf-8"))
        if plan.workload is not None:
            lines = (json.dumps(item, ensure_ascii=False) for item in plan.workload.items)
            _write_private(folder / "workload.jsonl", ("\n".join(lines) + "\n").encode("utf-8"))
        _write_private(folder / "info.json", info.model_dump_json().encode("utf-8"))  # last: "complete"

    def get_plan(self, plan_id: str) -> ServingPlan:
        """Raise `NotFound`."""
        folder = self._folder(self._plans, plan_id)
        try:
            return ServingPlan(
                info=ServingPlanInfo.model_validate_json((folder / "info.json").read_bytes()),
                plan=StudyPlan.model_validate_json((folder / "plan.json").read_bytes()),
            )
        except OSError:
            raise NotFound(plan_id) from None

    def list_plans(self) -> list[ServingPlanInfo]:
        """Every plan, newest first. A folder without a readable info.json is skipped."""
        infos: list[ServingPlanInfo] = []
        for folder in self._plans.iterdir():
            try:
                infos.append(ServingPlanInfo.model_validate_json((folder / "info.json").read_bytes()))
            except (OSError, ValueError):
                continue
        return sorted(infos, key=lambda i: i.created_at, reverse=True)

    def delete_plan(self, plan_id: str) -> None:
        """Remove the plan's folder, its workload included, and the tuning studies made from it
        (each holds a copy of the workload). Raise `NotFound`."""
        shutil.rmtree(self._folder(self._plans, plan_id))
        for status in self.list_tunings():
            if status.plan_id == plan_id:
                self.delete_tuning(status.id)

    def plan_workload_path(self, plan_id: str) -> Path | None:
        """The plan's replay workload, or None when it kept none. Raise `NotFound`."""
        path = self._folder(self._plans, plan_id) / "workload.jsonl"
        return path if path.exists() else None

    # tuning studies (MOD-139)
    def tuning_study_dir(self, tuning_id: str) -> Path:
        """The study's tuner folder, created (owner-only) on first use."""
        return _private_dir(_private_dir(self._tuning / _checked_id(tuning_id)) / "study")

    def save_tuning(self, status: TuningStatus) -> None:
        folder = _private_dir(self._tuning / _checked_id(status.id))
        _write_private(folder / "state.json", status.model_dump_json().encode("utf-8"))

    def get_tuning(self, tuning_id: str) -> TuningStatus:
        """Raise `NotFound`."""
        folder = self._folder(self._tuning, tuning_id)
        try:
            return TuningStatus.model_validate_json((folder / "state.json").read_bytes())
        except OSError:
            raise NotFound(tuning_id) from None

    def list_tunings(self) -> list[TuningStatus]:
        """Every study, newest first."""
        studies: list[TuningStatus] = []
        for folder in self._tuning.iterdir():
            try:
                studies.append(TuningStatus.model_validate_json((folder / "state.json").read_bytes()))
            except (OSError, ValueError):
                continue
        return sorted(studies, key=lambda s: s.started_at, reverse=True)

    def delete_tuning(self, tuning_id: str) -> None:
        """Remove the study's folder (its workload copy and results). Raise `NotFound`."""
        shutil.rmtree(self._folder(self._tuning, tuning_id))
