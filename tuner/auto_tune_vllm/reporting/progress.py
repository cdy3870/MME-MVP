"""Live progress of a study, for whoever started it (MME, MOD-139). Not in upstream; see UPSTREAM.md.

With ``--progress-file PATH`` (or ``AUTO_TUNE_PROGRESS_FILE``), StudyController rewrites PATH
whenever the study moves on: at each phase change and after each poll for finished trials.
The write is atomic (temp file, then rename), so a reader never sees half a file.

    {"phase": "rules", "trials_done": 7, "trials_total": 20,
     "reruns_done": null, "reruns_total": null,
     "current": [{"trial": 9, "kind": "rule", "label": "raise max_num_seqs", "params": {...}}],
     "trail": [... decision trail rows, as in tuning_report.json ...],
     "updated_at": "2026-12-16T03:12:00+00:00"}

Phases, in order: "baselines", "starting points", "rules", "search", "confirmation", "done".
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

PHASES = ("baselines", "starting points", "rules", "search", "confirmation", "done")
ENV = "AUTO_TUNE_PROGRESS_FILE"


def path_from_env() -> Optional[Path]:
    value = os.environ.get(ENV)
    return Path(value) if value else None


def current_trial(trial: Any) -> dict[str, Any]:
    """What a running trial is, for the screen."""
    attrs = trial.user_attrs
    if attrs.get("is_baseline"):
        kind, label = "baseline", "vLLM's defaults"
    elif "confirmation_of" in attrs:
        kind, label = "rerun", f"rerun of {attrs['confirmation_of']}"
    elif attrs.get("starting_point"):
        kind, label = "starting point", attrs["starting_point"]
    elif attrs.get("rule"):
        kind, label = "rule", attrs.get("rule_change") or attrs["rule"]
    else:
        kind, label = "search", "suggested by the search"
    return {"trial": trial.number, "kind": kind, "label": label, "params": dict(trial.params)}


def write(path: Path, document: dict[str, Any]) -> None:
    document = {**document, "updated_at": datetime.now(timezone.utc).isoformat()}
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(document, f, default=str)
        os.replace(temp, path)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise
