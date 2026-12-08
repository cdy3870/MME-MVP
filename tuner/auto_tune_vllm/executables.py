"""Which programs the tuner runs (MME, MOD-136). Not in upstream; see UPSTREAM.md.

Upstream runs ``python3 -m vllm...`` and ``guidellm`` from PATH, so the tuner had to run
inside the vLLM environment. These variables point at another environment instead (e.g. the
tuner in the repo's .venv, vLLM and GuideLLM in a conda env):

    AUTO_TUNE_VLLM_PYTHON   Python that has vLLM installed      (default: python3)
    AUTO_TUNE_GUIDELLM      the GuideLLM command                (default: guidellm)
    AUTO_TUNE_MIGRATION_EVAL  the migration-eval command, for GPU capture during trials
                              (default: migration-eval; capture is skipped if not found)

They are read from the tuner's own environment when a command is built.
"""

from __future__ import annotations

import os
import shutil

VLLM_PYTHON_ENV = "AUTO_TUNE_VLLM_PYTHON"
GUIDELLM_ENV = "AUTO_TUNE_GUIDELLM"
MIGRATION_EVAL_ENV = "AUTO_TUNE_MIGRATION_EVAL"


def vllm_python() -> str:
    return os.environ.get(VLLM_PYTHON_ENV) or "python3"


def guidellm() -> str:
    return os.environ.get(GUIDELLM_ENV) or "guidellm"


def migration_eval() -> str:
    return os.environ.get(MIGRATION_EVAL_ENV) or "migration-eval"


def available(command: str) -> bool:
    """True if ``command`` is an executable path or a command on PATH."""
    return shutil.which(command) is not None
