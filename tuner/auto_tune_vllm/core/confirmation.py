"""Confirmation reruns after the search (MME, MOD-136). Not in upstream; see UPSTREAM.md.

Every trial runs once, so the best one may just have been lucky. After the search, the
baseline, every starting point and the best feasible trial are run again ``repeats`` times
each, interleaved (baseline, gpu15, best, baseline, gpu15, best, ...) so slow drift (heat,
clocks) spreads over all of them. The results table then compares means, and counts a gain
only when it is larger than the spread between the baseline's own runs.

    confirmation:
      enabled: true
      repeats: 3

Reruns use the exact settings of the trial they repeat, built without asking the sampler:
the baseline's are vLLM's defaults (plus static and baseline parameters), the others' come
from their trial's parameters and its speculative-decoding config. They are recorded in
the study as COMPLETE trials tagged ``confirmation_of``, which the results table keeps out
of the search's counts and best trial.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import optuna
from optuna.trial import FrozenTrial, TrialState


@dataclass
class ConfirmationConfig:
    enabled: bool = False
    repeats: int = 3

    def __post_init__(self) -> None:
        if not isinstance(self.repeats, int) or self.repeats < 1:
            raise ValueError(f"confirmation.repeats must be a positive integer, got {self.repeats!r}")


def parse_confirmation(raw: Any) -> ConfirmationConfig:
    if raw is None:
        return ConfirmationConfig()
    if not isinstance(raw, dict) or set(raw) - {"enabled", "repeats"}:
        raise ValueError("confirmation must be a mapping with 'enabled' and 'repeats'")
    return ConfirmationConfig(**raw)


@dataclass
class Rerun:
    label: str  # "baseline", a starting point's name, or "best found"
    source_trial: int
    parameters: dict[str, Any]  # vLLM parameters, exactly as the trial ran
    trial_type: str  # "baseline" (vLLM defaults) or "optimization"


def is_search_trial(trial: FrozenTrial) -> bool:
    """A trial the sampler proposed or was given: not a baseline, not a rerun."""
    return not trial.user_attrs.get("is_baseline") and "confirmation_of" not in trial.user_attrs


def _feasible(trial: FrozenTrial) -> bool:
    return trial.state == TrialState.COMPLETE and all(v <= 0 for v in trial.constraints.values())


def _search_parameters(trial: FrozenTrial, config) -> dict[str, Any]:
    """The vLLM parameters a search trial ran with, rebuilt from what Optuna stored."""
    parameters = dict(config.static_parameters or {})
    for name, param in (config.parameters or {}).items():
        if param.enabled and name in trial.params:
            parameters[name] = trial.params[name]
    spec = trial.user_attrs.get("speculative_config")
    if spec and spec != "disabled":
        parameters["speculative_config"] = spec
    return parameters


def baseline_parameters(config) -> dict[str, Any]:
    """vLLM defaults plus static and baseline parameters (as the baseline trials ran)."""
    parameters = dict(config.static_parameters or {})
    baseline = getattr(config, "baseline", None)
    if baseline is not None and baseline.parameters:
        parameters.update(baseline.parameters)
    return parameters


def plan(study: optuna.Study, config, best: Optional[FrozenTrial]) -> list[Rerun]:
    """What to rerun, in the order to run it (interleaved repeats)."""
    trials = study.get_trials(deepcopy=False)
    targets: list[Rerun] = []
    # The first baseline that ran (broken result constraints don't matter: it is the
    # reference, not a candidate).
    first_baseline = next(
        (
            t for t in trials
            if t.user_attrs.get("is_baseline")
            and t.state == TrialState.COMPLETE
            and "failure_reason" not in t.user_attrs
        ),
        None,
    )
    if first_baseline is not None:
        targets.append(Rerun("baseline", first_baseline.number, baseline_parameters(config), "baseline"))
    seen: set[str] = set()
    for t in trials:
        name = t.user_attrs.get("starting_point")
        if name and name not in seen and t.state == TrialState.COMPLETE and is_search_trial(t):
            seen.add(name)
            targets.append(Rerun(name, t.number, _search_parameters(t, config), "optimization"))
    if best is not None and best.number not in {r.source_trial for r in targets}:
        targets.append(Rerun("best found", best.number, _search_parameters(best, config), "optimization"))
    repeats = config.confirmation.repeats
    return [target for _ in range(repeats) for target in targets]
