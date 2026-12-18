"""Starting points: fixed settings queued as the study's first trials (MME, MOD-136).

Not in upstream auto-tuning-vllm; see UPSTREAM.md. The fitting of recommended values into
the search space is adapted from kryvokhyzha/vllm-tuner
(``StudyController.enqueue_recommended_trial``, MIT, see THIRD_PARTY_LICENSES.md).

A starting point is a named set of settings, e.g. GPU-15's recommended serving settings,
written with the same names as the study's ``parameters``:

    starting_points:
      - name: gpu15
        parameters:
          max_num_seqs: 96
          gpu_memory_utilization: 0.93
          enable_prefix_caching: true

Each value is fitted into the search space so Optuna accepts it as a point in the space:

* a range: clamped to [min, max] and snapped to the step (integers stay integers);
* a list of options: matched (``"32"`` matches ``32``), or the nearest numeric option;
* an on/off flag: ``true``/``false`` in any common spelling.

Settings the starting point doesn't mention take vLLM's default where the search space can
express it: a ``null`` option (flag left off) or an ``auto`` option. Only settings with no
such option are left to the sampler. Those, and settings that aren't in the search space
(which can't be applied), are reported, so the comparison with the starting point says what
it actually ran.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

from .parameters import (
    BooleanParameter,
    EnvironmentParameter,
    ListParameter,
    ParameterConfig,
    RangeParameter,
)

logger = logging.getLogger(__name__)

# Speculative decoding's search parameters (core/speculative.py) are not in `parameters`;
# a starting point may set them directly by these names.
SPECULATIVE_PARAMETER_PREFIX = "spec_"

# Options that mean "whatever vLLM does by default", in order of preference.
DEFAULT_OPTIONS = (None, "auto")

_TRUE = {"true", "1", "yes", "on"}
_FALSE = {"false", "0", "no", "off"}


@dataclass
class StartingPoint:
    """A named set of settings to try first."""

    name: str
    parameters: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name or not isinstance(self.name, str):
            raise ValueError("Each starting point needs a name")
        if not isinstance(self.parameters, dict) or not self.parameters:
            raise ValueError(f"Starting point {self.name!r} needs a mapping of parameters")


@dataclass
class FittedStartingPoint:
    """A starting point after fitting: what will be enqueued, and what changed or was lost."""

    name: str
    params: dict[str, Any]
    adjusted: dict[str, tuple[Any, Any]]  # name -> (asked, used)
    not_in_search_space: dict[str, Any]
    left_to_sampler: list[str]
    defaulted: list[str] = field(default_factory=list)  # unspecified: vLLM's default used

    def notes(self) -> list[str]:
        out = [f"{k}: {asked!r} -> {used!r}" for k, (asked, used) in self.adjusted.items()]
        out += [f"{k}={v!r} not applied (not in the search space)" for k, v in self.not_in_search_space.items()]
        if self.defaulted:
            out.append("vLLM default (not specified): " + ", ".join(self.defaulted))
        if self.left_to_sampler:
            out.append("chosen by the sampler: " + ", ".join(self.left_to_sampler))
        return out


def parse_starting_points(raw: Any) -> list[StartingPoint]:
    """Parse the top-level ``starting_points`` list from YAML."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise TypeError("starting_points must be a list")
    points = []
    for index, entry in enumerate(raw):
        if not isinstance(entry, dict) or set(entry) - {"name", "parameters"}:
            raise ValueError(
                f"starting_points[{index}] must be a mapping with 'name' and 'parameters'"
            )
        points.append(StartingPoint(name=entry.get("name"), parameters=entry.get("parameters")))
    names = [p.name for p in points]
    if len(set(names)) != len(names):
        raise ValueError("starting_points names must be unique")
    return points


def _as_bool(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return True if text in _TRUE else False if text in _FALSE else None


def _as_number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def fit_value(param: ParameterConfig, value: Any) -> tuple[bool, Any]:
    """Fit one value into one parameter's space: (fitted?, value)."""
    if isinstance(param, RangeParameter):
        number = _as_number(value)
        if number is None:
            return False, value
        low, high = float(param.min_value), float(param.max_value)
        number = min(max(number, low), high)
        if param.step:
            steps = round((number - low) / float(param.step))
            number = min(low + steps * float(param.step), high)
        if param.data_type is int:
            return True, int(round(number))
        return True, round(number, 10)
    if isinstance(param, BooleanParameter):
        flag = _as_bool(value)
        return (flag is not None), flag
    if isinstance(param, (ListParameter, EnvironmentParameter)):
        options = list(param.options)
        for option in options:
            if option == value or str(option) == str(value):
                return True, option
            if isinstance(option, bool) and _as_bool(value) is option:
                return True, option
        number = _as_number(value)
        numeric = [(o, _as_number(o)) for o in options if _as_number(o) is not None]
        if number is not None and numeric and len(numeric) == len(options):
            return True, min(numeric, key=lambda pair: abs(pair[1] - number))[0]
        return False, value
    return False, value


def fit_starting_point(
    point: StartingPoint, parameters: Mapping[str, ParameterConfig]
) -> FittedStartingPoint:
    """Fit a starting point into the study's search space (enabled parameters only)."""
    enabled = {name: p for name, p in parameters.items() if p.enabled}
    params: dict[str, Any] = {}
    adjusted: dict[str, tuple[Any, Any]] = {}
    lost: dict[str, Any] = {}
    for name, value in point.parameters.items():
        if name.startswith(SPECULATIVE_PARAMETER_PREFIX):
            params[name] = value  # validated by Optuna when the trial suggests it
            continue
        param = enabled.get(name)
        if param is None:
            lost[name] = value
            continue
        ok, fitted = fit_value(param, value)
        if not ok:
            lost[name] = value
            continue
        params[name] = fitted
        if fitted != value or type(fitted) is not type(value):
            if not (_as_number(fitted) is not None and _as_number(fitted) == _as_number(value)):
                adjusted[name] = (value, fitted)
    defaulted = []
    for name in sorted(enabled):
        if name in params:
            continue
        default = _default_option(enabled[name])
        if default is not _NO_DEFAULT:
            params[name] = default
            defaulted.append(name)
    left = sorted(name for name in enabled if name not in params)
    return FittedStartingPoint(point.name, params, adjusted, lost, left, defaulted)


_NO_DEFAULT = object()


def _default_option(param: ParameterConfig) -> Any:
    """The option meaning "vLLM's default" (null, else "auto"), or _NO_DEFAULT."""
    options = getattr(param, "options", None)
    if not isinstance(param, (ListParameter, EnvironmentParameter)) or not options:
        return _NO_DEFAULT
    for default in DEFAULT_OPTIONS:
        if default in options:
            return default
    return _NO_DEFAULT


def enqueue_starting_points(study: Any, points: list[StartingPoint], parameters) -> list[FittedStartingPoint]:
    """Enqueue every starting point (skipped if an identical one is already queued or run)."""
    fitted_points = []
    for point in points:
        fitted = fit_starting_point(point, parameters)
        if not fitted.params:
            logger.warning("Starting point %r has no settings in the search space; skipped", point.name)
            continue
        for note in fitted.notes():
            logger.warning("Starting point %r: %s", point.name, note)
        study.enqueue_trial(
            fitted.params,
            user_attrs={
                "starting_point": point.name,
                "starting_point_notes": fitted.notes(),
            },
            skip_if_exists=True,
        )
        logger.info("Enqueued starting point %r: %s", point.name, fitted.params)
        fitted_points.append(fitted)
    return fitted_points
