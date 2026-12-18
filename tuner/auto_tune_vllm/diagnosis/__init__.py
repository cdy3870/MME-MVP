"""Diagnosis-driven tuning (MME, MOD-137). Not in upstream; see UPSTREAM.md.

One rulebook, used twice:

* **static**: before any run, sizing rules turn what we know (recorded traffic, the model,
  the hardware, the latency target and cost cap) into a first recommendation, which the
  study enqueues as a starting point (``migration_eval.gpu.sizing`` in the main package:
  ``starting_point_parameters`` gives the ``starting_points:`` entry, so the tuner needs no
  dependency on it);
* **live**: between trials, diagnosis rules read what the best trial measured (its
  *symptoms*), pick the change with the biggest expected gain that hasn't been tried, and
  enqueue it. After the trial, the change is kept only if the symptom went away and the
  expected metric moved by more than the noise.

Pieces:

* ``rules.py``: the rulebook format and loader (rules are YAML data, not code);
* ``conditions.py``: the small expression language of a rule's ``when``;
* ``symptoms.py``: named, readable signals derived from a trial's metrics
  (``preemptions``, ``kv_cache_max``, ``queue_time_mean_s``, ...);
* ``planner.py``: diagnose a trial, propose the next change, judge the result;
* ``rulebook.yaml``: the starting rulebook (vLLM Tuning Reference rows, single GPU).

Optuna stays the study's storage and bookkeeping; its sampler only fine-tunes what the rules
point at and explores when no rule fires.
"""

from .config import DiagnosisConfig, parse_diagnosis
from .rules import Rule, Rulebook, load_rulebook

__all__ = ["DiagnosisConfig", "Rule", "Rulebook", "load_rulebook", "parse_diagnosis"]
