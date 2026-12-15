"""Symptoms: readable signals derived from a trial's measurements (MME, MOD-137).

Rules are written against these names rather than raw metric keys, so a rule reads like
the tuning reference ("preemptions > 0") and survives metric renames: only this table
changes.

Sources, all already stored on each trial by MOD-136:

* the ``metrics`` user attribute: GuideLLM results, ``vllm_*`` metrics scraped from
  ``/metrics`` during the benchmark (DIAGNOSTIC_VLLM_METRICS in core/config.py), and
  ``gpu_*`` readings from GPU capture;
* other user attributes: the quality check's ``quality_token_agreement``.

Counters and histograms are scraped as the change over the benchmark window (the ``max``
stat), so a histogram's mean is ``sum / count`` of those changes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

Values = Mapping[str, Any]


@dataclass(frozen=True)
class Symptom:
    name: str
    unit: str
    description: str
    read: Callable[[Values, Values], Optional[float]]  # (metrics, user_attrs) -> value


def _num(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if number != number else number  # NaN


def _metric(key: str) -> Callable[[Values, Values], Optional[float]]:
    return lambda metrics, attrs: _num(metrics.get(key))


def _attr(key: str) -> Callable[[Values, Values], Optional[float]]:
    return lambda metrics, attrs: _num(attrs.get(key))


def _ratio(top: str, bottom: str) -> Callable[[Values, Values], Optional[float]]:
    def read(metrics: Values, attrs: Values) -> Optional[float]:
        a, b = _num(metrics.get(top)), _num(metrics.get(bottom))
        return None if a is None or not b else a / b

    return read


def _histogram_mean(name: str) -> Callable[[Values, Values], Optional[float]]:
    return _ratio(f"vllm_{name}_sum_max", f"vllm_{name}_count_max")


SYMPTOMS: dict[str, Symptom] = {
    s.name: s
    for s in [
        # Memory and scheduling (vLLM /metrics)
        Symptom("kv_cache_max", "fraction", "Peak KV cache use (0-1).",
                _metric("vllm_kv_cache_usage_perc_max")),
        Symptom("kv_cache_mean", "fraction", "Mean KV cache use (0-1).",
                _metric("vllm_kv_cache_usage_perc_mean")),
        Symptom("preemptions", "count", "Requests preempted during the benchmark.",
                _metric("vllm_num_preemptions_total_max")),
        Symptom("waiting_max", "requests", "Most requests waiting in vLLM's queue at once.",
                _metric("vllm_num_requests_waiting_max")),
        Symptom("running_max", "requests", "Most requests running at once.",
                _metric("vllm_num_requests_running_max")),
        Symptom("prefix_hit_rate", "fraction", "Prefix cache hits over queries.",
                _ratio("vllm_prefix_cache_hits_total_max", "vllm_prefix_cache_queries_total_max")),
        # KV cache capacity vLLM allocated for the trial's settings (cache_config_info)
        Symptom("kv_capacity_tokens", "tokens", "KV cache size in tokens.",
                _metric("vllm_kv_cache_size_tokens")),
        Symptom("kv_max_concurrency", "requests", "Full-length requests the KV cache holds at once.",
                _metric("vllm_kv_cache_max_concurrency")),
        # Where a request's time goes (vLLM histograms)
        Symptom("queue_time_mean_s", "s", "Mean time a request waited before scheduling.",
                _histogram_mean("request_queue_time_seconds")),
        Symptom("prefill_time_mean_s", "s", "Mean prefill time per request.",
                _histogram_mean("request_prefill_time_seconds")),
        Symptom("decode_time_mean_s", "s", "Mean decode time per request.",
                _histogram_mean("request_decode_time_seconds")),
        # What the client saw (GuideLLM)
        Symptom("throughput_tok_s", "tok/s", "Output tokens per second.",
                _metric("output_tokens_per_second_mean")),
        Symptom("ttft_p95_ms", "ms", "Time to first token, p95.",
                _metric("time_to_first_token_ms_p95")),
        Symptom("itl_p50_ms", "ms", "Inter-token latency, median.",
                _metric("inter_token_latency_ms_median")),
        Symptom("itl_p99_ms", "ms", "Inter-token latency, p99.",
                _metric("inter_token_latency_ms_p99")),
        Symptom("latency_p95_s", "s", "Request latency, p95.",
                _metric("request_latency_p95")),
        Symptom("requests_errored", "requests", "Requests that errored.",
                _metric("requests_errored")),
        # The GPU (GPU capture)
        Symptom("gpu_util_mean", "%", "Mean GPU utilization.", _metric("gpu_util_mean")),
        Symptom("throttle_fraction", "fraction", "Share of samples with clocks slowed down.",
                _metric("gpu_throttle_fraction")),
        # Answers (quality check)
        Symptom("agreement", "fraction", "Token agreement with the baseline's answers.",
                _attr("quality_token_agreement")),
    ]
}


def read_symptoms(metrics: Values, user_attrs: Optional[Values] = None) -> dict[str, float]:
    """Every symptom that could be read; unmeasured ones are left out."""
    attrs = user_attrs or {}
    out: dict[str, float] = {}
    for name, symptom in SYMPTOMS.items():
        value = symptom.read(metrics or {}, attrs)
        if value is not None:
            out[name] = value
    return out


def trial_symptoms(trial: Any) -> dict[str, float]:
    """Symptoms of an Optuna trial (FrozenTrial or Trial) from its stored attributes."""
    attrs = dict(trial.user_attrs)
    return read_symptoms(attrs.get("metrics") or {}, attrs)
