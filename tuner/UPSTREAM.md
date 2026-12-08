# Upstream

This directory is a fork of [InseeFrLab/auto-tuning-vllm](https://github.com/InseeFrLab/auto-tuning-vllm)
at commit `556fa8e` (2026-11-25), licensed under the Apache License 2.0 (see `LICENSE`). That
project builds on [openshift-psap/auto-tuning-vllm](https://github.com/openshift-psap/auto-tuning-vllm)
(Apache 2.0).

Copied: `auto_tune_vllm/`, `tests/`, `examples/`, `docs/` (Markdown and images),
`scripts/generate_vllm_defaults.py`, `LICENSE`, `README.md`, `CHANGELOG.md`, `pyproject.toml`.
Not copied: the website, the Optuna dashboard database, CI workflows and AI-assistant notes.

It is the tuning engine for MOD-136 (single-GPU tuning spike). Code taken from
[kryvokhyzha/vllm-tuner](https://github.com/kryvokhyzha/vllm-tuner) (MIT) is marked where it is used.

## Changes from upstream

As the Apache License 2.0 (section 4b) asks, every file changed here carries a note saying so,
and this list records what changed.

| File | Change |
|---|---|
| `pyproject.toml` | `vllm`, `guidellm` moved to the `serve` extra and BoTorch/GPyTorch to `botorch`: the code runs vLLM and GuideLLM as programs and does not import them. |
| `auto_tune_vllm/core/speculative.py` | Real rejection sampling is the default (synthetic acceptance only when `synthetic_acceptance_rates`/`_length` is set); `ngram` method added (no draft model; `prompt_lookup_max`/`_min` sent only for ngram). |
| `auto_tune_vllm/core/outcomes.py` | New. Result constraints (`optimization.result_constraints`), safe metric expressions accepting `vllm_<name>_<stat>`, failures reported as infeasible. |
| `auto_tune_vllm/core/config.py` | Objectives accept `vllm_*` metrics; `result_constraints` field; scraped vLLM metrics include those used by objectives and constraints; `vllm_*_median` keeps its suffix. |
| `auto_tune_vllm/core/study_controller.py` | Trials are reported through `_report_result`/`_report_failure`: constraints set with `Trial.set_constraint`, failures told COMPLETE with stand-in values, a violated `trial_failed` constraint and `failure_reason` (upstream told FAIL, which TPE ignores, so it kept proposing failing settings). Failed-duplicate check covers these. |
| `auto_tune_vllm/execution/trial_controller.py` | Objective extraction keeps `vllm_*` ids as they are (they may end in `_max`/`_min`). |
| `pyproject.toml` | Requires `optuna>=5.0` (`Trial.set_constraint`). |
| `tests/core/test_speculative_decoding.py` | Updated for real mode; tests for real mode and ngram. |
| `tests/core/test_study_controller_baseline_behavior.py` | Stub config and trial completed (`log_metrics`, `result_constraints`, `set_constraint`); the tests previously passed through an exception path. |
| `tests/core/test_outcomes.py` | New. |
| `auto_tune_vllm/core/starting_points.py` | New. `starting_points` (e.g. GPU-15's settings) fitted into the search space and enqueued first; fitting adapted from kryvokhyzha/vllm-tuner (MIT). |
| `auto_tune_vllm/core/quality.py` | New. Quality check: answers paired by prompt, exact match and token agreement against the first baseline, noise floor from baseline repeats, `quality` constraint. |
| `auto_tune_vllm/core/config.py` | `baseline.repeats`; `starting_points`; `quality` block (needs a real-text dataset, refuses synthetic speculative acceptance, switches the benchmark to greedy with kept answers). |
| `auto_tune_vllm/core/study_controller.py` | Baseline repeats; starting points enqueued after the baselines; quality check in `_report_result` (reference and noise floor kept as study user attributes, so a resumed study reloads them). |
| `auto_tune_vllm/benchmarks/config.py` | `quality_check`, `max_tokens`. |
| `auto_tune_vllm/benchmarks/providers.py` | With `quality_check`: `extras.body.temperature=0` and no `sample_size` (keep every answer); `max_tokens`; results carry `benchmark_results_file`. |
| `tests/core/test_starting_points.py`, `tests/core/test_quality.py` | New. |
| `auto_tune_vllm/executables.py` | New. `AUTO_TUNE_VLLM_PYTHON`, `AUTO_TUNE_GUIDELLM`, `AUTO_TUNE_MIGRATION_EVAL`: vLLM, GuideLLM and migration-eval may live in other environments. |
| `auto_tune_vllm/execution/trial_controller.py` | vLLM started with `AUTO_TUNE_VLLM_PYTHON`; environment check uses the configured commands; GPU capture started and stopped around the benchmark; diagnostic vLLM metrics always scraped (`metrics_scraping.vllm.diagnostics`); `gpu_*` ids kept as they are. |
| `auto_tune_vllm/benchmarks/providers.py`, `trace_replay.py` | GuideLLM run as `AUTO_TUNE_GUIDELLM`; results carry request counts (`requests_successful/errored/incomplete/total`). |
| `auto_tune_vllm/execution/gpu_capture.py` | New. `migration-eval gpu capture` during each benchmark, then `gpu assess`; flat `gpu_*` metrics and machine readings (rows 8, 10, 12). |
| `auto_tune_vllm/core/config.py` | `GpuCaptureConfig` under `metrics_scraping.gpu_capture`; `metrics_scraping.vllm.diagnostics` and `DIAGNOSTIC_VLLM_METRICS`; `confirmation` block. |
| `auto_tune_vllm/core/outcomes.py` | Objectives and constraints may also use `gpu_*` metrics. |
| `auto_tune_vllm/core/trial.py` | A `None` value leaves the flag or environment variable unset (vLLM's default), so options like `[null, fp8]` work. |
| `auto_tune_vllm/core/study_controller.py` | Numeric metrics, machine readings and GPU findings kept on each trial (`metrics` user attribute); confirmation reruns after the search. |
| `auto_tune_vllm/core/confirmation.py` | New. Reruns of baseline, starting points and best trial, interleaved, with exact settings rebuilt without the sampler. |
| `auto_tune_vllm/reporting/results_table.py` | New. `results.md` / `results.json`: baseline, starting points, best feasible trial, counts, gains, confirmation means and real-or-noise verdicts. |
| `auto_tune_vllm/cli/main.py` | Writes the results table after a study. |
| `examples/mme_qwen3_8b_l40.yaml` | New. The MOD-136 study for Qwen3-8B on an L40. |
| `tests/execution/test_trial_controller_vllm_metrics.py` | Updated for diagnostics on by default. |
| `tests/execution/test_gpu_capture.py`, `tests/core/test_results_table.py`, `tests/core/test_confirmation.py`, `tests/core/test_mme_example_config.py` | New. |
| `auto_tune_vllm/reporting/html_report.py` | New. `report.html`: summary cards, baseline/starting points/best side by side with gains, settings, confirmation verdicts, trade-off chart with a feasible front, objective by trial, KV cache and preemptions, agreement, GPU utilization, Optuna's analysis charts, every trial with its status and failure reason. Light and dark themes; Plotly.js embedded when `plotly` is installed. Adapted from kryvokhyzha/vllm-tuner (MIT). |
| `auto_tune_vllm/core/config.py` | Fix: `objective:`/`objectives:` without `approach:` fell through to the default and silently replaced the configured objective; the approach is now inferred. |
| `auto_tune_vllm/core/starting_points.py` | Settings a starting point doesn't mention take vLLM's default where the space has a `null` or `auto` option. |
| `auto_tune_vllm/reporting/results_table.py`, `core/confirmation.py` | A baseline that breaks a result constraint is still the reference (gains) and is still rerun; confirmation summaries use every rerun that ran. |
| `auto_tune_vllm/cli/main.py` | Also writes `report.html`. |
| `pyproject.toml` | `report` extra (`plotly`). |
| `tests/core/test_html_report.py` | New (includes a JavaScript syntax check when `node` is available). |
| `pyproject.toml` | `pandas` declared; it was only installed along with vLLM/GuideLLM, which are now optional. |
| `auto_tune_vllm/execution/trial_controller.py` | Environment check no longer imports vLLM and GuideLLM in the tuner's Python; they're checked as the `AUTO_TUNE_*` commands. |
| `auto_tune_vllm/utils/vllm_cli_parser.py` | vLLM's version and `serve --help` come from `AUTO_TUNE_VLLM_PYTHON` when set. Fix: `python -m vllm` isn't runnable; help now comes from `vllm.entrypoints.cli.main serve --help=all`. |
| `auto_tune_vllm/benchmarks/providers.py` | Fix: `hf://` datasets loaded with `split=train`; without a split GuideLLM 0.7 got a `DatasetDict` and failed every benchmark. |
| `auto_tune_vllm/core/study_controller.py` | On resume, baseline runs and starting points already in the study are skipped (they also hold the quality reference). |
| `tests/core/test_starting_points.py`, `tests/core/test_study_controller_baseline_behavior.py` | Resume test; `get_trials` on the study stub. |
