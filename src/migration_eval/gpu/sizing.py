"""MOD-137 (GPU-15): static sizing of a vLLM deployment from recorded traffic.

Before anything runs, turn what we know into a first recommendation:

* **traffic**, from the recorder's logs, in the *target* model's tokens (`usage` holds the
  source provider's counts; vLLM's limits are in the target's tokens). Lengths come from the
  partner's migration-eval run when it included the target model (its own counts, read from
  the result cache), else a recount with the target's tokenizer, else `usage` scaled by the
  measured target/source ratio. Plus peak concurrency, and how much of the prompts a prefix
  cache would reuse (needs the tokenizer);
* **the model**, from its `config.json`: layers, KV heads and head size (KV cache per
  token), maximum context, and weight size;
* **GPUs**, from `catalog/gpu_prices.yaml` (GPU-10): memory and hourly price;
* **targets**: the monthly cost cap. Latency targets are checked by the live loop, not here:
  the incumbent's latency from the partner's migration-eval report becomes the study's limit
  (`incumbent_targets`, `result_constraints`, `study_inputs`), and its cost the comparison.

Output: a `ServingSizing`: the cheapest priced GPU type and count that fit, its monthly cost,
and vLLM settings as a `ServingSettings` (the same shape as the partner's current settings,
GPU-4/GPU-14), each with a reason. Every computed figure is an `Estimate` (GPU-8).

The tuner (`tuner/`, MOD-136) takes the settings as a starting point:
`starting_point_parameters(sizing.settings)` gives the mapping for its `starting_points:`
YAML block. The live loop then measures and corrects them.

Sizing rules:

* `max_model_len`: longest prompt plus the most output any request asked for (or produced,
  when no request set a limit), rounded up to MAX_MODEL_LEN_STEP, capped at the model's
  maximum context;
* KV cache: peak concurrency x tokens per sequence x KV bytes per token; low uses p50
  prompt and output lengths, high uses p99 prompt plus the output limit. Sizing fits *high*;
* GPU type and count: the cheapest type and tensor-parallel size (TP_SIZES) whose memory,
  at GPU_MEMORY_UTILIZATION and less RUNTIME_OVERHEAD_GIB per GPU, holds the weights plus
  the high KV estimate, within the cost cap;
* `max_num_seqs`: peak concurrency;
* prefix caching: on when at least PREFIX_CACHING_MIN_SHARE of prompt blocks would hit.
  vLLM's default is on, so below that it is left at the default with the reason;
* `dtype` from bytes per parameter; `tensor_parallel_size` from the count;
* chunked prefill and `max_num_batched_tokens`: vLLM's defaults, tuned by the live loop
  (row 6), which can measure what they do to token gaps.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Protocol

from pydantic import BaseModel, Field

from migration_eval.cache import ResultCache, cache_key
from migration_eval.gpu.costs import HOURS_PER_MONTH, MIN_TOKEN_SPAN, monthly_cost, savings
from migration_eval.gpu.labels import Estimate
from migration_eval.gpu.prices import GpuPrice, PriceTable, match_gpu
from migration_eval.gpu.serving import ServingSettings
from migration_eval.metrics import percentile
from migration_eval.replay import arrival_offsets, select_sample
from migration_eval.request_builders import build_openai_chat
from migration_eval.models import CallRecord
from migration_eval.models.report import Report

GIB = 1024**3
BLOCK_SIZE = 16  # vLLM's default KV cache block size, in tokens
GPU_MEMORY_UTILIZATION = 0.90  # vLLM's default budget
RUNTIME_OVERHEAD_GIB = 2.0  # per GPU: activations, CUDA graphs, the CUDA context
TP_SIZES = (1, 2, 4, 8)
MAX_MODEL_LEN_STEP = 256
PREFIX_CACHING_MIN_SHARE = 0.10
DTYPES = {2.0: "bfloat16", 4.0: "float32"}


class Tokenizer(Protocol):
    """The target model's tokenizer; a Hugging Face tokenizer fits. `apply_chat_template` is
    used when present, so prompt counts include the model's own message formatting."""

    def encode(self, text: str) -> list[int]: ...


class TrafficProfile(BaseModel):
    """What the recorded traffic needs, in the target model's tokens."""

    requests: int  # records with a prompt that could be counted
    prompt_tokens_p50: float
    prompt_tokens_p99: float
    prompt_tokens_max: int
    output_tokens_p50: float | None  # re-counted answers; None when no record kept its answer
    output_tokens_max: int | None
    output_tokens_requested_max: int | None  # largest max_output_tokens; None when none set
    peak_concurrency: int  # most calls in flight at once, at the logged pace
    prefix_hit_share: float | None  # share of full prompt blocks a prefix cache would reuse; None without a tokenizer
    length_sources: dict[str, int] = {}  # where prompt lengths came from: run, tokenizer, scaled usage
    missing: list[str] = []  # what couldn't be counted, and why


class ModelFacts(BaseModel):
    """What sizing needs to know about the model."""

    name: str
    parameters_b: float  # billions
    bytes_per_parameter: float  # 2 for BF16/FP16, 1 for FP8
    layers: int
    kv_heads: int
    head_dim: int
    max_context: int

    @classmethod
    def from_hf_config(cls, name: str, config: dict[str, Any], parameters_b: float, bytes_per_parameter: float = 2.0) -> ModelFacts:
        """From a Hugging Face `config.json`. The parameter count isn't in it: pass it in."""
        heads = config["num_attention_heads"]
        return cls(
            name=name,
            parameters_b=parameters_b,
            bytes_per_parameter=bytes_per_parameter,
            layers=config["num_hidden_layers"],
            kv_heads=config.get("num_key_value_heads") or heads,
            head_dim=config.get("head_dim") or config["hidden_size"] // heads,
            max_context=config["max_position_embeddings"],
        )

    def kv_bytes_per_token(self, kv_bytes: float = 2.0) -> float:
        """K and V, every layer: 2 x layers x kv_heads x head_dim x bytes per value."""
        return 2 * self.layers * self.kv_heads * self.head_dim * kv_bytes

    def weights_gib(self) -> float:
        return self.parameters_b * 1e9 * self.bytes_per_parameter / GIB


class Targets(BaseModel):
    max_monthly_cost_usd: float | None = None  # compared with the low end of the cost
    # For the live loop (result constraints); not used by static sizing.
    ttft_p95_ms: float | None = None
    latency_p95_s: float | None = None


class ServingSizing(BaseModel):
    gpu: GpuPrice | None  # None when nothing priced fits
    count: int | None
    monthly_cost: Estimate | None
    weights_gib: float
    kv_cache_gib: Estimate
    settings: ServingSettings
    reasons: dict[str, str]  # setting -> why
    missing: list[str] = []


# --- traffic ---------------------------------------------------------------------------------


def _content_text(content: Any) -> str:
    """A message's content as text: text parts, tool results, and tool calls as JSON."""
    if isinstance(content, str):
        return content
    parts = []
    for part in content or []:
        p = getattr(part, "root", part)
        if p.type == "text":
            parts.append(p.text)
        elif p.type == "tool_result":
            parts.append(p.content)
        elif p.type == "tool_call":
            parts.append(json.dumps({"name": p.name, "arguments": p.arguments if p.arguments is not None else p.arguments_raw}))
    return "\n".join(parts)


def prompt_token_ids(record: CallRecord, tokenizer: Tokenizer) -> list[int] | None:
    """The prompt as the target model would see it, as token ids; None without messages.

    With `apply_chat_template`, messages go through the model's own template (tool
    definitions included); otherwise roles and texts are joined, which undercounts the
    template's few tokens per message. Images are not counted.
    """
    request = record.request
    if request is None or not request.messages:
        return None
    messages = [{"role": m.role, "content": _content_text(m.content)} for m in request.messages]
    tools = (
        [{"type": "function", "function": {"name": t.name, "description": t.description or "", "parameters": t.input_schema or {}}} for t in request.tools]
        if request.tools
        else None
    )
    template = getattr(tokenizer, "apply_chat_template", None)
    if template is not None:
        return list(template(messages, tools=tools, tokenize=True, add_generation_prompt=True))
    text = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
    if tools:
        text = json.dumps(tools) + "\n" + text
    return list(tokenizer.encode(text))


def peak_concurrency(records: Iterable[CallRecord]) -> int:
    """Most calls in flight at once, from started_at/completed_at (sweep line). A call
    without completed_at ends at started_at + latency.total_ms; without either, it's left out.
    A call ending exactly when another starts doesn't overlap it."""
    events: list[tuple[Any, int]] = []
    for r in records:
        end = r.completed_at
        if end is None and r.latency is not None and r.latency.total_ms is not None:
            end = r.started_at + timedelta(milliseconds=r.latency.total_ms)
        if r.started_at is None or end is None:
            continue
        events.append((r.started_at, 1))
        events.append((end, -1))
    events.sort(key=lambda e: (e[0], e[1]))  # ends (-1) before starts (+1) at the same time
    current = peak = 0
    for _, delta in events:
        current += delta
        peak = max(peak, current)
    return peak


def block_hashes(token_ids: Sequence[int], block_size: int = BLOCK_SIZE) -> list[int]:
    """Chained hashes of the full blocks, like vLLM's prefix cache: each block's hash covers
    every token before it, so equal hashes mean equal prefixes. The last partial block
    isn't cached and isn't hashed."""
    hashes, parent = [], None
    for start in range(0, len(token_ids) - block_size + 1, block_size):
        parent = hash((parent, tuple(token_ids[start : start + block_size])))
        hashes.append(parent)
    return hashes


def prefix_hit_share(prompts: Iterable[Sequence[int]], block_size: int = BLOCK_SIZE) -> float:
    """Share of full prompt blocks that a prefix cache would reuse, prompts taken in order.

    Each prompt hits on its leading blocks already seen, up to the first miss. The cache
    never evicts here, so this is an upper bound; the live run's prefix_hit_rate measures it.
    """
    seen: set[int] = set()
    hits = total = 0
    for ids in prompts:
        hashes = block_hashes(ids, block_size)
        total += len(hashes)
        for h in hashes:
            if h not in seen:
                break
            hits += 1
        seen.update(hashes)
    return hits / total if total else 0.0


class RunCounts(BaseModel):
    """Token counts the target model itself reported for one record, from a migration-eval
    run that included it as a candidate (EVL-3 replay: `ReplayResult.input_tokens/output_tokens`)."""

    input_tokens: int | None = None
    output_tokens: int | None = None


def counts_from_cache(records: Iterable[CallRecord], cache: ResultCache, provider: str, model: str, replica: int = 0) -> dict[str, RunCounts]:
    """The target model's counts for each record a run cached (cache.py: keyed by provider,
    model and the record's request). Records the run didn't replay are left out.

    `provider`/`model` name the target as the run called it, e.g. an API provider serving the
    same open model we'd self-host ("together", "Qwen/Qwen3-8B").
    """
    out: dict[str, RunCounts] = {}
    for r in records:
        if r.request is None:
            continue
        hit = cache.get(cache_key(provider, model, r.request, replica))
        if hit is not None and (hit.input_tokens is not None or hit.output_tokens is not None):
            out[r.id] = RunCounts(input_tokens=hit.input_tokens, output_tokens=hit.output_tokens)
    return out


def _ratio(pairs: list[tuple[int, int]]) -> float | None:
    """Target tokens per source token over (target, source) pairs; None without any."""
    source = sum(s for _, s in pairs)
    return sum(t for t, _ in pairs) / source if pairs and source else None


def profile_traffic(
    records: Sequence[CallRecord],
    tokenizer: Tokenizer | None = None,
    run_counts: Mapping[str, RunCounts] | None = None,
) -> TrafficProfile:
    """What the recorded traffic needs, in the target model's tokens.

    Each record's prompt and output length comes from the first source that has it:

    1. **run**: the target model's own count from a migration-eval run (`run_counts`, e.g.
       `counts_from_cache`). Exact, and the output is the target's own answer;
    2. **tokenizer**: a recount with the target's tokenizer (the prompt through its chat
       template; the output is the *source* model's answer re-counted);
    3. **scaled usage**: the record's `usage` (the source provider's count) times the ratio
       of target to source tokens measured on records that have both. A run replays a sample,
       so this covers the rest of the traffic, including its longest requests. With nothing
       to measure the ratio on, `usage` as it is, labelled "usage (unscaled)".

    The prefix share needs token ids, so only the tokenizer gives it; without one it's None
    (unknown) and sizing leaves prefix caching at vLLM's default.

    Records are taken in started_at order (pass one component's: profile.records_for_component).
    Raise ValueError when no record's prompt length could be found.
    """
    ordered = sorted(records, key=lambda r: r.started_at)
    run_counts = run_counts or {}
    ids_by_record: dict[str, list[int]] = {}
    if tokenizer is not None:
        for r in ordered:
            ids = prompt_token_ids(r, tokenizer)
            if ids is not None:
                ids_by_record[r.id] = ids

    def usage(r: CallRecord, field: str) -> int | None:
        return getattr(r.usage, field) if r.usage is not None else None

    def run(r: CallRecord, field: str) -> int | None:
        counts = run_counts.get(r.id)
        return getattr(counts, field) if counts is not None else None

    # Target-per-source ratios, from records with a target count (run, else tokenizer) and a usage count.
    in_ratio = _ratio([(t, s) for r in ordered
                       if (t := run(r, "input_tokens") or (len(ids_by_record[r.id]) if r.id in ids_by_record else None))
                       and (s := usage(r, "input_tokens"))])  # fmt: skip
    out_ratio = _ratio([(t, s) for r in ordered if (t := run(r, "output_tokens")) and (s := usage(r, "output_tokens"))])
    # Nothing in the target's tokens to compare with: the source's counts, unscaled (labelled).
    unscaled = in_ratio is None
    in_ratio = 1.0 if in_ratio is None else in_ratio
    out_ratio = in_ratio if out_ratio is None else out_ratio

    scaled = "usage (unscaled)" if unscaled else "scaled usage"
    sources = {"run": 0, "tokenizer": 0, scaled: 0}
    prompts: list[float] = []
    outputs: list[float] = []
    requested: list[int] = []
    for r in ordered:
        if (n := run(r, "input_tokens")) is not None:
            prompts.append(float(n)); sources["run"] += 1  # fmt: skip
        elif r.id in ids_by_record:
            prompts.append(float(len(ids_by_record[r.id]))); sources["tokenizer"] += 1  # fmt: skip
        elif (n := usage(r, "input_tokens")) is not None:
            prompts.append(n * in_ratio); sources[scaled] += 1  # fmt: skip
        else:
            continue
        if (n := run(r, "output_tokens")) is not None:
            outputs.append(float(n))
        elif tokenizer is not None and r.response is not None and r.response.text:
            outputs.append(float(len(tokenizer.encode(r.response.text))))
        elif (n := usage(r, "output_tokens")) is not None:
            outputs.append(n * out_ratio)
        params = r.request.parameters if r.request else None
        if params is not None and params.max_output_tokens is not None:
            requested.append(params.max_output_tokens)
    if not prompts:
        raise ValueError(
            "no prompt length: no record has the target model's count from a run, a prompt to "
            "re-count with a tokenizer, or usage to scale"
        )

    missing = []
    if len(prompts) < len(ordered):
        missing.append(f"{len(ordered) - len(prompts)} of {len(ordered)} records have no prompt length")
    if not outputs:
        missing.append("no output lengths: no run counts, kept answers or usage")
    elif len(outputs) < len(prompts):
        missing.append(f"{len(prompts) - len(outputs)} of {len(prompts)} records have no output length")
    if sources[scaled] and unscaled:
        missing.append(
            f"{sources[scaled]} lengths are the source provider's token counts, not the target's: "
            "no run counts or tokenizer to convert them (tokenizers commonly differ by 10-30%)"
        )
    elif sources[scaled]:
        missing.append(
            f"{sources[scaled]} prompt lengths estimated from the source provider's usage "
            f"x {in_ratio:.3f} (target tokens per source token)"
        )
    if tokenizer is None:
        missing.append("no tokenizer: prefix sharing unknown")
    return TrafficProfile(
        requests=len(prompts),
        prompt_tokens_p50=percentile(prompts, 50),
        prompt_tokens_p99=percentile(prompts, 99),
        prompt_tokens_max=math.ceil(max(prompts)),
        output_tokens_p50=percentile(outputs, 50) if outputs else None,
        output_tokens_max=math.ceil(max(outputs)) if outputs else None,
        output_tokens_requested_max=max(requested) if requested else None,
        peak_concurrency=peak_concurrency(ordered),
        prefix_hit_share=prefix_hit_share(ids_by_record[r.id] for r in ordered if r.id in ids_by_record) if ids_by_record else None,
        length_sources={k: v for k, v in sources.items() if v},
        missing=missing,
    )


# --- sizing ----------------------------------------------------------------------------------


def _round_up(value: float, step: int) -> int:
    return int(math.ceil(value / step) * step)


def size_serving(
    traffic: TrafficProfile,
    model: ModelFacts,
    prices: PriceTable,
    targets: Targets | None = None,
    tp_sizes: Sequence[int] = TP_SIZES,
) -> ServingSizing:
    """Apply the sizing rules (module docstring) and pick the cheapest priced fit."""
    targets = targets or Targets()
    reasons: dict[str, str] = {}
    missing = list(traffic.missing)

    output_limit = traffic.output_tokens_requested_max or traffic.output_tokens_max
    if output_limit is None:
        raise ValueError("no output length: no request set max_output_tokens and no answer was kept")
    output_typical = traffic.output_tokens_p50 if traffic.output_tokens_p50 is not None else output_limit
    longest = traffic.prompt_tokens_max + output_limit
    max_model_len = min(_round_up(longest, MAX_MODEL_LEN_STEP), model.max_context)
    reasons["max_model_len"] = (
        f"longest prompt ({traffic.prompt_tokens_max}) + "
        f"{'largest requested' if traffic.output_tokens_requested_max else 'longest recorded'} output ({output_limit}) "
        f"= {longest}, rounded up to {MAX_MODEL_LEN_STEP}"
        + (f", capped at the model's {model.max_context}" if longest > model.max_context else "")
    )
    if longest > model.max_context:
        missing.append(f"some requests need {longest} tokens, more than {model.name}'s {model.max_context}")

    concurrency = max(traffic.peak_concurrency, 1)
    per_token = model.kv_bytes_per_token()
    kv = Estimate(
        low=concurrency * (traffic.prompt_tokens_p50 + output_typical) * per_token / GIB,
        high=concurrency * min(traffic.prompt_tokens_p99 + output_limit, max_model_len) * per_token / GIB,
        unit="GiB",
        assumptions=[
            f"{concurrency} requests at once (peak at the logged pace)",
            "low: p50 prompt and output; high: p99 prompt plus the output limit",
            "BF16 KV cache",
        ],
    )
    weights = model.weights_gib()

    best: tuple[float, GpuPrice, int] | None = None
    for price in prices.prices:
        for n in tp_sizes:
            usable = n * (price.memory_gib * GPU_MEMORY_UTILIZATION - RUNTIME_OVERHEAD_GIB)
            if usable - weights < kv.high:
                continue
            cost = monthly_cost(n, price).low
            if targets.max_monthly_cost_usd is not None and cost > targets.max_monthly_cost_usd:
                continue
            if best is None or cost < best[0]:
                best = (cost, price, n)
            break  # more GPUs of this type only cost more
    gpu, count = (best[1], best[2]) if best else (None, None)
    if best is None and not prices.prices:
        missing.append("the GPU price list is empty: no GPU type or cost can be chosen until real prices are added")
    elif best is None:
        cap = f" within ${targets.max_monthly_cost_usd:g}/month" if targets.max_monthly_cost_usd is not None else ""
        missing.append(f"no priced GPU type fits {weights:.1f} GiB of weights + {kv.high:.1f} GiB of KV cache{cap} with up to {max(tp_sizes)} GPUs")
    else:
        reasons["gpu"] = (
            f"cheapest priced fit: {count} x {gpu.gpu} ({gpu.memory_gib} GiB each) holds {weights:.1f} GiB of weights "
            f"+ {kv.high:.1f} GiB of KV cache at {GPU_MEMORY_UTILIZATION:.0%} memory, less {RUNTIME_OVERHEAD_GIB:g} GiB per GPU"
        )

    reasons["max_num_seqs"] = f"peak concurrency in the logs ({traffic.peak_concurrency})"
    reasons["gpu_memory_utilization"] = f"vLLM's default ({GPU_MEMORY_UTILIZATION}); the live loop raises it if the KV cache runs out"
    prefix_caching: bool | None = None
    if traffic.prefix_hit_share is None:
        reasons["enable_prefix_caching"] = "vLLM's default: prefix sharing unknown (no tokenizer)"
    elif traffic.prefix_hit_share >= PREFIX_CACHING_MIN_SHARE:
        prefix_caching = True
        reasons["enable_prefix_caching"] = f"{traffic.prefix_hit_share:.0%} of prompt blocks repeat a cached prefix"
    else:
        reasons["enable_prefix_caching"] = f"vLLM's default: only {traffic.prefix_hit_share:.0%} of prompt blocks would hit"
    reasons["enable_chunked_prefill"] = "vLLM's default; the live loop tunes it with max_num_batched_tokens (row 6)"
    dtype = DTYPES.get(model.bytes_per_parameter)
    if dtype:
        reasons["dtype"] = f"{model.bytes_per_parameter:g} bytes per parameter"

    settings = ServingSettings(
        engine="vllm",
        source="sized",
        model=model.name,
        max_model_len=max_model_len,
        max_num_seqs=concurrency,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        enable_prefix_caching=prefix_caching,
        dtype=dtype,
        tensor_parallel_size=count if count and count > 1 else None,
        # The ticket's generic names, as for every ServingSettings.
        batch_size=concurrency,
        precision=dtype,
        gpu_memory_fraction=GPU_MEMORY_UTILIZATION,
    )
    return ServingSizing(
        gpu=gpu,
        count=count,
        monthly_cost=monthly_cost(count, gpu) if gpu and count else None,
        weights_gib=weights,
        kv_cache_gib=kv,
        settings=settings,
        reasons=reasons,
        missing=missing,
    )


VLLM_PARAMETERS = (
    "max_model_len", "max_num_seqs", "max_num_batched_tokens", "gpu_memory_utilization",
    "tensor_parallel_size", "dtype", "quantization", "kv_cache_dtype",
    "enable_prefix_caching", "enable_chunked_prefill",
)  # fmt: skip


def starting_point_parameters(settings: ServingSettings) -> dict[str, Any]:
    """vLLM settings for the tuner's `starting_points:` block; unset ones are left out, so
    the tuner uses vLLM's default for them."""
    return {name: getattr(settings, name) for name in VLLM_PARAMETERS if getattr(settings, name) is not None}


# --- facts for the tuner's diagnosis rules ---------------------------------------------------


def study_context(
    traffic: TrafficProfile,
    model: ModelFacts,
    gpu_memory_gib: float,
    gpu_count: int = 1,
    compute_capability: float | None = None,
    incumbent: IncumbentTargets | None = None,
) -> dict[str, Any]:
    """What the tuner's diagnosis rules know before any trial (`diagnosis.context` in the
    study YAML): the model, the GPUs and the traffic, as named numbers. The names are the
    tuner's facts (tuner/auto_tune_vllm/diagnosis/facts.py). Unknown values are left out.

    `gpu_memory_gib` and `compute_capability` come from a GpuInfo (the partner's GPUs:
    memory_total_mib / 1024) or a GpuPrice (ours: memory_gib).
    """
    output_limit = traffic.output_tokens_requested_max or traffic.output_tokens_max
    facts: dict[str, float | None] = {
        "gpu_memory_gib": gpu_memory_gib,
        "gpu_count": gpu_count,
        "compute_capability": compute_capability,
        "kv_bytes_per_token": model.kv_bytes_per_token(),
        "weights_gib": model.weights_gib(),
        "model_max_context": model.max_context,
        "longest_request_tokens": traffic.prompt_tokens_max + output_limit if output_limit else None,
        "prompt_tokens_p50": traffic.prompt_tokens_p50,
        "prompt_tokens_p99": traffic.prompt_tokens_p99,
        "output_tokens_p50": traffic.output_tokens_p50,
        "output_tokens_limit": output_limit,
        "peak_concurrency": traffic.peak_concurrency,
        "prefix_share": traffic.prefix_hit_share,
    }
    context: dict[str, Any] = {
        "version": 1,
        "model": model.name,
        "facts": {k: float(v) for k, v in facts.items() if v is not None},
        "notes": list(traffic.missing),
    }
    if incumbent is not None:  # for the tuner's report: what the tuned setup is compared with
        context["incumbent"] = incumbent.model_dump(mode="json")
    return context


# --- the incumbent, from the partner's migration-eval report ---------------------------------
#
# The tuner's baseline is the target model on vLLM's defaults: it isolates what settings do
# (quality reference, noise floor, gains). The incumbent, the model the partner calls today,
# sets the bar instead: its latency becomes the study's latency limit, its cost the figure
# the tuned setup is compared with, and the report's verdict on the target model (when the
# run included it, e.g. through an API provider) is the precondition that swapping is safe.


class IncumbentTargets(BaseModel):
    provider: str
    model: str
    latency_p50_s: float | None  # whole call, as the run replayed it
    latency_p95_s: float | None
    latency_calls: int
    cost_per_request_usd: float | None
    target: str | None = None  # "provider/model" of the candidate matched to the target model
    target_verdict: str | None = None  # safe_to_swap, swap_with_caveats, do_not_swap, insufficient_data
    target_agreement: float | None = None
    notes: list[str] = []


def _same_model(a: str, b: str) -> bool:
    """"Qwen/Qwen3-8B" matches "qwen3-8b" and "together/Qwen/Qwen3-8B": compare the last path
    part, case-insensitively."""
    return a.rsplit("/", 1)[-1].lower() == b.rsplit("/", 1)[-1].lower()


def incumbent_targets(report: Report, target_model: str | None = None) -> IncumbentTargets:
    """The incumbent's latency and cost, and the report's verdict on the target model."""
    inc = report.incumbent
    to_s = lambda ms: ms / 1000 if ms is not None else None  # noqa: E731
    notes = []
    if inc.latency.p95_ms is None:
        notes.append("the incumbent's latency is unknown (no call succeeded): no latency limit")
    else:
        notes.append(
            "latency is the whole call: the incumbent's answers may be longer or shorter than the "
            "target model's, so compare per-token latency too when the limit is tight"
        )
    targets = IncumbentTargets(
        provider=inc.provider,
        model=inc.model,
        latency_p50_s=to_s(inc.latency.p50_ms),
        latency_p95_s=to_s(inc.latency.p95_ms),
        latency_calls=inc.latency.n,
        cost_per_request_usd=inc.cost_per_request_usd,
        notes=notes,
    )
    if target_model is None:
        return targets
    match = next((c for c in report.candidates if _same_model(c.model, target_model)), None)
    if match is None:
        targets.notes.append(f"the run didn't include {target_model}: whether swapping to it is safe is unknown")
        return targets
    targets.target = f"{match.provider}/{match.model}"
    targets.target_verdict = match.verdict.root
    targets.target_agreement = match.agreement.rate
    if match.verdict.root in ("do_not_swap", "insufficient_data"):
        targets.notes.append(f"the run's verdict on {target_model} is {match.verdict.root}: tuning can't fix the model choice")
    return targets


def result_constraints(incumbent: IncumbentTargets, slack: float = 1.0) -> list[dict[str, Any]]:
    """The study's latency limit (`optimization.result_constraints`): p95 latency no worse than
    the incumbent's, times `slack` (1.1 allows 10% more). [] when the incumbent's is unknown."""
    if incumbent.latency_p95_s is None:
        return []
    return [{
        "metric": "request_latency_p95",
        "max": round(incumbent.latency_p95_s * slack, 3),
        "name": "latency_p95_vs_incumbent",
    }]  # fmt: skip


def requests_per_month(records: Sequence[CallRecord]) -> float | None:
    """The logged request rate, per month (HOURS_PER_MONTH); None over less than MIN_TOKEN_SPAN."""
    if not records:
        return None
    start = min(r.started_at for r in records)
    end = max(r.completed_at or r.started_at for r in records)
    if end - start < MIN_TOKEN_SPAN:
        return None
    return len(records) / ((end - start).total_seconds() / 3600) * HOURS_PER_MONTH


def incumbent_monthly_cost(incumbent: IncumbentTargets, records: Sequence[CallRecord]) -> Estimate | None:
    """What the partner pays the incumbent per month at the logged request rate."""
    per_month = requests_per_month(records)
    if per_month is None or incumbent.cost_per_request_usd is None:
        return None
    cost = per_month * incumbent.cost_per_request_usd
    return Estimate(
        low=cost,
        high=cost,
        unit="USD/month",
        assumptions=[
            f"{per_month:,.0f} requests per month at the logged rate",
            f"${incumbent.cost_per_request_usd:.5f} per request ({incumbent.provider}/{incumbent.model}, catalog prices)",
        ],
    )


def study_inputs(
    sizing: ServingSizing,
    incumbent: IncumbentTargets | None = None,
    context_path: str | None = None,
    starting_point_name: str = "sized",
    latency_slack: float = 1.0,
) -> dict[str, Any]:
    """The parts of the tuner's study YAML that come from the partner's data: the static
    sizing as a starting point, the incumbent's latency as the limit, and the facts file."""
    out: dict[str, Any] = {
        "starting_points": [{"name": starting_point_name, "parameters": starting_point_parameters(sizing.settings)}],
    }
    if incumbent is not None and (limits := result_constraints(incumbent, latency_slack)):
        out["optimization"] = {"result_constraints": limits}
    if context_path is not None:
        out["diagnosis"] = {"enabled": True, "context": context_path}
    return out


# --- the replay workload for the tuner -------------------------------------------------------

REPLAY_SECONDS = 300  # default: the sample's logged span is sped up to fit in this


class ReplayWorkload(BaseModel):
    """A sample of recorded requests as exact OpenAI chat bodies with their logged arrival
    offsets: the tuner's `benchmark_type: replay` input (partner data: never commit it)."""

    items: list[dict[str, Any]]  # {"offset_s": float, "body": {...}}
    speed: float  # logged gaps divided by this
    span_s: float  # the sample's logged span
    unconverted: dict[str, int] = {}  # request fields the OpenAI body couldn't carry -> count


def build_replay_workload(
    records: Sequence[CallRecord],
    model_name: str,
    sample: int,
    seed: int = 0,
    speed: float | None = None,
    replay_seconds: float = REPLAY_SECONDS,
) -> ReplayWorkload:
    """Sample `sample` records once (every trial replays the same ones) and build their
    bodies for the target model. Without `speed`, the logged span is sped up to fit in
    `replay_seconds` (never slowed down); ticket decision 2 may replace this with the lowest
    speed at which the baseline is near capacity."""
    usable = [r for r in records if r.request is not None and r.request.messages]
    chosen = select_sample(usable, sample, seed)
    if not chosen:
        raise ValueError("no record has a request to replay")
    offsets = arrival_offsets(chosen)
    span = offsets[-1]
    if speed is None:
        speed = max(1.0, span / replay_seconds) if span > 0 else 1.0
    items, lost = [], {}
    for record, offset in zip(chosen, offsets):
        built = build_openai_chat(model_name, record.request, exact=False)
        for u in built.unconverted:
            lost[u.field] = lost.get(u.field, 0) + 1
        items.append({"offset_s": offset, "body": built.body})
    return ReplayWorkload(items=items, speed=speed, span_s=span, unconverted=lost)


def replay_benchmark(model_name: str, workload_path: str, workload: ReplayWorkload, grace_s: float = 30.0) -> dict[str, Any]:
    """The study YAML's `benchmark` block for the workload."""
    return {
        "benchmark_type": "replay",
        "model": model_name,
        "replay_workload": workload_path,
        "replay_speed": round(workload.speed, 4),
        "max_seconds": max(60, math.ceil(workload.span_s / workload.speed) + 1),
        "replay_grace_seconds": grace_s,
    }


# --- the whole chain (`migration-eval gpu size`) ---------------------------------------------


class StudyPlan(BaseModel):
    """Everything `migration-eval gpu size` works out, for sizing.json."""

    component: str
    traffic: TrafficProfile
    model: ModelFacts
    sizing: ServingSizing
    incumbent: IncumbentTargets | None = None
    incumbent_monthly_cost: Estimate | None = None
    monthly_savings: Estimate | None = None
    annual_savings: Estimate | None = None
    current: ServingSettings | None = None  # the partner's settings, from their GPU profile
    context: dict[str, Any]
    study_inputs: dict[str, Any]
    workload: ReplayWorkload | None = Field(default=None, exclude=True)  # written to its own file


def current_starting_point(settings: ServingSettings) -> dict[str, Any] | None:
    """The partner's current vLLM settings as a tuner starting point, or None when it has none."""
    params = starting_point_parameters(settings)
    return {"name": "current", "parameters": params} if params else None


def plan_study(
    records: Sequence[CallRecord],
    component: str,
    model: ModelFacts,
    prices: PriceTable,
    *,
    tokenizer: Tokenizer | None = None,
    run_counts: Mapping[str, RunCounts] | None = None,
    report: Report | None = None,
    gpu_profile: Any = None,  # GpuProfile: the partner's GPUs and current settings
    targets: Targets | None = None,
    latency_slack: float = 1.0,
    context_path: str = "context.json",
    replay_sample: int = 0,
    replay_speed: float | None = None,
    workload_path: str = "workload.jsonl",
) -> StudyPlan:
    """Stages 1-6 of the chain: traffic, incumbent, sizing, cost comparison, tuner inputs.

    With a GPU profile, sizing is limited to the partner's GPU type and count, the context
    carries their compute capability, and their current settings become a second starting
    point. Without one, every priced GPU type is a candidate.
    """
    traffic = profile_traffic(records, tokenizer, run_counts)
    incumbent = incumbent_targets(report, target_model=model.name) if report is not None else None

    current = None
    tp_sizes: Sequence[int] = TP_SIZES
    compute_capability = None
    if gpu_profile is not None and gpu_profile.snapshot.gpus:
        gpus = gpu_profile.snapshot.gpus
        compute_capability = gpus[0].compute_capability
        tp_sizes = tuple(n for n in TP_SIZES if n <= len(gpus)) or (1,)
        own = match_gpu(gpus[0].name, prices)
        if own is not None:
            prices = PriceTable(prices=[own])
        else:
            prices = PriceTable(prices=[GpuPrice(
                gpu=gpus[0].name, match=[gpus[0].name], hourly_usd_low=0.0, hourly_usd_high=0.0,
                memory_gib=gpus[0].memory_total_mib // 1024, as_of=report.generated_at.date() if report else datetime.now().date(),
                source_url="the partner's own GPU (no price entry: cost unknown)",
            )])  # fmt: skip
        vllm = [s for s in gpu_profile.serving if s.engine == "vllm"]
        current = vllm[0] if vllm else None

    sizing = size_serving(traffic, model, prices, targets, tp_sizes=tp_sizes)
    if gpu_profile is not None and "gpu" in sizing.reasons:  # their GPU type, not one picked from prices
        sizing.reasons["gpu"] = sizing.reasons["gpu"].replace("cheapest priced fit", "on your GPU type", 1)
    if gpu_profile is not None and sizing.gpu is not None and sizing.gpu.hourly_usd_high == 0:
        sizing.monthly_cost = None  # the partner's own GPU, not in the price list
        sizing.missing.append(f"no price entry for {sizing.gpu.gpu}: cost and savings unknown")
    inc_cost = incumbent_monthly_cost(incumbent, records) if incumbent is not None else None
    monthly = annual = None
    if inc_cost is not None and sizing.monthly_cost is not None:
        monthly, annual = savings(inc_cost, sizing.monthly_cost)

    gpu_memory = float(sizing.gpu.memory_gib) if sizing.gpu else 0.0
    context = study_context(
        traffic, model, gpu_memory_gib=gpu_memory, gpu_count=sizing.count or 1,
        compute_capability=compute_capability, incumbent=incumbent,
    )  # fmt: skip
    if not gpu_memory:
        context["facts"].pop("gpu_memory_gib", None)
    if sizing.gpu is not None:  # for the tuner's report: the estimate the study checks
        context["sizing"] = {
            "gpu": sizing.gpu.gpu,
            "count": sizing.count,
            "monthly_cost": sizing.monthly_cost.model_dump(mode="json") if sizing.monthly_cost else None,
            "incumbent_monthly_cost": inc_cost.model_dump(mode="json") if inc_cost else None,
            # The static plan, so the tuning report can say why a setting it kept was chosen.
            "settings": starting_point_parameters(sizing.settings),
            "reasons": sizing.reasons,
        }
    inputs = study_inputs(sizing, incumbent, context_path=context_path, latency_slack=latency_slack)
    if current is not None and (point := current_starting_point(current)) is not None:
        inputs["starting_points"].append(point)
    workload = None
    if replay_sample > 0:
        workload = build_replay_workload(records, model.name, replay_sample, speed=replay_speed)
        inputs["benchmark"] = replay_benchmark(model.name, workload_path, workload)
    return StudyPlan(
        workload=workload,
        component=component, traffic=traffic, model=model, sizing=sizing, incumbent=incumbent,
        incumbent_monthly_cost=inc_cost, monthly_savings=monthly, annual_savings=annual,
        current=current, context=context, study_inputs=inputs,
    )  # fmt: skip


def load_tokenizer(name_or_path: str) -> Tokenizer:
    """The target model's tokenizer through Hugging Face `transformers` (optional dependency)."""
    try:
        from transformers import AutoTokenizer  # type: ignore[import-not-found]
    except ImportError as e:
        raise RuntimeError(
            "--tokenizer needs the `transformers` package (pip install transformers); "
            "without it, lengths come from the run's counts or scaled usage, and prefix sharing is unknown"
        ) from e
    return AutoTokenizer.from_pretrained(name_or_path)


def _range(e: Estimate | None, fmt: str = "${:,.0f}") -> str:
    if e is None:
        return "unknown"
    return fmt.format(e.low) if e.low == e.high else f"{fmt.format(e.low)}-{fmt.format(e.high)}"


def plan_markdown(plan: StudyPlan) -> str:
    """A short summary for people: what the sizing found and why."""
    s, t = plan.sizing, plan.traffic
    lines = [
        f"# Serving plan: {plan.component} on {plan.model.name}",
        "",
        "All figures here are **estimates** (GPU-8); the tuning study measures them.",
        "",
        "## Traffic (target model's tokens)",
        "",
        f"* {t.requests} requests; prompts p50 {t.prompt_tokens_p50:.0f}, p99 {t.prompt_tokens_p99:.0f}, max {t.prompt_tokens_max}",
        f"* outputs p50 {t.output_tokens_p50 if t.output_tokens_p50 is not None else 'unknown'}, "
        f"largest requested {t.output_tokens_requested_max or 'none set'}",
        f"* peak concurrency {t.peak_concurrency}; prefix sharing "
        + (f"{t.prefix_hit_share:.0%}" if t.prefix_hit_share is not None else "unknown"),
        f"* lengths from: {', '.join(f'{k} ({v})' for k, v in t.length_sources.items())}",
        "",
        "## Hardware",
        "",
    ]
    if s.gpu is None:
        lines.append("* No priced GPU fits (see notes).")
    else:
        lines.append(f"* {s.count} x {s.gpu.gpu}: {_range(s.monthly_cost)} per month")
    lines += [f"* weights {s.weights_gib:.1f} GiB; KV cache {_range(s.kv_cache_gib, '{:.1f}')} GiB", ""]
    if plan.incumbent is not None:
        inc = plan.incumbent
        lines += [
            f"## Against today: {inc.provider}/{inc.model}",
            "",
            f"* latency p95 {inc.latency_p95_s if inc.latency_p95_s is not None else 'unknown'} s: the study's limit",
            f"* cost {_range(plan.incumbent_monthly_cost)} per month; savings {_range(plan.monthly_savings)} per month",
        ]
        if inc.target_verdict:
            lines.append(f"* the run's verdict on {inc.target}: {inc.target_verdict} ({inc.target_agreement:.0%} agreement)")
        lines.append("")
    lines += ["## Settings", ""]
    lines += [f"* **{k}**: {why}" for k, why in s.reasons.items()]
    notes = list(s.missing) + (plan.incumbent.notes if plan.incumbent else [])
    if notes:
        lines += ["", "## Notes", ""] + [f"* {n}" for n in dict.fromkeys(notes)]
    return "\n".join(lines) + "\n"
