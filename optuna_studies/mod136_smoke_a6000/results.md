# Results: mod136_smoke_a6000

4 trials after the baselines: 0 feasible, 3 broke a constraint, 0 failed, 1 pruned before starting.
Noise floor (agreement between baseline runs): 54%.

| row | trial | TTFT p50 (ms) | TTFT p95 (ms) | ITL p50 (ms) | latency p95 (s) | latency p99 (s) | out tok/s | req/s | KV cache max | preemptions | prefix hits | GPU util | refused | agreement | startup (s) | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 0 | 116 | 430 | 30.8 | 8.13 | 8.16 | 2044 | 8.55 | 8% | 0 | 0% | 81% | 0 | – | 108 | quality reference |
| baseline (repeat 2) | 1 | 120 | 338 | 30.7 | 8.07 | 8.10 | 2054 | 8.61 | 8% | 0 | 0% | 79% | 0 | 54% | 130 |  |
| baseline ✗ | 5 | – | – | – | – | – | – | – | – | – | – | – | – | – | – |  |
| gpu15 ✗ | 2 | 139 | 445 | 30.2 | 8.21 | 8.28 | 2062 | 8.67 | 8% | 0 | 0% | 77% | 0 | 50% | 200 | breaks quality; answers changed unexpectedly |

## Against the baseline

| row | out tok/s | latency p95 | TTFT p95 |
|---|---|---|---|
| baseline (repeat 2) | +0% | -1% | -21% |
| gpu15 | +1% | +1% | +4% |

## Confirmation reruns

Mean (min–max) over each target's reruns that ran (runs: ran/total, then how many met every constraint). Gains are positive when better (more throughput, less latency). A gain is **real** when the difference from the baseline's mean is larger than the spread between the baseline's own reruns.

| target | runs | out tok/s | latency p95 (s) | TTFT p95 (ms) | gain vs baseline |
|---|---|---|---|---|---|
| baseline | 2/2 (2 feasible) | 2069 (2067–2071) | 8.03 (7.98–8.08) | 292 (287–297) | – |
| gpu15 | 2/2 (0 feasible) | 2085 (2084–2085) | 7.91 (7.90–7.92) | 305 (300–311) | out tok/s +1% (real); latency p95 (s) +2% (real); TTFT p95 (ms) -5% (real) |

## Settings

* **baseline** (trial 0): vLLM defaults
* **baseline (repeat 2)** (trial 1): vLLM defaults
* **baseline** (trial 5): vLLM defaults
* **gpu15** (trial 2): `attention_backend=default`, `enable_chunked_prefill=default`, `enable_prefix_caching=default`, `enforce_eager=default`, `gpu_memory_utilization=0.92`, `kv_cache_dtype=auto`, `max_model_len=8192`, `max_num_batched_tokens=8192`, `max_num_seqs=128`, `quantization=default`, `spec_enabled=False`

✗ = infeasible (failed, or broke a constraint): never chosen as best.
