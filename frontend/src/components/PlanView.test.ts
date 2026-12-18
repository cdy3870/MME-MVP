import { describe, expect, it } from "vitest";
import type { ServingSettings } from "../live/plan-types";
import { serveCommand } from "./PlanView";

const unset: ServingSettings = {
  max_model_len: null, max_num_seqs: null, gpu_memory_utilization: null, max_num_batched_tokens: null,
  tensor_parallel_size: null, dtype: null, quantization: null, kv_cache_dtype: null,
  enable_prefix_caching: null, enable_chunked_prefill: null,
};

describe("serveCommand", () => {
  it("passes only the settings the plan sets, as vllm serve flags", () => {
    const cmd = serveCommand("Qwen/Qwen3-8B", { ...unset, max_model_len: 8192, max_num_seqs: 64, dtype: "bfloat16", enable_prefix_caching: true });
    expect(cmd).toBe(
      ["vllm serve", "Qwen/Qwen3-8B", "--max-model-len 8192", "--max-num-seqs 64", "--dtype bfloat16", "--enable-prefix-caching"].join(" \\\n  "),
    );
  });

  it("turns an off switch into its --no- flag and leaves defaults out", () => {
    const cmd = serveCommand("m", { ...unset, enable_chunked_prefill: false });
    expect(cmd).toBe("vllm serve \\\n  m \\\n  --no-enable-chunked-prefill");
    expect(serveCommand("m", unset)).toBe("vllm serve \\\n  m");
  });
});
