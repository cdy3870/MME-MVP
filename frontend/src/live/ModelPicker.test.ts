import { describe, expect, it } from "vitest";
import { groupModels, optionLabel } from "./ModelPicker";
import type { SelfHostedModel } from "./plan-types";

const m = (model: string, over: Partial<SelfHostedModel> = {}): SelfHostedModel => ({
  model, parameters_b: 8.19, max_context: 40960, run_candidate: null, run_verdict: null, run_agreement: null,
  family: "Qwen/Qwen3-8B-Base", name: "Qwen3-8B", role: "quantized", precision: "fp8", license: "apache-2.0", ...over,
});

const MODELS = [
  m("Qwen/Qwen3-8B-FP8"),
  m("Qwen/Qwen3-8B-AWQ", { precision: "awq-int4" }),
  m("Qwen/Qwen3-8B-Base", { role: "base", precision: "bf16" }),
  m("Qwen/Qwen3-8B", { role: "instruct", precision: "bf16", run_verdict: "safe_to_swap", run_agreement: 0.97 }),
  m("mistralai/Mistral-7B-Instruct-v0.3", { family: "mistralai/Mistral-7B-v0.3", name: "Mistral-7B-v0.3", role: "instruct", precision: "bf16", parameters_b: 7.25 }),
];

describe("groupModels", () => {
  it("puts what the run tried first, then each model's variants, base first", () => {
    const groups = groupModels(MODELS, "");
    expect(groups.map((g) => g.label)).toEqual(["Tried by the run", "Mistral-7B-v0.3", "Qwen3-8B"]);
    expect(groups[0]!.models.map((x) => x.model)).toEqual(["Qwen/Qwen3-8B"]);
    expect(groups[2]!.models.map((x) => x.model)).toEqual(["Qwen/Qwen3-8B-Base", "Qwen/Qwen3-8B-AWQ", "Qwen/Qwen3-8B-FP8"]);
  });

  it("filters on every word, across name, precision, role and license", () => {
    expect(groupModels(MODELS, "awq").flatMap((g) => g.models).map((x) => x.model)).toEqual(["Qwen/Qwen3-8B-AWQ"]);
    expect(groupModels(MODELS, "QWEN bf16").flatMap((g) => g.models).map((x) => x.model)).toEqual(["Qwen/Qwen3-8B", "Qwen/Qwen3-8B-Base"]);
    expect(groupModels(MODELS, "llama")).toEqual([]);
  });

  it("keeps the hand-written list as one plain group", () => {
    const plain = [m("Qwen/Qwen3-8B", { family: null, name: null, role: null, precision: null, license: null })];
    expect(groupModels(plain, "")).toEqual([{ label: "Models", models: plain }]);
  });
});

describe("optionLabel", () => {
  it("shows what tells variants apart, and the run's verdict", () => {
    expect(optionLabel(MODELS[1]!)).toBe("Qwen/Qwen3-8B-AWQ (awq-int4 · 8.19B · apache-2.0)");
    expect(optionLabel(MODELS[3]!)).toBe("Qwen/Qwen3-8B (bf16 · 8.19B · apache-2.0): the run says safe to swap, 97% agreement");
    expect(optionLabel(m("Qwen/Qwen3-32B", { precision: null, license: null, parameters_b: 32.8 }))).toBe("Qwen/Qwen3-32B (32.8B)");
  });
});

describe("describeSource", () => {
  it("says where the models come from and how current they are", async () => {
    const { describeSource } = await import("./PlanScreen");
    expect(describeSource({ kind: "list", models: 3, withheld: 0, synced_at: null, extracted_at: null })).toContain("hand-written list");
    const repo = describeSource({ kind: "repository", models: 40, withheld: 7, synced_at: "2026-12-19T06:00:00Z", extracted_at: null });
    expect(repo).toMatch(/^40 variants from the model repository, synced from Hugging Face .*, 7 more not offered/);
    expect(describeSource({ kind: "repository", models: 0, withheld: 0, synced_at: null, extracted_at: null })).toContain("not synced yet");
  });
});
