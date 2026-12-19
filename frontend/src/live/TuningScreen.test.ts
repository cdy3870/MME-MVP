import { describe, expect, it } from "vitest";
import { TUNING_EXAMPLES } from "../tuning-examples";
import type { TuningStatus } from "./tuning-types";

const study = (over: Partial<TuningStatus>): TuningStatus => ({
  id: "s1", plan_id: "p1", component: "support-bot", model: "Qwen/Qwen3-8B", executor: "demo", state: "running",
  phase: "rules", trials_done: 4, trials_total: 20, reruns_done: null, reruns_total: null,
  current: [{ trial: 5, kind: "rule", label: "raise max_num_seqs", params: { max_num_seqs: 128 } }],
  trail: TUNING_EXAMPLES[0]!.report.decision_trail.slice(0, 1),
  trials: [
    { num: 0, kind: "baseline", label: "baseline", status: "feasible", feasible: true, output_tok_per_s: 900, latency_p95_s: 5.5, ttft_p95_ms: 300 },
    { num: 4, kind: "search", label: "", status: "broke latency_p95", feasible: false, output_tok_per_s: 1200, latency_p95_s: 7.1, ttft_p95_ms: 400 },
  ],
  started_at: "2026-12-16T00:00:00Z",
  finished_at: null, est_minutes: 182, error: null, has_report: false, ...over,
});

async function render(s: TuningStatus): Promise<string> {
  const { createElement } = await import("react");
  const { renderToStaticMarkup } = await import("react-dom/server");
  const { TuningScreen } = await import("./TuningScreen");
  return renderToStaticMarkup(createElement(TuningScreen, { study: s, onViewReport: () => {} }));
}

describe("TuningScreen", () => {
  it("shows the phase, the trial on the GPU and the trail so far", async () => {
    const html = await render(study({}));
    expect(html).toContain("Verifying the plan on a GPU");
    expect(html).toContain("● Diagnosis");
    expect(html).toContain("✓ Your starting point");
    expect(html).toContain("trial 5</strong>, raise max_num_seqs");
    expect(html).toContain("max_num_seqs 128");
    expect(html).toContain("Diagnosis so far");
    expect(html).toContain("Demo mode");
    expect(html).not.toContain("View the tuning report");
    expect(html).toContain("Trials so far");
    const trials = html.slice(html.indexOf("Trials so far"));
    expect(trials.indexOf("broke latency_p95")).toBeLessThan(trials.indexOf("vLLM&#x27;s defaults")); // newest first
    expect(html).toContain("1,200 tok/s");
  });

  it("offers the report when done, and the reason when it failed", async () => {
    expect(await render(study({ state: "done", phase: "done", has_report: true, current: [], finished_at: "2026-12-16T03:00:00Z" }))).toContain(
      "View the tuning report",
    );
    const failed = await render(study({ state: "failed", error: "The tuner stopped (exit code 3) without a report.", current: [] }));
    expect(failed).toContain("The study failed");
    expect(failed).toContain("exit code 3");
  });
});

describe("trialWhat", () => {
  it("names a rule trial by its rule and change", async () => {
    const { trialWhat } = await import("./TuningScreen");
    const trail = TUNING_EXAMPLES[0]!.report.decision_trail;
    const rule = trail[0]!;
    const t = { num: rule.trial, kind: "search" as const, label: "", status: "feasible", feasible: true, output_tok_per_s: 1, latency_p95_s: 1, ttft_p95_ms: 1 };
    expect(trialWhat(t, trail)).toBe(`rule ${rule.rule}: ${rule.change}`);
    expect(trialWhat({ ...t, num: 999 }, trail)).toBe("suggested by the search");
  });
});
