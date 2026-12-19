import { describe, expect, it } from "vitest";
import { looksLikeTuningReport } from "../live/tuning-types";
import { TUNING_EXAMPLES } from "../tuning-examples";
import { recommendedCommand, recommendedYaml } from "./TuningReportView";

describe("tuning report examples", () => {
  it("bundles the simulated example and it has what the screen shows", () => {
    const example = TUNING_EXAMPLES.find((e) => e.name === "simulated_rule_phase");
    expect(example).toBeDefined();
    const r = example!.report;
    expect(r.recommendation?.settings.length).toBeGreaterThan(0);
    expect(r.decision_trail.every((s) => typeof s.kept === "boolean")).toBe(true);
    expect(r.rows.some((row) => row.label === "best found")).toBe(true);
    expect(r.notes.join(" ")).toContain("simulated");
  });

  it("builds vllm serve from the recommended flags", () => {
    const r = TUNING_EXAMPLES[0]!.report;
    const cmd = recommendedCommand(r);
    expect(cmd.startsWith(`vllm serve \\\n  ${r.study.model}`)).toBe(true);
    for (const flag of r.recommendation!.flags) expect(cmd).toContain(flag);
  });

  it("rejects what isn't a tuning report", () => {
    expect(looksLikeTuningReport({ schema_version: "v0", rows: [], points: [] })).toBe(false);
    expect(looksLikeTuningReport(null)).toBe(false);
  });
});

describe("TuningReportView", () => {
  it("renders every section of the example without errors", async () => {
    const { createElement } = await import("react");
    const { renderToStaticMarkup } = await import("react-dom/server");
    const { TuningReportView } = await import("./TuningReportView");
    const html = renderToStaticMarkup(createElement(TuningReportView, { report: TUNING_EXAMPLES[0]!.report }));
    for (const heading of ["Against today", "What to run", "Are the gains real?", "How the settings were found", "Findings", "Every trial"]) {
      expect(html).toContain(heading);
    }
    expect(html).toContain("--max-num-seqs 128");
    expect(html).toContain("<svg");
  });
});

describe("recommendedYaml", () => {
  it("writes the settings under vLLM's flag names, defaults left out", () => {
    const r = TUNING_EXAMPLES[0]!.report;
    const yaml = recommendedYaml(r);
    expect(yaml).toContain(`model: ${r.study.model}`);
    expect(yaml).toContain("max-num-seqs: 128");
    expect(yaml).toContain("gpu-memory-utilization: 0.92");
  });

  it("shows the partner's current settings when the plan had them", async () => {
    const { createElement } = await import("react");
    const { renderToStaticMarkup } = await import("react-dom/server");
    const { TuningReportView } = await import("./TuningReportView");
    const r = structuredClone(TUNING_EXAMPLES[0]!.report);
    r.recommendation!.has_current = true;
    r.recommendation!.settings = r.recommendation!.settings.map((s) => ({ ...s, current: s.name === "max_num_seqs" ? 256 : s.value }));
    const html = renderToStaticMarkup(createElement(TuningReportView, { report: r }));
    expect(html).toContain("Yours now");
    expect(html).toContain("<td>256</td>");
  });
});
