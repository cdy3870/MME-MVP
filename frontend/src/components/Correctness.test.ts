import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { Report } from "../../../ts/report.v0";
import judged from "../../../schema/examples/report/valid/support_bot_with_correctness.json";
import plain from "../../../schema/examples/report/valid/support_bot_all_verdicts.json";
import { Candidates } from "./Candidates";
import { comparisonText, correctnessCounts, judgeLine } from "./Correctness";
import { Detail } from "./Detail";
import { Baseline } from "./Summary";

const withJudge = judged as unknown as Report;
const withoutJudge = plain as unknown as Report;

describe("correctness in the report (EVL-9)", () => {
  it("says who judged and what the counts are", () => {
    expect(judgeLine(withJudge)).toBe("Judged by anthropic/claude-opus-5-5, prompt correctness-v1, with this component's rubric.");
    expect(correctnessCounts(withJudge.incumbent.correctness!)).toBe("170 correct, 20 partly, 10 wrong");
    expect(judgeLine(withoutJudge)).toBeNull();
    const openrouter = { ...withJudge, judge: { ...withJudge.judge!, provider: "openrouter", model: "qwen/qwen3-235b-a22b", metered: false } };
    expect(judgeLine(openrouter)).toContain("Judged by openrouter/qwen/qwen3-235b-a22b");
    expect(judgeLine(openrouter)).toContain("weren't counted against the spending cap");
  });

  it("tallies the agreement judge's comparisons, most common first, and says how agreement was decided", () => {
    expect(comparisonText({ tie: 6, equivalent: 140, "current model better": 4 })).toBe("140 equivalent, 6 tie, 4 current model better");
    const byJudge = { ...withJudge, judge: { ...withJudge.judge!, agreement_prompt_version: "equivalence-v1" } };
    expect(renderToStaticMarkup(createElement(Baseline, { report: byJudge }))).toContain("replays are equivalent, as judged by claude-opus-5-5");
    expect(renderToStaticMarkup(createElement(Baseline, { report: withoutJudge }))).toContain("gives identical output across replays");
  });

  it("shows a Correct column beside agreement, and the current model's rate, only when judged", () => {
    const table = renderToStaticMarkup(createElement(Candidates, { report: withJudge, selectedKey: undefined, onSelect: () => {} }));
    expect(table).toContain("Correct<span class=\"sub\">current 85.0%</span>");
    const unjudged = renderToStaticMarkup(createElement(Candidates, { report: withoutJudge, selectedKey: undefined, onSelect: () => {} }));
    expect(unjudged).not.toContain("Correct<");
  });

  it("puts the current model's correctness in the baseline and each candidate's in its details", () => {
    expect(renderToStaticMarkup(createElement(Baseline, { report: withJudge }))).toContain("170 correct, 20 partly, 10 wrong");
    expect(renderToStaticMarkup(createElement(Baseline, { report: withoutJudge }))).not.toContain(">Correct<");
    const detail = renderToStaticMarkup(createElement(Detail, { report: withJudge, candidate: withJudge.candidates[0]! }));
    expect(detail).toContain("<h3>Correctness</h3>");
    expect(detail).toContain("The judge saw each request and one output");
    expect(detail).toContain("points below the current model’s correct rate");
  });
});
