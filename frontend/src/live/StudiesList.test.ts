import { describe, expect, it } from "vitest";
import { studyState } from "./StudiesList";
import type { TuningStatus } from "./tuning-types";

const s = (over: Partial<TuningStatus>): TuningStatus => ({
  id: "s", plan_id: "p", component: "c", model: "m", executor: "local", state: "running", phase: "rules",
  trials_done: 7, trials_total: 20, reruns_done: null, reruns_total: null, current: [], trail: [], trials: [],
  started_at: "2026-12-19T00:00:00Z", finished_at: null, est_minutes: null, error: null, has_report: false, ...over,
});

describe("studyState", () => {
  it("says what a running study is doing, and how an ended one ended", () => {
    expect(studyState(s({}))).toBe("Running: diagnosis, 7 of 20 trials");
    expect(studyState(s({ phase: "confirmation", executor: "demo" }))).toBe("Running: confirmation, 7 of 20 trials (demo)");
    expect(studyState(s({ state: "done" }))).toBe("Verified");
    expect(studyState(s({ state: "failed", executor: "demo" }))).toBe("Failed (demo)");
  });
});
