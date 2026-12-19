import { afterEach, describe, expect, it, vi } from "vitest";
import { TUNING_EXAMPLES } from "../tuning-examples";
import { loadGpuTuning } from "./GpuTuningPanel";

afterEach(() => vi.unstubAllGlobals());

function serve(responses: Record<string, unknown>, fetched: string[]) {
  vi.stubGlobal("fetch", async (url: string) => {
    fetched.push(url);
    return new Response(JSON.stringify(responses[url]), { status: 200, headers: { "content-type": "application/json" } });
  });
}

describe("loadGpuTuning", () => {
  it("finds this GPU report's studies and a finished one's gains", async () => {
    const fetched: string[] = [];
    serve({
      "/api/serving-plans": [
        { id: "p1", gpu_report_id: "g1", model: "Qwen/Qwen3-8B", component: "support-bot" },
        { id: "p2", gpu_report_id: "other", model: "m", component: "c" },
      ],
      "/api/tuning": [
        { id: "s1", plan_id: "p1", state: "done", has_report: true },
        { id: "s3", plan_id: "p1", state: "running", has_report: false },
        { id: "s2", plan_id: "p2", state: "done", has_report: true },
      ],
      "/api/tuning/s1/report": TUNING_EXAMPLES[0]!.report,
    }, fetched);
    const { verified, running } = await loadGpuTuning("g1");
    expect(verified.map((v) => v.study.id)).toEqual(["s1"]);
    expect(verified[0]!.throughput).toBeGreaterThan(0);
    expect(running.map((s) => s.id)).toEqual(["s3"]);
    expect(fetched).not.toContain("/api/tuning/s2/report"); // another GPU report's study isn't read
  });
});
