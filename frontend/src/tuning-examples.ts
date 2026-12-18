import { looksLikeTuningReport, type TuningReport } from "./live/tuning-types";

// The example tuning reports in schema/examples/tuning (tuner/scripts/make_example_tuning_report.py),
// bundled so the report screen can be seen with no GPU and no backend.
const modules = import.meta.glob("@tuning-examples/*.json", { eager: true, import: "default" }) as Record<string, unknown>;

export const TUNING_EXAMPLES: { name: string; report: TuningReport }[] = Object.entries(modules)
  .filter((entry): entry is [string, TuningReport] => looksLikeTuningReport(entry[1]))
  .map(([path, report]) => ({ name: path.split("/").pop()!.replace(/\.json$/, ""), report }))
  .sort((a, b) => a.name.localeCompare(b.name));
