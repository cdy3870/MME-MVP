import type { Correctness, Report } from "../../../ts/report.v0";
import { pct } from "../format";

// EVL-9: how often a model's outputs were right for their requests, as labelled by the judge.

/** "82.0%" with its interval under it, or a dash when the model wasn't judged. */
export function CorrectCell({ c }: { c: Correctness | null | undefined }) {
  if (!c) return <>—</>;
  return (
    <>
      {pct(c.rate)}
      <span className="sub">
        {pct(c.ci_low)} to {pct(c.ci_high)}
      </span>
    </>
  );
}

/** The counts behind a rate: "164 correct, 24 partly, 12 wrong (3 not judged)". */
export function correctnessCounts(c: Correctness): string {
  const unjudged = c.unjudged ? ` (${c.unjudged} not judged)` : "";
  return `${c.correct} correct, ${c.partly_correct} partly, ${c.wrong} wrong${unjudged}`;
}

/** The agreement judge's tally (EVL-5), most common first: "140 equivalent, 6 tie, 4 current model better". */
export function comparisonText(comparisons: Record<string, number>): string {
  return Object.entries(comparisons)
    .sort((a, b) => b[1] - a[1])
    .map(([how, n]) => `${n} ${how}`)
    .join(", ");
}

/** Who judged, so a score can be traced: "claude-opus-5-5, prompt correctness-v1, with the component's rubric". */
export function judgeLine(report: Report): string | null {
  const j = report.judge;
  if (!j) return null;
  const unmetered = j.metered === false ? " Its calls weren't counted against the spending cap (the catalog doesn't price it)." : "";
  return `Judged by ${j.provider}/${j.model}, prompt ${j.prompt_version}${j.rubric ? ", with this component's rubric" : ""}.${unmetered}`;
}
