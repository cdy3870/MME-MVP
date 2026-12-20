import type { SelfHostedModel, WithheldModel } from "./plan-types";

// MR-8: pick a model to self-host from what may be hundreds of synced variants.

const VERDICT_WORDS: Record<string, string> = {
  safe_to_swap: "safe to swap",
  swap_with_caveats: "swap with caveats",
  do_not_swap: "do not swap",
  insufficient_data: "not enough data",
};

/** One option's words: the repo, then what tells variants apart (precision, size, license), then the run's verdict. */
export function optionLabel(m: SelfHostedModel): string {
  const details = [m.precision, `${m.parameters_b}B`, m.license].filter(Boolean).join(" · ");
  const verdict = m.run_verdict
    ? `: the run says ${VERDICT_WORDS[m.run_verdict] ?? m.run_verdict}${m.run_agreement == null ? "" : `, ${Math.round(m.run_agreement * 100)}% agreement`}`
    : "";
  return `${m.model} (${details})${verdict}`;
}

export interface Group {
  label: string;
  models: SelfHostedModel[];
}

const ROLE_ORDER = ["base", "instruct", "quantized", "fine-tune"];

/**
 * The options, filtered and grouped: models the run tried first, then one group per model (its
 * variants, base first). The filter matches the repo, the model's name, the precision, the role
 * or the license, ignoring case. Without repository details, one plain group.
 */
export function groupModels(models: SelfHostedModel[], filter: string): Group[] {
  const words = filter.toLowerCase().split(/\s+/).filter(Boolean);
  const matches = (m: SelfHostedModel) => {
    const text = [m.model, m.name, m.precision, m.role, m.license].filter(Boolean).join(" ").toLowerCase();
    return words.every((w) => text.includes(w));
  };
  const shown = models.filter(matches);
  const tried = shown.filter((m) => m.run_verdict);
  const rest = shown.filter((m) => !m.run_verdict);
  const groups: Group[] = tried.length ? [{ label: "Tried by the run", models: tried }] : [];
  if (!rest.some((m) => m.family)) return rest.length ? [...groups, { label: "Models", models: rest }] : groups;
  const byFamily = new Map<string, SelfHostedModel[]>();
  for (const m of rest) {
    const key = m.name ?? m.family ?? m.model;
    byFamily.set(key, [...(byFamily.get(key) ?? []), m]);
  }
  const order = (m: SelfHostedModel) => ROLE_ORDER.indexOf(m.role ?? "") + (m.role ? 0 : ROLE_ORDER.length);
  return [
    ...groups,
    ...[...byFamily.entries()]
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([label, list]) => ({ label, models: [...list].sort((a, b) => order(a) - order(b) || a.model.localeCompare(b.model)) })),
  ];
}

export interface ModelPickerProps {
  models: SelfHostedModel[] | null;
  value: string;
  onChange: (model: string) => void;
  filter: string;
  onFilter: (filter: string) => void;
  withheld?: WithheldModel[];
}

export function ModelPicker({ models, value, onChange, filter, onFilter, withheld = [] }: ModelPickerProps) {
  const groups = models ? groupModels(models, filter) : [];
  const count = groups.reduce((n, g) => n + g.models.length, 0);
  const many = (models?.length ?? 0) > 8;
  return (
    <>
      {many && (
        <input
          type="search"
          placeholder="Filter: name, precision (fp8, awq), license…"
          value={filter}
          onChange={(e) => onFilter(e.target.value)}
          aria-label="Filter the models"
        />
      )}
      <select value={value} disabled={!models || count === 0} onChange={(e) => onChange(e.target.value)} aria-label="Model to self-host">
        {count === 0 && <option value="">{models ? "No model matches" : "Loading…"}</option>}
        {groups.map((g) => (
          <optgroup key={g.label} label={g.label}>
            {g.models.map((m) => (
              <option key={m.model} value={m.model}>
                {optionLabel(m)}
              </option>
            ))}
          </optgroup>
        ))}
      </select>
      {many && <span className="hint">{count} of {models?.length} variants shown.</span>}
      {withheld.length > 0 && (
        <details className="rules" style={{ marginTop: 6 }}>
          <summary>{withheld.length} synced variants aren&rsquo;t offered</summary>
          <ul>
            {withheld.slice(0, 50).map((w) => (
              <li key={w.model}>
                <code>{w.model}</code>: {w.reasons.join("; ")}
              </li>
            ))}
          </ul>
        </details>
      )}
    </>
  );
}
