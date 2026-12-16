import type { ReactNode } from "react";
import type { Estimate } from "../live/gpu-types";
import type { ServingPlan, ServingSettings } from "../live/plan-types";
import { Estimated, Measured, Tile, formatEstimate } from "./GpuReportView";

// The vLLM settings a plan sets, in the order people read them, with their flag names.
const SETTINGS: [keyof ServingSettings & string, string][] = [
  ["max_model_len", "--max-model-len"],
  ["max_num_seqs", "--max-num-seqs"],
  ["gpu_memory_utilization", "--gpu-memory-utilization"],
  ["tensor_parallel_size", "--tensor-parallel-size"],
  ["dtype", "--dtype"],
  ["enable_prefix_caching", "--enable-prefix-caching"],
  ["enable_chunked_prefill", "--enable-chunked-prefill"],
  ["max_num_batched_tokens", "--max-num-batched-tokens"],
  ["kv_cache_dtype", "--kv-cache-dtype"],
  ["quantization", "--quantization"],
];

const whole = new Intl.NumberFormat(undefined, { maximumFractionDigits: 0 });
const settingValue = (v: unknown): string => (v == null ? "vLLM's default" : typeof v === "boolean" ? (v ? "on" : "off") : String(v));
const share = (x: number | null): string => (x == null ? "unknown" : `${Math.round(x * 100)}%`);

/** The `vllm serve` command for the planned settings (unset ones left to vLLM's defaults). */
export function serveCommand(model: string, settings: ServingSettings): string {
  const flags = SETTINGS.flatMap(([key, flag]) => {
    const v = settings[key];
    if (v == null) return [];
    if (typeof v === "boolean") return [v ? flag : flag.replace(/^--/, "--no-")];
    return [`${flag} ${v}`];
  });
  return ["vllm serve", model, ...flags].join(" \\\n  ");
}

function download(name: string, data: unknown) {
  // JSON is valid YAML, so the tuner reads study_inputs.json as it is.
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  URL.revokeObjectURL(url);
}

function EstimateTile({ label, estimate, note }: { label: string; estimate: Estimate | null | undefined; note?: string }) {
  return <Tile label={label} value={estimate ? formatEstimate(estimate) : "—"} note={note} badge={estimate ? <Estimated estimate={estimate} /> : undefined} />;
}

/** A self-hosting plan (MOD-139): the static sizing, before any tuning. */
export function PlanView({ serving, verify }: { serving: ServingPlan; verify?: (byHand: ReactNode) => ReactNode }) {
  const { plan } = serving;
  const { sizing, traffic, incumbent } = plan;
  const notes = [...new Set([...sizing.missing, ...(incumbent?.notes ?? [])])];
  const reason = (key: string) => sizing.reasons[key] ?? "";
  const optimization = plan.study_inputs.optimization as { result_constraints?: { max: number }[] } | undefined;
  const latencyLimit = optimization?.result_constraints?.[0]?.max ?? null;

  return (
    <main>
      <section aria-label="Overview">
        <div className="tiles four">
          <Tile
            label="Hardware"
            value={sizing.gpu ? `${sizing.count} × ${sizing.gpu.gpu}` : "None chosen"}
            note={sizing.gpu ? `${sizing.gpu.memory_gib} GiB each` : "See the notes below"}
            badge={<Estimated />}
          />
          <EstimateTile label="Self-hosted, a month" estimate={sizing.monthly_cost} note="Running all the time" />
          <EstimateTile label="Today, a month" estimate={plan.incumbent_monthly_cost} note={incumbent ? `${incumbent.provider}/${incumbent.model}` : "No run picked"} />
          <EstimateTile
            label="Savings, a month"
            estimate={plan.monthly_savings}
            note={plan.annual_savings ? `${formatEstimate(plan.annual_savings)}; below zero costs more` : undefined}
          />
        </div>
      </section>

      {incumbent && (
        <section aria-labelledby="plan-today-h">
          <h2 id="plan-today-h">Against today</h2>
          <div className="card table-wrap">
            <table>
              <tbody>
                <tr>
                  <th scope="row">Today&rsquo;s p95 latency ({incumbent.provider}/{incumbent.model})</th>
                  <td>
                    {incumbent.latency_p95_s == null ? "unknown" : `${incumbent.latency_p95_s.toFixed(2)} s`} <Measured />
                  </td>
                </tr>
                <tr>
                  <th scope="row">Tuning keeps p95 latency within</th>
                  <td>{latencyLimit == null ? "no limit (today's latency is unknown)" : `${latencyLimit.toFixed(2)} s`}</td>
                </tr>
                <tr>
                  <th scope="row">The run&rsquo;s verdict on {plan.model.name}</th>
                  <td>
                    {incumbent.target_verdict
                      ? `${incumbent.target_verdict.replace(/_/g, " ")}${incumbent.target_agreement == null ? "" : ` (${Math.round(incumbent.target_agreement * 100)}% agreement)`}`
                      : "the run didn't try this model"}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>
      )}

      <section aria-labelledby="plan-traffic-h">
        <h2 id="plan-traffic-h">
          Your traffic, in {plan.model.name}&rsquo;s tokens <Estimated />
        </h2>
        <div className="tiles four">
          <Tile label="Prompts" value={whole.format(traffic.prompt_tokens_p50)} note={`median; p99 ${whole.format(traffic.prompt_tokens_p99)}, longest ${whole.format(traffic.prompt_tokens_max)}`} />
          <Tile
            label="Answers"
            value={traffic.output_tokens_p50 == null ? "—" : whole.format(traffic.output_tokens_p50)}
            note={`median; largest requested ${traffic.output_tokens_requested_max ?? "none set"}`}
          />
          <Tile label="Peak at once" value={traffic.peak_concurrency} note={`requests in flight, over ${traffic.requests} calls`} />
          <Tile label="Prefix sharing" value={share(traffic.prefix_hit_share)} note="prompt blocks a prefix cache would reuse" />
        </div>
        <p className="section-note" style={{ marginTop: 12 }}>
          Lengths from: {Object.entries(traffic.length_sources).map(([k, v]) => `${k} (${v})`).join(", ")}. Weights {sizing.weights_gib.toFixed(1)} GiB; KV cache at
          peak {formatEstimate(sizing.kv_cache_gib)}.
        </p>
      </section>

      <section aria-labelledby="plan-settings-h">
        <h2 id="plan-settings-h">
          Starting vLLM settings <Estimated />
        </h2>
        <p className="section-note">Where tuning starts. Each setting says why; tuning changes what the measurements don&rsquo;t bear out.</p>
        <div className="card table-wrap">
          <table>
            <thead>
              <tr>
                <th scope="col">Setting</th>
                <th scope="col">Value</th>
                {plan.current && <th scope="col">Yours now</th>}
                <th scope="col">Why</th>
              </tr>
            </thead>
            <tbody>
              {SETTINGS.filter(([key]) => sizing.settings[key] != null || reason(key) || plan.current?.[key] != null).map(([key, flag]) => (
                <tr key={key}>
                  <th scope="row">
                    <code>{flag}</code>
                  </th>
                  <td>{settingValue(sizing.settings[key])}</td>
                  {plan.current && <td>{settingValue(plan.current[key])}</td>}
                  <td>{reason(key)}</td>
                </tr>
              ))}
              {reason("gpu") && (
                <tr>
                  <th scope="row">GPU</th>
                  <td>{sizing.gpu ? `${sizing.count} × ${sizing.gpu.gpu}` : "—"}</td>
                  {plan.current && <td />}
                  <td>{reason("gpu")}</td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
        <pre className="card" style={{ marginTop: 12, overflowX: "auto" }}>
          <code>{serveCommand(plan.model.name, sizing.settings)}</code>
        </pre>
      </section>

      {(() => {
        const byHand = (
          <>
            <p className="section-note">
              Run <code>auto-tune-vllm optimize</code> with these inputs merged into a study config (see{" "}
              <code>tuner/examples/mme_mod137_partner_study.yaml</code>). The replayed prompts stay on this server.{" "}
              <a href="?live=1&tuning=simulated_rule_phase">See what a tuning report looks like</a> (an example from a simulated GPU).
            </p>
            <div className="actions" style={{ justifyContent: "flex-start" }}>
              <button type="button" className="btn" onClick={() => download("study_inputs.json", plan.study_inputs)}>
                Download study inputs
              </button>
              <button type="button" className="btn" onClick={() => download("context.json", plan.context)}>
                Download context
              </button>
            </div>
          </>
        );
        return verify ? (
          verify(byHand)
        ) : (
          <section aria-labelledby="plan-next-h">
            <h2 id="plan-next-h">Next: verify it on our GPUs</h2>
            {byHand}
          </section>
        );
      })()}

      {notes.length > 0 && (
        <details className="rules" open>
          <summary>Notes ({notes.length})</summary>
          <ul>
            {notes.map((n) => (
              <li key={n}>{n}</li>
            ))}
          </ul>
        </details>
      )}
    </main>
  );
}
