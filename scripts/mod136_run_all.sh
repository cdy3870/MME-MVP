#!/usr/bin/env bash
# MOD-136: every single-GPU experiment, unattended, in order (~6-7 h on an L40 with Qwen3-8B).
#
#   1. saturation  baseline at 0.5, 1, 2, 4, 8 req/s            -> rates.json (near / overloaded)
#   2. noise       baseline x3 at the overloaded rate           -> the spread a gain must beat
#   3. rows 1-6    one setting changed per run, overloaded rate, compared with step 2
#   4. quality     GSM8K x500, bf16 vs the FP8 configs: accuracy and same-answer agreement
#                                                               -> may FP8 go in the combined config?
#   5. combined    best setting per row (rows 2-6) together, at both rates, next to the baseline
#   6. profile     kernel time: default / eager / FLASH_ATTN / FLASHINFER, near-capacity rate
#   7. trace       per-request tracing at the overloaded rate   -> "explain the p99"
#
# Steps 1 and 2 set what the rest measure against, so a failure there stops the run. A failure in
# a later step is logged and the run moves on; summary.md lists what failed.
#
# Usage (with the vLLM env active, or PY pointing at its Python; GPU to itself):
#   scripts/mod136_run_all.sh                         # results in bench_results/mod136-<timestamp>/
#   OUT=bench_results/mod136-try2 scripts/mod136_run_all.sh
#   RATES="1 2 4" SKIP="profile trace" scripts/mod136_run_all.sh
#   NSYS=1 scripts/mod136_run_all.sh                  # add the Nsight run to step 6 (needs nsys)
# Re-running with the same OUT skips steps whose summary already exists, so a stopped run resumes.

set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-python}"
OUT="${OUT:-$REPO/bench_results/mod136-$(date +%Y%m%d-%H%M%S)}"
RATES="${RATES:-0.5 1 2 4 8}"
SKIP="${SKIP:-}"
NSYS="${NSYS:-}"
BENCH="$REPO/scripts/vllm_bench.py"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
FAILED=()

log() { echo "[$(date +%H:%M:%S)] $*"; }
# Push every Markdown heading in a file down one level, so part summaries nest under summary.md.
demote() { sed -E 's/^(#+) /\1# /' "$1"; }
skipped() { [[ " $SKIP " == *" $1 "* ]]; }

# step NAME DONE_FILE CMD...: run CMD unless skipped or DONE_FILE exists; record failures.
step() {
  local name="$1" done_file="$2"; shift 2
  if skipped "$name"; then log "skip $name (SKIP)"; return 0; fi
  if [[ -f "$done_file" ]]; then log "skip $name (already done: $done_file)"; return 0; fi
  log "start $name"
  if "$@"; then log "done $name"; else log "FAILED $name (exit $?)"; FAILED+=("$name"); return 1; fi
}

log "MOD-136 run-all -> $OUT"
"$PY" -c "import vllm, aiohttp" 2>/dev/null || { echo "Run with the vLLM env's Python (conda activate vllm, or PY=...)."; exit 1; }

# 1. saturation ----------------------------------------------------------------------------------
# shellcheck disable=SC2086
step saturation "$OUT/saturation/summary.json" \
  "$PY" "$BENCH" --group baseline --rate $RATES --out "$OUT/saturation" || exit 1
if [[ ! -f "$OUT/rates.json" ]]; then
  "$PY" "$BENCH" --pick-rates "$OUT/saturation/summary.json" > "$OUT/rates.json" || { log "couldn't pick rates"; exit 1; }
fi
NEAR="$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['near'])" "$OUT/rates.json")"
OVER="$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['over'])" "$OUT/rates.json")"
log "rates: near capacity $NEAR req/s, overloaded $OVER req/s"
"$PY" -c "import json,sys; n=json.load(open(sys.argv[1]))['note']; n and print('NOTE:', n)" "$OUT/rates.json"

# 2. noise ---------------------------------------------------------------------------------------
step noise "$OUT/noise/summary.json" \
  "$PY" "$BENCH" --group baseline --rate "$OVER" --repeat 3 --out "$OUT/noise" || exit 1
REF=(--reference "$OUT/noise/summary.json")

# 3. rows 1-6 ------------------------------------------------------------------------------------
for row in 1 2 3 4 5 6; do
  step "row$row" "$OUT/row$row/summary.json" \
    "$PY" "$BENCH" --group "row$row" --rate "$OVER" "${REF[@]}" --out "$OUT/row$row"
done

# 4. quality -------------------------------------------------------------------------------------
step quality "$OUT/quality/quality.json" \
  "$PY" "$REPO/scripts/vllm_quality_check.py" --out "$OUT/quality"

# 5. combined ------------------------------------------------------------------------------------
ROW_SUMMARIES=()
for row in 2 3 4 5 6; do [[ -f "$OUT/row$row/summary.json" ]] && ROW_SUMMARIES+=("$OUT/row$row/summary.json"); done
if [[ ${#ROW_SUMMARIES[@]} -gt 0 && ! -f "$OUT/combined.json" ]]; then
  "$PY" "$BENCH" --pick-combined "${ROW_SUMMARIES[@]}" --quality "$OUT/quality/quality.json" > "$OUT/combined.json" \
    || log "couldn't pick the combined config"
fi
COMBINED_FLAGS="$("$PY" -c "import json,sys,shlex; print(shlex.join(json.load(open(sys.argv[1]))['flags']))" "$OUT/combined.json" 2>/dev/null || true)"
if [[ -z "$COMBINED_FLAGS" ]]; then
  log "combined: no row setting beat the noise (or rows missing); skipping the combined runs"
else
  log "combined flags: $COMBINED_FLAGS"
  step combined-near "$OUT/combined/near/summary.json" \
    "$PY" "$BENCH" --group baseline --config "combined=$COMBINED_FLAGS" --rate "$NEAR" --out "$OUT/combined/near"
  step combined-over "$OUT/combined/over/summary.json" \
    "$PY" "$BENCH" --group baseline --config "combined=$COMBINED_FLAGS" --rate "$OVER" "${REF[@]}" --out "$OUT/combined/over"
fi

# 6. profile -------------------------------------------------------------------------------------
step profile "$OUT/profile/kernels.json" \
  "$PY" "$REPO/scripts/vllm_profile.py" --rate "$NEAR" ${NSYS:+--nsys} --out "$OUT/profile"

# 7. trace ---------------------------------------------------------------------------------------
step trace "$OUT/trace/p99.json" \
  "$PY" "$REPO/scripts/vllm_trace_p99.py" --rate "$OVER" --out "$OUT/trace"

# summary ----------------------------------------------------------------------------------------
{
  echo "# MOD-136 single-GPU experiments"
  echo
  echo "Run folder: \`$OUT\`. Near capacity: $NEAR req/s; overloaded: $OVER req/s (from step 1, \`rates.json\`)."
  "$PY" -c "import json,sys; n=json.load(open(sys.argv[1]))['note']; n and print(); n and print('Note:', n)" "$OUT/rates.json"
  echo
  if [[ ${#FAILED[@]} -gt 0 ]]; then echo "**Failed steps:** ${FAILED[*]} (see run.log)."; else echo "All steps finished."; fi
  if [[ -f "$OUT/combined.json" ]]; then
    echo; echo "## Combined config"; echo; echo '```json'; cat "$OUT/combined.json"; echo '```'
  fi
  for part in saturation noise row1 row2 row3 row4 row5 row6 combined/near combined/over; do
    [[ -f "$OUT/$part/summary.md" ]] || continue
    echo; echo "---"; echo; echo "**Part: \`$part/\`**"; echo; demote "$OUT/$part/summary.md"
  done
  for extra in quality/quality.md profile/kernels.md trace/p99.md; do
    [[ -f "$OUT/$extra" ]] || continue
    echo; echo "---"; echo; demote "$OUT/$extra"
  done
} > "$OUT/summary.md"
log "summary: $OUT/summary.md"
[[ ${#FAILED[@]} -eq 0 ]]
