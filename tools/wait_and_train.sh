#!/usr/bin/env bash
# Wait for the running snowfall conversion to finish, verify it, then start the
# full training run.  Written for an unattended overnight run: the converter was
# started by hand at ~20:28 on 2026-11-10 and takes ~15 h.
#
# Usage:  nohup bash tools/wait_and_train.sh >/dev/null 2>&1 &
#
# Guard rails, because this runs unattended:
#   * it NEVER passes --convert-only-with-rm; training is --train-only, so the
#     sidecars on disk are never deleted
#   * it refuses to start if the converter is still alive
#   * it refuses to start if an implausibly small number of sidecars exists
#     (that would train almost entirely on unaugmented data and look like a
#     working run)
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

ROOT="${FOURDENOISE_ROOT:-/run/media/mitch/27e83304-4ef3-4872-8c47-bab789fc814c/nuScenes}"
OUT="${FOURDENOISE_OUT:-$REPO/snowfall}"
EPOCHS="${FOURDENOISE_EPOCHS:-10}"
export FOURDENOISE_SIM_PYTHON="${FOURDENOISE_SIM_PYTHON:-/nix/store/5197j874csn08av01rp2khfp81jyxgch-python3-3.12.14-env/bin/python3}"
export FOURDENOISE_DEP_PY="${FOURDENOISE_DEP_PY:-/nix/store/xban8qn3p979packimml60dv6y02m3x9-python3-3.12.14-env/bin/python3}"

mkdir -p logs/pipeline
LOG="$REPO/logs/pipeline/wait_and_train.log"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

log "watcher start; waiting for the converter to exit"

# The converter runs one parent plus --jobs worker processes, all with the same
# command line.  Matching on the script name catches whichever is left.
wait_for_converter() {
  while pgrep -f 'tools/make_snowfall_nuscenes.py' >/dev/null 2>&1; do
    n=$(find "$OUT" -name '*.snow.npz' 2>/dev/null | wc -l)
    load=$(cut -d' ' -f1 /proc/loadavg 2>/dev/null || echo '?')
    log "converter still running: $n sidecars, load $load"
    sleep 600
  done
}

wait_for_converter
n=$(find "$OUT" -name '*.snow.npz' 2>/dev/null | wc -l)
log "converter exited: $n sidecars under $OUT"

# A 34149-keyframe pass takes ~13 h; an unforeseen scan geometry must not cost
# the whole night.  If the converter died short of the expected count, resume it
# -- the converter skips keyframes that already have BOTH files, so a resume is
# cheap and picks up exactly where it stopped.  Bounded so a hard failure (e.g.
# the dataset drive unmounted) cannot spin forever.
if [ "${total_keyframes:-0}" -eq 0 ]; then
  total_keyframes=$(find "$ROOT/lidarseg/$VERSION" -name '*_lidarseg.bin' 2>/dev/null | wc -l)
fi
export SNOWFALL_THREADS=1
target=$(( ${total_keyframes:-0} * 95 / 100 ))
for attempt in 1 2 3 4 5; do
  if [ "${total_keyframes:-0}" -le 0 ] || [ "$n" -ge "$target" ]; then
    break
  fi
  before=$n
  log "only $n of ~$total_keyframes sidecars; resuming the converter (attempt $attempt/5)"
  "$FOURDENOISE_SIM_PYTHON" tools/make_snowfall_nuscenes.py \
    --root "$ROOT" --out-root "$OUT" --version "$VERSION" \
    --cache-dir "$REPO/tools/.cache/snowfall_particles" \
    --jobs "${FOURDENOISE_JOBS:-12}" --report "$OUT/convert_report.json" \
    >>"$LOG" 2>&1
  log "resume attempt $attempt exited $?"
  n=$(find "$OUT" -name '*.snow.npz' 2>/dev/null | wc -l)
  log "sidecars now: $n"
  [ "$n" -ge "$target" ] && break
  # A resume that added nothing means the remaining keyframes are the ones the
  # converter cannot process, so retrying will not help and would just burn the
  # night.  (Comparing counts also catches the case where the drive is gone.)
  if [ "$n" -le "$before" ]; then
    log "resume made no progress ($before -> $n); giving up on the remaining keyframes"
    break
  fi
  sleep 60
done
n=$(find "$OUT" -name '*.snow.npz' 2>/dev/null | wc -l)
log "conversion stage settled: $n sidecars (expected ~${total_keyframes:-?})"

# Per-keyframe failures are recorded in the report rather than aborting the
# pass (see tools/make_snowfall_nuscenes.py process_one), so a clean exit is NOT
# proof that every keyframe converted.  Check the report and say how many were
# skipped or failed -- the parser handles missing sidecars by training those
# scans as plain clean nuScenes, so this is a warning, not a stop.
REPORT="$OUT/convert_report.json"
if [ -f "$REPORT" ]; then
  # Use $SIM_PY, not a bare `python3`: there is no system python in this shell,
  # so a bare name fails with 127 and the report check would silently no-op.
  "$FOURDENOISE_SIM_PYTHON" - "$REPORT" <<'PY' 2>&1 | tee -a "$LOG" || true
import json, sys
try:
    rows = json.load(open(sys.argv[1]))
except Exception as exc:
    print("could not read convert_report.json: %s" % exc)
    raise SystemExit
if isinstance(rows, dict):
    rows = rows.get("records", rows.get("results", []))
failed = [r for r in rows if r.get("error")]
skipped = [r for r in rows if r.get("skipped")]
print("report: %d records, %d failed, %d skipped" % (len(rows), len(failed), len(skipped)))
for r in failed[:10]:
    print("  FAILED %s: %s" % (r.get("sample_token", "?"), r.get("error")))
PY
fi

# A tiny sidecar count means the conversion did not really finish; training on
# it would report plausible numbers while almost every scan stayed clean.
if [ "$n" -lt 20000 ]; then
  log "REFUSING to train: only $n sidecars (expected ~34149)."
  log "Re-run the converter, or pass a smaller threshold deliberately."
  exit 1
fi

log "starting the full training run ($EPOCHS epochs)"
bash tools/run_snowfall_pipeline.sh \
  --root "$ROOT" --out "$OUT" --epochs "$EPOCHS" --train-only \
  >>"$LOG" 2>&1
rc=$?
log "training finished with exit code $rc"
exit "$rc"
