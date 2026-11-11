#!/usr/bin/env bash
# Convert the whole nuScenes split to snowfall, then train on it.
#
# WHY A DRIVER
# ------------
# The two stages are strictly ordered and both take hours: the converter is
# ~1.5 s/scan (12 processes, contention-limited on 16 cores) for 34 149
# keyframes, and the trainer is ~0.5-0.8 s/step for 28 130 steps per epoch on
# CPU.  Running them concurrently only makes both slower -- they are CPU-bound,
# the box has 16 cores, and 14 converter jobs already drove free RAM to zero.
# So this script serialises them and can be left running unattended.
#
# IMPORTANT: it deletes <repo>/snowfall first.  Sidecars are only valid for the
# code that produced them (an earlier version indexed the ring-sorted scan
# while readers use the on-disk interleaved scan, so 99.7 % of replaced points
# were misplaced).  Never mix old sidecars into a new run.
#
# USAGE
#   tools/run_snowfall_pipeline.sh --root /path/to/nuScenes [--jobs 12]
#                                  [--convert-only] [--train-only]
#                                  [--epochs 10] [--skip-convert-if-done]
#                                  [--scene scene-0001 ...] [--limit 40]
#
# --scene/--limit are passed straight through to the converter, so a small
# PILOT run (a few scenes) can be exercised before committing to the ~14 h
# full pass, and the trainer then trains on exactly that pilot.
#
# Everything is overridable with env vars: FOURDENOISE_ROOT, FOURDENOISE_OUT,
# FOURDENOISE_JOBS, FOURDENOISE_EPOCHS, FOURDENOISE_SIM_PYTHON,
# FOURDENOISE_DEP_PY.

set -u

REPO="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
cd "$REPO"

CONVERT_EXTRA=()
PILOT_SCENES=()
ROOT="${FOURDENOISE_ROOT:-}"
OUT="${FOURDENOISE_OUT:-$REPO/snowfall}"
JOBS="${FOURDENOISE_JOBS:-12}"
EPOCHS="${FOURDENOISE_EPOCHS:-10}"
VERSION="${FOURDENOISE_VERSION:-v1.0-trainval}"
SIM_PY="${FOURDENOISE_SIM_PYTHON:-$(ls -d /nix/store/*python3-3.12.14-env/bin/python3 2>/dev/null | while read -r p; do
    "$p" -c 'import sklearn,tqdm,matplotlib' >/dev/null 2>&1 && { echo "$p"; break; }
  done)}"
TRAIN_WORKERS="${FOURDENOISE_TRAIN_WORKERS:-4}"
DO_CONVERT=1
DO_TRAIN=1

while [ $# -gt 0 ]; do
  case "$1" in
    --root) ROOT="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --convert-only) DO_TRAIN=0; shift ;;
    --train-only) DO_CONVERT=0; shift ;;
    --skip-convert-if-done) DO_CONVERT=2; shift ;;
    --scene) CONVERT_EXTRA+=(--scene "$2"); PILOT_SCENES+=("$2"); shift 2 ;;
    --limit) CONVERT_EXTRA+=(--limit "$2"); shift 2 ;;
    -h|--help) sed -n '2,36p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [ -z "$ROOT" ]; then
  echo "ERROR: pass --root /path/to/nuScenes (the dir containing v1.0-trainval/)" >&2
  exit 2
fi
if [ -z "$SIM_PY" ] || [ ! -x "$SIM_PY" ]; then
  echo "ERROR: no interpreter with the simulator deps found; set FOURDENOISE_SIM_PYTHON" >&2
  exit 2
fi

mkdir -p "$REPO/logs/pipeline"
STAMP="$(date +%Y-%m-%d-%H:%M:%S)"
LOG="$REPO/logs/pipeline/$STAMP.log"
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

say "pipeline start: root=$ROOT out=$OUT jobs=$JOBS epochs=$EPOCHS"
say "simulator python: $SIM_PY"

# ---------------------------------------------------------------- conversion
if [ "$DO_CONVERT" = 1 ]; then
  say "removing stale sidecars at $OUT (they are only valid for the code that wrote them)"
  rm -rf "$OUT"
fi

if [ "$DO_CONVERT" != 0 ]; then
  # A pilot run targets fewer keyframes than lidarseg.json lists, so the
  # "already complete" shortcut below must not fire for a filtered pass.
  filtered=0
  [ "${#CONVERT_EXTRA[@]}" -gt 0 ] && filtered=1
  total_expected=$("$SIM_PY" - "$ROOT" "$VERSION" "$filtered" <<'PY' 2>/dev/null || true
import json, os, sys
root, version, filtered = sys.argv[1], sys.argv[2], sys.argv[3]
if filtered == '1':
    print(0)          # a pilot targets fewer keyframes than lidarseg.json
    raise SystemExit
try:
    rows = json.load(open(os.path.join(root, version, 'lidarseg.json')))
    print(len(rows))
except Exception:
    print(0)
PY
)
  have=$(find "$OUT" -name '*.snow.npz' 2>/dev/null | wc -l)
  if [ "$DO_CONVERT" = 2 ] && [ "${total_expected:-0}" -gt 0 ] && [ "$have" -ge "$total_expected" ]; then
    say "conversion already complete ($have/$total_expected sidecars); skipping"
  else
    say "converting ($have of ${total_expected:-?} sidecars present)"
    SNOWFALL_THREADS=1 "$SIM_PY" tools/make_snowfall_nuscenes.py \
      --root "$ROOT" --out-root "$OUT" --version "$VERSION" \
      --cache-dir "$REPO/tools/.cache/snowfall_particles" \
      --jobs "$JOBS" --report "$OUT/convert_report.json" \
      "${CONVERT_EXTRA[@]+"${CONVERT_EXTRA[@]}"}" 2>&1 | tee -a "$LOG"
    rc=${PIPESTATUS[0]}
    say "converter exited $rc"
    if [ "$rc" != 0 ]; then
      say "conversion failed; NOT starting training"
      exit "$rc"
    fi
  fi
fi

n=$(find "$OUT" -name '*.snow.npz' 2>/dev/null | wc -l)
say "conversion stage done: $n sidecars under $OUT"
if [ "${total_expected:-0}" -gt 0 ] && [ "$n" -lt "$total_expected" ]; then
  # Not fatal -- the parser simply leaves scans without a sidecar untouched,
  # which is exactly what makes a mixed augmented/plain split valid.  But it
  # means the snow class covers less of the split than intended, so say so.
  say "WARNING: only $n of $total_expected keyframes have a sidecar;"
  say "         the remaining scans will train as CLEAN nuScenes data."
fi

# ------------------------------------------------------------------ training
if [ "$DO_TRAIN" = 1 ]; then
  # The data config carries `snowfall_dir: null` in git so that plain nuScenes
  # training is the default.  The full snowfall run points it at $OUT without
  # editing the tracked file, by materialising a run-local copy.
  RUN="$REPO/logs/pipeline/$STAMP-run"
  mkdir -p "$RUN"
  "$SIM_PY" - "$REPO" "$OUT" "$EPOCHS" "$TRAIN_WORKERS" "$VERSION" "$RUN" \
    "${PILOT_SCENES[@]+"${PILOT_SCENES[@]}"}" <<'PY'
import os, sys, yaml
repo, out, epochs, workers, version, run = sys.argv[1:7]
pilot = [s for s in sys.argv[7:] if s]
cfg = yaml.safe_load(open(os.path.join(repo, "config/labels/nuscenes-lidarseg.yaml")))
arch = yaml.safe_load(open(os.path.join(repo, "networks/fourdenoisenet.yml")))
cfg.setdefault("files", {})["snowfall_dir"] = out
# Set BOTH version keys: infer.py/evaluate_iou.py build a Layout (which reads
# files.version first) while train.py passes version= separately, and the two
# silently disagreeing is what makes a model train on one split and infer on
# another.
cfg["version"] = version
cfg["files"]["version"] = version
if pilot:
    # A pilot converted only these scenes; training on the full 700/150 split
    # would leave almost every keyframe unaugmented, which is not a pilot of
    # the snowfall path.  Train and validate on the converted scenes only.
    cfg["split"] = {"train": list(pilot), "valid": list(pilot), "test": []}
    print("pilot split: train=valid=%s" % pilot)
arch["train"]["max_epochs"] = int(epochs)
arch["train"]["workers"] = int(workers)
with open(os.path.join(run, "data_cfg.yaml"), "w") as fh:
    yaml.safe_dump(cfg, fh)
with open(os.path.join(run, "arch_cfg.yaml"), "w") as fh:
    yaml.safe_dump(arch, fh)
print("run configs written to", run)
PY

  say "starting training ($EPOCHS epochs, workers=$TRAIN_WORKERS)"
  # `-f`, not `-x`: torch_env.sh is a sourced library and a checkout may not
  # carry the executable bit.  Skipping it silently leaves `python3` unresolved
  # in a bare shell (there is no system python), so the trainer would exit 127.
  if [ -f "$REPO/tools/torch_env.sh" ]; then
    # shellcheck disable=SC1090
    . "$REPO/tools/torch_env.sh"
  fi
  # torch_env.sh exports the interpreter it put first on PATH; fall back to the
  # simulator interpreter so the trainer always runs under SOME python with
  # numpy, and only then to a bare name.
  TRAIN_PY="${FOURDENOISE_PYTHON:-}"
  [ -z "$TRAIN_PY" ] && TRAIN_PY="$(command -v python3 || true)"
  [ -z "$TRAIN_PY" ] && TRAIN_PY="$SIM_PY"
  say "trainer python: $TRAIN_PY"
  cd "$REPO/networks/train/tasks/semantic"
  # `train.py` does `from tasks.semantic.modules.trainer import *`, so it MUST
  # run from this directory.  `-p ""` is passed explicitly: train.py's default
  # is None and older revisions mishandled it.
  "$TRAIN_PY" train.py -d "$ROOT" -ac "$RUN/arch_cfg.yaml" -dc "$RUN/data_cfg.yaml" \
    -l "$RUN/log" -p "" -n snowfall 2>&1 | tee -a "$LOG"
  say "trainer exited ${PIPESTATUS[0]}"
fi

say "pipeline done; log at $LOG"
