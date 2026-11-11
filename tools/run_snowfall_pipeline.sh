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

# torch_env.sh prepends the DEP_PY interpreter's bin to PATH; if DEP_PY does not
# exist it leaves PATH alone and `python3` is unresolvable in a bare shell (this
# environment has no system python), which makes the trainer fall back to the
# simulator interpreter -- one without torch, cv2 or tensorboard.  Default it to
# the same nix env wait_and_train.sh uses so the driver works standalone.
if [ -z "${FOURDENOISE_DEP_PY:-}" ]; then
  for _candidate in /tmp/pyenv-tt/bin/python3 \
                    /nix/store/xban8qn3p979packimml60dv6y02m3x9-python3-3.12.14-env/bin/python3; do
    if [ -x "$_candidate" ]; then
      export FOURDENOISE_DEP_PY="$_candidate"
      break
    fi
  done
  unset _candidate
fi

CONVERT_EXTRA=()
PILOT_SCENES=()
ROOT="${FOURDENOISE_ROOT:-}"
OUT="${FOURDENOISE_OUT:-$REPO/snowfall}"
# Normalise to an absolute path: `files.snowfall_dir` is written verbatim into
# the run config and the trainer is launched from
# networks/train/tasks/semantic, so a RELATIVE --out would resolve against that
# directory, match no sidecars, and silently train on plain clean data.
case "$OUT" in
  /*) ;;
  *) OUT="$PWD/$OUT" ;;
esac
OUT="${OUT%/}"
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
  # This deletes a whole tree, and $OUT is user/env controlled, so refuse to
  # run when it does not look like a snowfall mirror or when it is somewhere
  # obviously wrong.  An earlier version of this script would happily have
  # done `rm -rf /` on a typo.
  if [ "${#OUT}" -lt 8 ] || [ "$OUT" = "$REPO" ] || [ "$OUT" = "$ROOT" ] || [ "$OUT" = "$HOME" ]; then
    say "ERROR: refusing to delete OUT='$OUT'; pass a dedicated --out directory"
    exit 2
  fi
  if [ -e "$OUT" ] && [ ! -d "$OUT" ]; then
    say "ERROR: OUT='$OUT' exists and is not a directory"
    exit 2
  fi
  # Empty or snowfall-shaped only: a directory is trusted if it is empty or
  # contains nothing but `snowfall/` and the converter's report/manifest.
  if [ -d "$OUT" ]; then
    unexpected=$(ls -A "$OUT" 2>/dev/null | grep -vxE 'snowfall|convert_report.json|manifest.json' | head -5)
    if [ -n "$unexpected" ]; then
      say "ERROR: OUT='$OUT' does not look like a snowfall output dir;"
      say "       unexpected entries: $(echo "$unexpected" | tr '\n' ' ')"
      exit 2
    fi
  fi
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
    # Exit 2 means SOME keyframes failed but the rest converted: the sidecars on
    # disk are valid, so training continues and the failed keyframes simply
    # train as plain clean data.  Aborting a 12-hour unattended pass over one
    # unusual scan would be worse than the shortfall.
    if [ "$rc" = 2 ]; then
      say "WARNING: the converter reported per-keyframe failures (see above);"
      say "         continuing with the sidecars that were written"
    elif [ "$rc" != 0 ]; then
      say "conversion failed; NOT starting training"
      exit "$rc"
    fi
  fi
fi

n=$(find "$OUT" -name '*.snow.npz' 2>/dev/null | wc -l)
say "conversion stage done: $n sidecars under $OUT"
# `total_expected` is empty on the --train-only path, where the conversion ran
# in another process -- which is exactly the path an unattended driver takes, so
# resolve it here rather than relying on the convert branch having set it.
if [ -z "${total_expected:-}" ] || [ "${total_expected:-0}" -le 0 ]; then
  # The label files are flat and 1:1 with lidarseg records, so counting them
  # avoids parsing JSON with grep (which the release's pretty-printed form
  # would only support by luck).
  total_expected=$(find "$ROOT/lidarseg/$VERSION" -name '*_lidarseg.bin' 2>/dev/null | wc -l)
  # A partial or filtered download can legitimately hold fewer labels than the
  # split; only warn when the SHORTFALL is real.
  [ "${total_expected:-0}" -gt 0 ] || total_expected=$n
fi
if [ "${total_expected:-0}" -gt 0 ]; then
  pct=$(( n * 100 / total_expected ))
  # Not fatal -- the parser leaves scans without a sidecar untouched, which is
  # what makes a mixed augmented/plain split valid.  But it means the snow class
  # covers less of the split than intended, and a LOW fraction silently trains a
  # mostly-clean model that still reports plausible numbers, so be loud about it.
  if [ "$pct" -lt 90 ]; then
    say "WARNING: only $n of $total_expected keyframes have a sidecar ($pct%);"
    say "         the remaining scans will train as CLEAN nuScenes data."
  else
    say "coverage: $n of $total_expected keyframes have a sidecar ($pct%)"
  fi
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
