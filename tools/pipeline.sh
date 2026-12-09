#!/usr/bin/env bash
#
# pipeline.sh -- convert nuScenes to synthetic snowfall and/or train on it.
#
# This script assumes NOTHING about your environment beyond a `python3` on
# PATH (override with --python).  It does not create environments, does not
# download anything, and contains no machine-specific paths.  If the interpreter
# you point it at is missing a dependency, it says so and stops.
#
# Required Python packages, by stage:
#   convert  numpy, scipy, pyyaml, scikit-learn, tqdm, matplotlib
#   train    torch, pyyaml, numpy, opencv (cv2), tensorboard
# Install them however you like, or use the repo's nix devshell (see the README
# section "Environment").  Everything except training runs on a plain CPU.
#
# Usage
# -----
#   tools/pipeline.sh --root /path/to/nuScenes                 # convert + train
#   tools/pipeline.sh --root ... --convert-only
#   tools/pipeline.sh --train-only                             # train on what exists
#   tools/pipeline.sh --wait                                   # wait for a running
#                                                             # converter, then train
#   tools/pipeline.sh --list                                   # show existing runs
#   tools/pipeline.sh --resume [NAME]                          # continue a run
#   tools/pipeline.sh --resume <CKPT_FILE>                     # continue from one exact
#                                                             # checkpoint file, e.g.
#                                                             # logs/pipeline/<run>/log/logs/<stamp>snowfall/FourDenoiseNet_epoch_4
#   tools/pipeline.sh --dry-run --root ...                     # print, change nothing
#
# Options
# -------
#   --root PATH        nuScenes root, the dir containing v1.0-trainval/ (required
#                      for convert/train; env FOURDENOISE_ROOT)
#   --out PATH         snowfall output dir (default <repo>/snowfall;
#                      env FOURDENOISE_OUT)
#   --python PATH      interpreter for BOTH stages (default: python3 on PATH;
#                      env FOURDENOISE_PYTHON).  Use the devshell's python3
#                      here, or a venv/conda env that has the packages above.
#   --jobs N           converter processes (default 12; env FOURDENOISE_JOBS)
#   --epochs N         training epochs (default 10; env FOURDENOISE_EPOCHS)
#   --workers N        training data-loading workers (default 4;
#                      env FOURDENOISE_WORKERS)
#   --radar            radar fusion input: append radar RCS + radial velocity
#                      channels (env FOURDENOISE_RADAR=1). New runs only -- a
#                      lidar-only checkpoint cannot be resumed with radar on.
#   --radar-motion     radar VELOCITY warp of the temporal branch (env
#                      FOURDENOISE_RADAR_MOTION=1): the dataset emits a
#                      (3, H, W) plane per keyframe holding, at every MEASURED
#                      radar pixel, where that scatterer sat in the PREVIOUS
#                      frame -- (dcol/W, drow/H, valid), the azimuth difference
#                      wrapped to the shortest path -- and the model resamples
#                      the pre-frame features there through a zero-initialised
#                      gate.  Step 0 is therefore EXACTLY the lidar-only
#                      function, so the run warm-starts from a radar-free
#                      checkpoint.  Enables the radar reads like --radar (the
#                      extra CNN channels ride along but the network reads only
#                      range+xyz); mutually exclusive with --radar-end.
#   --radar-end        LEGACY: the dense end-vector fusion was removed from the
#                      network, so this flag now only makes the loader emit the
#                      aggregate as an ignored batch field (env
#                      FOURDENOISE_RADAR_END=1).  Mutually exclusive with
#                      --radar; new runs only.
#   --radar-empty      ablation of --radar (env FOURDENOISE_RADAR_EMPTY=1): the
#                      run is built EXACTLY like --radar -- 7-channel input, same
#                      architecture, same radar normalisation constants -- but the
#                      radar channels carry no radar at all.  They hold what a
#                      keyframe with zero returns produces (raw 0), no radar file
#                      is read, so those channels normalise to the constant
#                      (0 - mean) / std.  Scoring like --radar means the gain came
#                      from the 2 extra channels; scoring like lidar-only means it
#                      came from radar information.  Mutually exclusive with
#                      --radar and --radar-end; new runs only.
#   --radar-shuffle    ablation of --radar (env FOURDENOISE_RADAR_SHUFFLE=1):
#                      radar files ARE read and the run is built exactly like
#                      --radar, but every keyframe consumes the radar returns
#                      of a FAR-APART keyframe (deterministic global
#                      permutation).  Same radar statistics, no spatial
#                      correspondence: separates radar CONTENT from radar
#                      channels/normalisation.  Requires --radar; mutually
#                      exclusive with --radar-empty and --radar-end.
#   --temporal MODE    pre-frame of the temporal branch (env
#                      FOURDENOISE_TEMPORAL): 'keyframe' (default) pairs each
#                      scan with the previous 2 Hz keyframe (~0.5 s back),
#                      'sweep' with the nearest raw LIDAR_TOP sweep strictly
#                      before it (~50 ms back on v1.0-trainval, the closest
#                      analogue of the paper's ~10 Hz pairing).  New runs only.
#   --temporal-none    ablation (env FOURDENOISE_TEMPORAL_NONE=1): feed the
#                      CURRENT scan as its own pre-frame, so the temporal branch
#                      trains on nothing new and its contribution is measurable.
#                      Overrides --temporal.
#   --ego-comp         map the temporal pre-frame into the CURRENT keyframe's ego
#                      frame before projection, using nuScenes' ego_pose.json
#                      (env FOURDENOISE_EGO_COMP=on|off).  ON by default: the
#                      pre-frame is 0.5 s old, so the ego has travelled 5-10 m by
#                      the time the two frames are compared, and without this
#                      compensation the 'clean points persist, snowflakes do not'
#                      cue the temporal branch learns is smeared across metres of
#                      road.  --no-ego-comp is the ablation that keeps the old
#                      behaviour; sweep pre-frames are never compensated either
#                      way.  New runs only.
#   --dataset NAME     dataset family: nuscenes | mantruckscenes (env
#                      FOURDENOISE_DATASET).  Default nuscenes.  'mantruckscenes'
#                      (MAN TruckScenes, a.k.a. 'mann') switches the converter to
#                      tools/make_snowfall_truckscenes.py, the run config to
#                      config/labels/mantruckscenes-snowfall.yaml, the default
#                      --root to /mnt/TruckScenes/man-truckscenes, the default
#                      --out to /home/mitch/truck_snow and the default --version
#                      to v1.2-trainval; every explicit flag still wins.  The
#                      training grid becomes the measured TruckScenes one
#                      (LIDAR_TOP_FRONT, +/-45 deg, 64x1920) and --radar uses all
#                      6 radar channels.  New runs only.
#   --version NAME     dataset release (default v1.0-trainval for nuscenes,
#                      v1.2-trainval for mantruckscenes; env FOURDENOISE_VERSION)
#   --scene NAME       convert/train only this scene (repeatable; switches to a
#                      pilot split)
#   --limit N          convert at most N keyframes (pilot runs)
#   --resume [NAME]    continue a pipeline run (the latest, or the named one).
#                      If the argument is instead an EXISTING checkpoint FILE
#                      (`FourDenoiseNet`, `FourDenoiseNet_train_best`,
#                      `FourDenoiseNet_valid_best`, or a per-epoch
#                      `FourDenoiseNet_epoch_<N>`), that exact file is resumed
#                      via `train.py --resume`: weights, optimizer, scheduler
#                      and info are restored and training continues at
#                      epoch+1; a checkpoint that already reached the run's
#                      max_epochs exits 0 without training.
#   --force            delete an existing --out tree before converting
#   --progress MODE    converter progress output: on | off | auto.  'auto'
#                      (default) draws a tqdm bar with a rate and ETA when the
#                      driver's stdout is a terminal, and one line per keyframe
#                      when output goes to a log; env FOURDENOISE_PROGRESS
#   --mini-chunk N     mini-epoch mode: cut the TRAIN split into fixed N-keyframe
#                      chunks and make each chunk ONE epoch (deterministic,
#                      cyclic wrap past the last chunk), so validation blocks
#                      and progress graphs arrive every chunk instead of every
#                      full epoch (env FOURDENOISE_MINI_CHUNK).  0/off default.
#   --mini-valid M     mini-epoch mode companion: validate only on the FIXED
#                      first M val keyframes, identical every (mini-)epoch so
#                      the curves stay comparable (env FOURDENOISE_MINI_VALID).
#                      0/off default.  Both flags reach make_run_configs.py as
#                      --mini-chunk/--mini-valid; --resume re-reads them from
#                      the run's saved data_cfg, so they need not be re-passed.
#   --dry-run          print the commands and exit
#   -h | --help        this text
#
# Notes
# -----
# * Without --force, an existing --out tree is RESUMED: keyframes that already
#   have a usable sidecar pair are skipped, so stopping and restarting is safe.
# * A --scene/--limit run is a pilot: it trains on a split restricted to the
#   scenes that actually have sidecars, so the numbers are meaningful.
# * Training a snowfall run uses a run-local data config (files.snowfall_dir) so
#   the tracked config keeps defaulting to plain nuScenes.

set -u

REPO="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
cd "$REPO"

# Dataset family.  'mantruckscenes' is the MAN TruckScenes release shipped at
# /mnt/TruckScenes/man-truckscenes; it needs a different converter (its scans are
# liblzf-compressed PCDs, not .pcd.bin), a different labels cfg, and a different
# projection grid, so the defaults below are per-family.  Defaults only apply
# when the user did not pass the flag or set the env: an explicit --root/--out/
# --version always wins.
DATASET="${FOURDENOISE_DATASET:-nuscenes}"
ROOT="${FOURDENOISE_ROOT:-}"
OUT="${FOURDENOISE_OUT:-}"
PY="${FOURDENOISE_PYTHON:-python3}"
JOBS="${FOURDENOISE_JOBS:-12}"
EPOCHS="${FOURDENOISE_EPOCHS:-10}"
WORKERS="${FOURDENOISE_WORKERS:-4}"
# Mini-epoch mode: keyframe counts, not booleans; 0 = off, and then training
# behaves exactly as before (see tools/make_run_configs.py --mini-chunk).
MINI_CHUNK="${FOURDENOISE_MINI_CHUNK:-0}"
MINI_VALID="${FOURDENOISE_MINI_VALID:-0}"
RADAR="${FOURDENOISE_RADAR:-0}"
RADAR_END="${FOURDENOISE_RADAR_END:-0}"
RADAR_EMPTY="${FOURDENOISE_RADAR_EMPTY:-0}"
RADAR_SHUFFLE="${FOURDENOISE_RADAR_SHUFFLE:-0}"
RADAR_MOTION="${FOURDENOISE_RADAR_MOTION:-0}"
TEMPORAL="${FOURDENOISE_TEMPORAL:-}"
TEMPORAL_NONE="${FOURDENOISE_TEMPORAL_NONE:-0}"
# Empty means 'not specified': the run then inherits whatever the tracked data
# config says, and the parser's own default (on) applies.
EGO_COMP="${FOURDENOISE_EGO_COMP:-}"
VERSION="${FOURDENOISE_VERSION:-}"

# Remember which of the dataset-coupled settings the user pinned, because the
# per-family defaults below must not overwrite them.
ROOT_SET="${FOURDENOISE_ROOT:+1}"
OUT_SET="${FOURDENOISE_OUT:+1}"
VERSION_SET="${FOURDENOISE_VERSION:+1}"

# The converter's output is piped through `tee` into the run log, which makes
# its stdout a pipe -- so its own 'auto' mode would never draw a progress bar.
# Decide here, where we still know whether we are attached to a terminal, and
# pass the answer down explicitly.  --progress on/off overrides it.
PROGRESS="${FOURDENOISE_PROGRESS:-auto}"
if [ "$PROGRESS" = "auto" ]; then
  PROGRESS="off"
  [ -t 1 ] && PROGRESS="on"
fi

CONVERT_EXTRA=()
PILOT_SCENES=()
DO_CONVERT=1
DO_TRAIN=1
DO_WAIT=0
DO_LIST=0
DO_RESUME=0
RESUME_NAME=""
RESUME_CKPT=""
FORCE=0
DRY_RUN=0

# The header comment IS the usage text.  Derived from the first blank line
# rather than a fixed range so adding an option cannot truncate --help.
usage() { awk 'NR == 1 { next } /^$/ { exit } { sub(/^# ?/, ""); print }' "$0"; }

while [ $# -gt 0 ]; do
  case "$1" in
    --root) ROOT="$2"; ROOT_SET=1; shift 2 ;;
    --out) OUT="$2"; OUT_SET=1; shift 2 ;;
    --python) PY="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --mini-chunk) MINI_CHUNK="$2"; shift 2 ;;
    --mini-valid) MINI_VALID="$2"; shift 2 ;;
    --radar) RADAR=1; shift ;;
    --radar-end) RADAR_END=1; shift ;;
    --radar-empty) RADAR_EMPTY=1; shift ;;
    --radar-shuffle) RADAR_SHUFFLE=1; shift ;;
  --radar-motion) RADAR_MOTION=1; shift ;;
    --temporal) TEMPORAL="$2"; shift 2 ;;
    --temporal-none) TEMPORAL_NONE=1; shift ;;
    --ego-comp) EGO_COMP=on; shift ;;
    --no-ego-comp) EGO_COMP=off; shift ;;
    --dataset) DATASET="$2"; shift 2 ;;
    --version) VERSION="$2"; VERSION_SET=1; shift 2 ;;
    --scene) CONVERT_EXTRA+=(--scene "$2"); PILOT_SCENES+=("$2"); shift 2 ;;
    --limit) CONVERT_EXTRA+=(--limit "$2"); shift 2 ;;
    --convert-only) DO_TRAIN=0; shift ;;
    --train-only) DO_CONVERT=0; shift ;;
    --wait) DO_WAIT=1; DO_CONVERT=0; shift ;;
    --list) DO_LIST=1; shift ;;
    --resume) DO_RESUME=1; DO_CONVERT=0
              if [ $# -gt 1 ] && [ "${2#-}" = "$2" ]; then
                # An existing regular FILE is a checkpoint path (forwarded to
                # `train.py --resume`); anything else keeps the historical
                # run-NAME lookup.  Existence is the discriminator: run names
                # name directories, checkpoints are files.
                if [ -f "$2" ]; then RESUME_CKPT="$2"; else RESUME_NAME="$2"; fi
                shift
              fi
              shift ;;
    --force) FORCE=1; shift ;;
    --progress) PROGRESS="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

# ------------------------------------------------------------------ dataset
# Per-family defaults, resolved after the argument loop so an explicit flag or
# env always wins: `--dataset mantruckscenes --root /elsewhere` does what it
# says.  The two families differ in more than the path: TruckScenes scans are
# liblzf-compressed PCDs (so a different converter), it ships no lidarseg table
# (so the expected keyframe count comes from sample.json), and its projection
# grid is the measured LIDAR_TOP_FRONT one at 64x1920, which make_run_configs.py
# applies through the dataset's labels cfg.
case "$DATASET" in
  nuscenes)
    DATASET_LABEL="nuScenes"
    CONVERTER="tools/make_snowfall_nuscenes.py"
    CONVERTER_PATTERN="make_snowfall_nuscenes"
    KEYFRAME_JSON="lidarseg.json"
    [ "$OUT_SET" = 1 ] || OUT="$REPO/snowfall"
    [ "$VERSION_SET" = 1 ] || VERSION="v1.0-trainval"
    ;;
  mantruckscenes)
    DATASET_LABEL="MAN TruckScenes"
    CONVERTER="tools/make_snowfall_truckscenes.py"
    CONVERTER_PATTERN="make_snowfall_truckscenes"
    # No lidarseg table: one sample.json row IS one keyframe.
    KEYFRAME_JSON="sample.json"
    [ "$ROOT_SET" = 1 ] || ROOT="/mnt/TruckScenes/man-truckscenes"
    # The mirror layout is <out-root>/snowfall/<scene>/<token>.snow.{npz,labels.bin},
    # and the completed v1.2-trainval conversion already lives under here.
    [ "$OUT_SET" = 1 ] || OUT="/home/mitch/truck_snow"
    [ "$VERSION_SET" = 1 ] || VERSION="v1.2-trainval"
    ;;
  *)
    echo "ERROR: --dataset takes nuscenes or mantruckscenes, got '$DATASET'" >&2
    exit 2
    ;;
esac

if [ "$RADAR" = "1" ] && [ "$RADAR_END" = "1" ]; then
  echo "ERROR: --radar and --radar-end are mutually exclusive: the first appends" >&2
  echo "       channels to the CNN input, the second keeps it at 5 channels and" >&2
  echo "       widens the dense layer instead." >&2
  exit 2
fi

# --radar-empty IS the --radar architecture with the radar DATA withheld, so it
# cannot be combined with either fusion flag: a run that asked for both would
# either read radar (defeating the ablation) or not (silently not being the
# baseline), and run.json could not say which.  Checked here, not left to
# make_run_configs.py, so a typo costs no conversion pass.
if [ "$RADAR_EMPTY" = "1" ] && { [ "$RADAR" = "1" ] || [ "$RADAR_END" = "1" ]; }; then
  echo "ERROR: --radar-empty is mutually exclusive with --radar and --radar-end:" >&2
  echo "       it is the --radar run with zero-filled radar channels, so one run" >&2
  echo "       cannot be both the ablation and the real thing." >&2
  exit 2
fi
if [ "$RADAR_SHUFFLE" = "1" ] && [ "$RADAR" != "1" ]; then
  echo "ERROR: --radar-shuffle requires --radar: it is the --radar run with the" >&2
  echo "       radar mispaired to far-apart keyframes, so it needs real radar" >&2
  echo "       reads to mispair." >&2
  exit 2
fi
if [ "$RADAR_SHUFFLE" = "1" ] && { [ "$RADAR_EMPTY" = "1" ] || [ "$RADAR_END" = "1" ]; }; then
  echo "ERROR: --radar-shuffle is mutually exclusive with --radar-empty and" >&2
  echo "       --radar-end: one run can withhold the radar, mispair it, or" >&2
fi

# The dense end-vector fusion was deleted from the network, so asking for a
# velocity warp AND an end-vector would only put dead weight in the batch.
if [ "$RADAR_MOTION" = "1" ] && [ "$RADAR_END" = "1" ]; then
  echo "ERROR: --radar-motion and --radar-end are mutually exclusive: the radar" >&2
  echo "       end-vector fusion was removed from the network, so --radar-end" >&2
  echo "       would only emit a batch field nothing reads." >&2
  usage >&2
  exit 2
fi
# --radar-empty with --radar-motion is a deliberate CONTROL: the plane is then
# all-zero, so the warp stays inert and the run scores like the lidar-only
# baseline.  Worth a note, not an error.
if [ "$RADAR_MOTION" = "1" ] && [ "$RADAR_EMPTY" = "1" ]; then
  echo "NOTE: --radar-empty with --radar-motion emits an ALL-ZERO motion plane," >&2
  echo "      i.e. the velocity warp is inert -- the control run that shows the" >&2
  echo "      injection costs nothing where radar has no data." >&2
fi

# Checked here rather than left to make_run_configs.py so a typo costs no
# conversion pass, and so the message names the flag the user typed.
case "$TEMPORAL" in
  ""|keyframe|sweep) ;;
  *) echo "ERROR: --temporal takes keyframe or sweep, got '$TEMPORAL'" >&2; exit 2 ;;
esac

case "$EGO_COMP" in
  ""|on|off) ;;
  *) echo "ERROR: --ego-comp/FOURDENOISE_EGO_COMP takes on or off, got '$EGO_COMP'" >&2
     echo "       (leave it unset to keep the config's own value)" >&2; exit 2 ;;
esac

# Non-negative integers; checked here (not in make_run_configs.py) so a typo
# costs no conversion pass, same rule as --temporal/--ego-comp above.
for mini_value in "$MINI_CHUNK" "$MINI_VALID"; do
  case "$mini_value" in
    ''|*[!0-9]*)
      echo "ERROR: --mini-chunk/--mini-valid take a non-negative integer" >&2
      echo "       (0 = mini-epoch mode off), got '$mini_value'." >&2
      exit 2 ;;
  esac
done

# ---------------------------------------------------------------- requirable
# Keep this OUT of the run logic: a run that has already produced 30k sidecars
# must not die because the environment changed under it.
need_cmd() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "ERROR: '$1' not found. Export an environment that provides it," >&2
    echo "       or pass --python /path/to/python3." >&2
    exit 2
  }
}

need_python() {
  need_cmd "$PY"
  local missing=""
  for mod in "$@"; do
    "$PY" -c "import $mod" >/dev/null 2>&1 || missing="$missing $mod"
  done
  if [ -n "$missing" ]; then
    # --dry-run exists to show the commands on a machine that cannot run them
    # (that is its whole point when setting up a new environment), so report
    # and continue rather than failing the very thing it is meant to print.
    if [ "$DRY_RUN" = 1 ]; then
      echo "note: this python is missing:$missing (ok for --dry-run)" >&2
      return 0
    fi
    echo "ERROR: this python is missing:$missing" >&2
    echo "       python: $("$PY" -c 'import sys; print(sys.executable)')" >&2
    echo "       Install them, or run inside an environment that has them (see README)." >&2
    exit 2
  fi
}

# ------------------------------------------------------------------ list
if [ "$DO_LIST" = 1 ]; then
  found=0
  for dir in "$REPO"/logs/pipeline/*/; do
    [ -d "$dir" ] || continue
    [ -f "$dir/run.json" ] || continue
    found=1
    printf '%s\n' "$(basename "$dir")"
    sed 's/^/    /' "$dir/run.json"
    ckpt="$(ls -d "$dir"log/logs/*snowfall/FourDenoiseNet 2>/dev/null | tail -1)"
    [ -n "$ckpt" ] && printf '    checkpoint: %s\n' "$ckpt"
  done
  [ "$found" = 1 ] || echo "no runs yet (looked in logs/pipeline/*/run.json)"
  exit 0
fi

# ------------------------------------------------------------ path checks
# A --resume run reads its dataset root back out of run.json, so it must not be
# forced to repeat --root here; the resolved value is validated after the resume
# block below.
if { [ "$DO_CONVERT" = 1 ] || [ "$DO_TRAIN" = 1 ]; } && [ "$DO_RESUME" = 0 ]; then
  if [ -z "$ROOT" ]; then
    echo "ERROR: pass --root /path/to/$DATASET_LABEL (the dir containing $VERSION/)" >&2
    echo "       or set FOURDENOISE_ROOT." >&2
    exit 2
  fi
  if [ ! -d "$ROOT" ]; then
    echo "ERROR: dataset root '$ROOT' is not a directory" >&2
    exit 2
  fi
fi

# Normalise --out to an absolute path: `files.snowfall_dir` is written verbatim
# into the run config, and the trainer is launched from
# networks/train/tasks/semantic/, so a RELATIVE --out would resolve against that
# directory, match no sidecars, and silently train on plain clean data.
case "$OUT" in
  /*) ;;
  *) OUT="$PWD/$OUT" ;;
esac
OUT="${OUT%/}"

mkdir -p "$REPO/logs/pipeline"
STAMP="$(date +%Y-%m-%d-%H%M%S)"
LOG="$REPO/logs/pipeline/$STAMP.log"
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

# --------------------------------------------------------------- waiting
if [ "$DO_WAIT" = 1 ]; then
  need_python json
  expected=0
  if [ -f "$ROOT/$VERSION/$KEYFRAME_JSON" ]; then
    expected="$("$PY" -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" \
                "$ROOT/$VERSION/$KEYFRAME_JSON" 2>/dev/null || echo 0)"
  fi
  say "waiting for an in-flight converter (expecting ${expected:-?} keyframes)"
  for _ in $(seq 1 4320); do          # 12 s * 4320 = 12 h
    have=$(find "$OUT" -name '*.snow.npz' 2>/dev/null | wc -l)
    if ! pgrep -f "$CONVERTER_PATTERN" >/dev/null 2>&1; then
      say "no converter running (found $have sidecars)"
      if [ "${expected:-0}" -gt 0 ] && [ "$have" -lt "$expected" ]; then
        say "resuming the converter ($have of $expected)"
        SNOWFALL_THREADS=1 "$PY" "$CONVERTER" \
          --root "$ROOT" --out-root "$OUT" --version "$VERSION" \
          --cache-dir "$REPO/tools/.cache/snowfall_particles" \
          --jobs "$JOBS" --progress "$PROGRESS" \
          --report "$OUT/convert_report.json" 2>&1 | tee -a "$LOG"
        rc=${PIPESTATUS[0]}
        say "converter exited $rc"
        [ "$rc" != 0 ] && [ "$rc" != 2 ] && exit "$rc"
      fi
      break
    fi
    sleep 12
  done
  DO_CONVERT=0
fi

# --------------------------------------------------------------- conversion
if [ "$DO_CONVERT" = 1 ]; then
  need_python numpy scipy yaml sklearn tqdm matplotlib

  # This deletes a whole tree and $OUT is user/env controlled, so refuse when it
  # does not look like a snowfall mirror or is somewhere obviously wrong.
  if [ "$FORCE" = 1 ]; then
    if [ "${#OUT}" -lt 8 ] || [ "$OUT" = "$REPO" ] || [ "$OUT" = "$ROOT" ] || [ "$OUT" = "$HOME" ]; then
      say "ERROR: refusing to delete OUT='$OUT'; pass a dedicated --out directory"
      exit 2
    fi
    if [ -e "$OUT" ] && [ ! -d "$OUT" ]; then
      say "ERROR: OUT='$OUT' exists and is not a directory"
      exit 2
    fi
    if [ -d "$OUT" ]; then
      unexpected=$(ls -A "$OUT" 2>/dev/null | grep -vxE 'snowfall|convert_report.json|manifest.json' | head -5)
      if [ -n "$unexpected" ]; then
        say "ERROR: OUT='$OUT' does not look like a snowfall output dir;"
        say "       unexpected entries: $(echo "$unexpected" | tr '\n' ' ')"
        exit 2
      fi
    fi
    say "removing existing sidecars at $OUT (--force)"
    rm -rf "$OUT"
  fi

  have=$(find "$OUT" -name '*.snow.npz' 2>/dev/null | wc -l)
  say "converting ($have sidecars already present; existing ones are skipped)"
  if [ "$DRY_RUN" = 1 ]; then
    say "would run: SNOWFALL_THREADS=1 $PY $CONVERTER \\"
    say "  --root $ROOT --out-root $OUT --version $VERSION \\"
    say "  --cache-dir $REPO/tools/.cache/snowfall_particles --jobs $JOBS \\"
    say "  --progress $PROGRESS --report $OUT/convert_report.json ${CONVERT_EXTRA[*]:-}"
  else
    SNOWFALL_THREADS=1 "$PY" "$CONVERTER" \
      --root "$ROOT" --out-root "$OUT" --version "$VERSION" \
      --cache-dir "$REPO/tools/.cache/snowfall_particles" \
      --jobs "$JOBS" --progress "$PROGRESS" \
      --report "$OUT/convert_report.json" \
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

if [ "$DO_CONVERT" = 1 ] || [ "$DO_WAIT" = 1 ]; then
  n=$(find "$OUT" -name '*.snow.npz' 2>/dev/null | wc -l)
  say "conversion stage done: $n sidecars under $OUT"
fi

# ------------------------------------------------------------------ training
if [ "$DO_TRAIN" = 1 ]; then
  need_python torch numpy yaml cv2 tensorboard

  NAME="$(date +%Y-%m-%d-%H%M%S)"
  RESUME_ARGS=()
  if [ "$DO_RESUME" = 1 ]; then
    if [ -n "$RESUME_CKPT" ]; then
      # --resume <checkpoint FILE>: continue from exactly one file written by
      # the trainer (`FourDenoiseNet`, `FourDenoiseNet_train_best`,
      # `FourDenoiseNet_valid_best`, or the durable per-epoch
      # `FourDenoiseNet_epoch_<N>`).  The run dir is found by walking up from
      # the checkpoint until a run.json shows up: the pipeline layout is
      # logs/pipeline/<name>/log/logs/<stamp>snowfall/<ckpt>, i.e. three
      # levels up.  The run's own copied arch_cfg.yaml/data_cfg.yaml are what
      # must be trained with again -- not whatever the tracked configs happen
      # to say now.
      LOG_DIR="$(dirname "$RESUME_CKPT")"
      RUN=""
      d="$(dirname "$LOG_DIR")"
      for _ in 1 2 3 4 5 6; do
        if [ -f "$d/run.json" ]; then RUN="$d"; break; fi
        d="$(dirname "$d")"
      done
      if [ -z "$RUN" ] || [ ! -f "$RUN/arch_cfg.yaml" ] || [ ! -f "$RUN/data_cfg.yaml" ]; then
        say "ERROR: no pipeline run (run.json + arch_cfg.yaml/data_cfg.yaml) above"
        say "       $RESUME_CKPT; resume by run name instead: --resume <name>"
        exit 2
      fi
      CHECK_FILE="$RESUME_CKPT"
      # train.py treats --resume and --pretrained as mutually exclusive, so the
      # checkpoint must travel via --resume, never via -p.
      PRETRAINED=""
      RESUME_ARGS=(--resume "$RESUME_CKPT")
      say "resuming run $RUN from checkpoint $RESUME_CKPT"
    else
      if [ -n "$RESUME_NAME" ]; then
        RUN="$REPO/logs/pipeline/$RESUME_NAME"
      else
        RUN="$(ls -d "$REPO"/logs/pipeline/*/ 2>/dev/null | sort | tail -1)"
        RUN="${RUN%/}"
      fi
      if [ -z "${RUN:-}" ] || [ ! -f "$RUN/run.json" ]; then
        say "ERROR: no run to resume; run without --resume first"
        exit 2
      fi
      LOG_DIR="$(ls -d "$RUN"/log/logs/*snowfall 2>/dev/null | tail -1)"
      if [ -z "$LOG_DIR" ] || [ ! -f "$LOG_DIR/FourDenoiseNet" ]; then
        say "ERROR: $RUN has no checkpoint to resume from"
        exit 2
      fi
      # The name-based path keeps the historical `-p <logdir>` semantics: it
      # always continues from `last` (FourDenoiseNet), never from a best or a
      # per-epoch file.
      PRETRAINED="$LOG_DIR"
      CHECK_FILE="$LOG_DIR/FourDenoiseNet"
      say "resuming run $RUN (checkpoint $LOG_DIR)"
    fi
    # Prefer the dataset root the run itself recorded.
    # `[^"]*` rather than `.*`: a greedy match runs to the LAST quote on the
    # line and swallows the rest of the JSON object.
    ROOT_FROM_RUN="$(sed -n 's/.*"dataset_root": *"\([^"]*\)".*/\1/p' "$RUN/run.json")"
    [ -n "$ROOT_FROM_RUN" ] && ROOT="$ROOT_FROM_RUN"
    if [ -z "$ROOT" ] || [ ! -d "$ROOT" ]; then
      say "ERROR: cannot resume: the dataset root is unknown or missing"
      say "       (run.json says '${ROOT_FROM_RUN:-<nothing>}'); pass --root"
      exit 2
    fi
    # A checkpoint carries the head width it was trained with, and the head is
    # sized from len(learning_map_inv).  Resuming a run whose class space has
    # since changed fails deep inside load_state_dict with a shape mismatch, so
    # say so up front instead.
    n_ckpt="$("$PY" - "$CHECK_FILE" <<'PYEOF' 2>/dev/null || echo ""
import sys, zipfile
# The head width is the first dimension of `logits.weight`.  Read it out of the
# checkpoint's pickle without importing torch: the tensor's shape is stored as a
# tuple of small ints (opcode K<byte>) right after the storage key.
with zipfile.ZipFile(sys.argv[1]) as z:
    raw = z.read([n for n in z.namelist() if n.endswith("data.pkl")][0])
i = raw.find(b"logits.weight")
if i < 0:
    sys.exit(1)
j = raw.find(b"QK\x00(", i)          # start of the shape tuple
if j < 0:
    sys.exit(1)
k = j + 4
if raw[k:k + 1] != b"K":
    sys.exit(1)
print(raw[k + 1])
PYEOF
)"
    n_cfg="$("$PY" -c "import yaml,sys; print(len(yaml.safe_load(open(sys.argv[1]))['learning_map_inv']))" "$RUN/data_cfg.yaml" 2>/dev/null || echo "")"
    if [ -n "$n_ckpt" ] && [ -n "$n_cfg" ] && [ "$n_ckpt" != "$n_cfg" ]; then
      say "ERROR: this checkpoint was trained with a ${n_ckpt}-wide head but the"
      say "       run config now has ${n_cfg} classes; the class space changed."
      say "       Start a NEW run instead of resuming (the old weights cannot be"
      say "       reused across a different label space)."
      exit 2
    fi
  else
    RUN="$REPO/logs/pipeline/$NAME"
    PRETRAINED=""
  fi

  if [ "$DO_RESUME" = 0 ]; then
    cfg_args=(--run "$RUN" --dataset "$DATASET" --version "$VERSION"
              --epochs "$EPOCHS" --workers "$WORKERS" --dataset-root "$ROOT")
    # Only point the run at the snowfall tree when there are sidecars to use;
    # an empty tree means "plain clean-data training".
    n=$(find "$OUT" -name '*.snow.npz' 2>/dev/null | wc -l)
    if [ "${n:-0}" -gt 0 ]; then
      cfg_args+=(--snowfall-dir "$OUT")
    else
      say "no sidecars under $OUT; training on plain $DATASET_LABEL"
    fi
    # Build repeated flags as an ARRAY.  `${PILOT_SCENES[@]/#/--scenes }` looks
    # equivalent but is not: the replacement yields ONE word containing a
    # literal space, so argparse sees `--scenes scene-0001` as a single unknown
    # option and refuses to write the config.
    for scene in ${PILOT_SCENES[@]+"${PILOT_SCENES[@]}"}; do
      cfg_args+=(--scenes "$scene")
    done
    if [ "$RADAR" = "1" ]; then
      cfg_args+=(--radar)
    fi
    if [ "$RADAR_END" = "1" ]; then
      cfg_args+=(--radar-end)
    fi
    if [ "$RADAR_EMPTY" = "1" ]; then
      cfg_args+=(--radar-empty)
    fi
    if [ "$RADAR_SHUFFLE" = "1" ]; then
      cfg_args+=(--radar-shuffle)
    fi
    if [ "$RADAR_MOTION" = "1" ]; then
      cfg_args+=(--radar-motion)
    fi
    # An empty TEMPORAL means "whatever the tracked config says", which keeps
    # the historical default exactly; only a non-empty value is forwarded.
    if [ -n "$TEMPORAL" ]; then
      cfg_args+=(--temporal "$TEMPORAL")
    fi
    if [ "$TEMPORAL_NONE" = "1" ]; then
      cfg_args+=(--temporal-none)
    fi
    # An empty EGO_COMP means 'whatever the tracked config says', exactly like
    # TEMPORAL above; only an explicit on/off is forwarded.
    if [ "$EGO_COMP" = "on" ]; then
      cfg_args+=(--ego-comp)
    elif [ "$EGO_COMP" = "off" ]; then
      cfg_args+=(--no-ego-comp)
    fi
    # The mode header goes through `say` so it lands in the run log too: a
    # reader of logs/pipeline/*.log can then see the epoch cadence the
    # checkpoint names (`FourDenoiseNet_epoch_N`) actually mean.  0 on either
    # side simply says that half is off.
    if [ "$MINI_CHUNK" != "0" ] || [ "$MINI_VALID" != "0" ]; then
      say "mini-epoch mode ON: $MINI_CHUNK-kf chunks, fixed $MINI_VALID-kf validation"
    fi
    if [ "$MINI_CHUNK" != "0" ]; then
      cfg_args+=(--mini-chunk "$MINI_CHUNK")
    fi
    if [ "$MINI_VALID" != "0" ]; then
      cfg_args+=(--mini-valid "$MINI_VALID")
    fi
    if [ "$DRY_RUN" = 1 ]; then
      say "would run: $PY tools/make_run_configs.py ${cfg_args[*]}"
    else
      "$PY" "$REPO/tools/make_run_configs.py" "${cfg_args[@]}" 2>&1 | tee -a "$LOG"
      if [ ! -f "$RUN/data_cfg.yaml" ]; then
        say "ERROR: failed to write the run configs; not starting training"
        exit 2
      fi
    fi
  fi

  say "starting training ($EPOCHS epochs, workers=$WORKERS)"
  if [ "$DRY_RUN" = 1 ]; then
    say "would run: cd $REPO/networks/train/tasks/semantic && $PY train.py \\"
    say "  -d $ROOT -ac $RUN/arch_cfg.yaml -dc $RUN/data_cfg.yaml \\"
    say "  -l $RUN/log -p '$PRETRAINED' -n snowfall"
    [ "${#RESUME_ARGS[@]}" -gt 0 ] && say "  --resume '$RESUME_CKPT'"
    exit 0
  fi
  cd "$REPO/networks/train/tasks/semantic"
  # train.py does `from tasks.semantic.modules.trainer import *`, so it MUST run
  # from this directory.  `-p ""` for a new run; train.py treats "" and None
  # alike as "from scratch".  The dataset is resolved from the run's data config
  # (`dataset/<name>/parser.py`), so `-d` only has to point at the right root.
  "$PY" train.py -d "$ROOT" -ac "$RUN/arch_cfg.yaml" -dc "$RUN/data_cfg.yaml" \
    -l "$RUN/log" -p "$PRETRAINED" -n snowfall \
    ${RESUME_ARGS[@]+"${RESUME_ARGS[@]}"} 2>&1 | tee -a "$LOG"
  say "trainer exited ${PIPESTATUS[0]}"
  say "run dir: $RUN"
fi

say "pipeline done; log at $LOG"
