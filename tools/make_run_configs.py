#!/usr/bin/env python3
"""Materialise a run's ``arch_cfg.yaml`` + ``data_cfg.yaml`` (+ ``run.json``).

The tracked ``config/labels/nuscenes-lidarseg.yaml`` keeps
``files.snowfall_dir: null`` so that PLAIN nuScenes training stays the default
and a stray ``git add -A`` can never point a training run at a sidecar tree.
A snowfall run therefore needs a run-local copy, and this is the single place
that produces it -- the shell drivers call it, so they cannot drift apart the
way duplicated heredocs would.

Two rules here are load-bearing; both were bugs before they were rules:

1. BOTH version keys are set (``version`` and ``files.version``).  ``infer.py``
   and ``evaluate_iou.py`` build a ``Layout`` that prefers ``files.version``
   while ``train.py`` takes ``version=`` separately; when the two disagree a
   model trains on one split and infers on another, silently.

2. With ``--snowfall-dir``, the train/valid split is narrowed to the scenes
   that actually have sidecars.  A split where most keyframes are unaugmented
   is not a snowfall run, and silently training it produces plausible-looking
   numbers for the wrong task.

``--dataset`` picks the dataset FAMILY (``nuscenes``, the default, or
``mantruckscenes`` = MAN TruckScenes).  Everything family-specific -- which
labels config, which release, which measured normalisation constants, which
module sizes the end-fusion vector -- lives in ``DATASET_PROFILES`` below, so
the nuScenes path keeps the exact values it had before the option existed.

Usage (normally via tools/pipeline.sh)::

    python3 tools/make_run_configs.py --run <dir> --snowfall-dir <dir> \
        --version v1.0-trainval --epochs 10 --workers 4

    python3 tools/make_run_configs.py --run <dir> --dataset mantruckscenes \
        --snowfall-dir /home/mitch/truck_snow --epochs 10
"""

import argparse
import glob
import importlib
import json
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "tools"))

import snowfall_sidecar  # noqa: E402

# ------------------------------------------------------------------ families
# Per-family run-config data.  The two families are NOT interchangeable
# constants: nuScenes projects onto a 32x1024 grid over +10.67/-30.67 deg while
# MAN TruckScenes projects onto a measured 64x1920 grid over +/-45 deg
# (config/labels/mantruckscenes-snowfall.yaml), so a constant fitted on one grid
# is meaningless on the other.  Each profile carries:
#
#   labels_cfg   the tracked labels config the run copies
#   version      the release the run defaults to
#   lidar_channel fallback for the sweep pre-flight (``files.lidar_channel``
#                wins when the labels config sets it, which both do)
#   sensor       arch ``dataset.sensor`` overrides needed because the tracked
#                networks/fourdenoisenet.yml is written for nuScenes geometry;
#                None means "the tracked arch config is already right"
#   augmented    (means, stds) of the 5 LiDAR channels ON the snowfall-augmented
#                distribution; None means the tracked arch config already holds
#                them (nuScenes)
#   plain        (means, stds) of the 5 LiDAR channels on unaugmented keyframes,
#                plus the ``content`` prior a plain run must use
#   augmented_content
#                the ``content`` prior of a snowfall run; None means the tracked
#                labels config already carries the right one
#   radar_aug    (means, stds) of the 2 radar channels (rcs, radial velocity)
#                when sidecars are present
#   radar_plain  the same on unaugmented keyframes
#   radar_norm   optional: when the profile sets it, image-mode radar runs get a
#                ``sensor.radar_norm`` block and the radar channels' own
#                ``img_means``/``img_stds`` entries become the identity (0.0,
#                1.0), because the parser then normalises those channels itself
#                on the cells the radar merge says are OCCUPIED (see
#                ``NuScenes._radar_occupancy_scale``).  Profiles without it keep
#                the full-image constants and the historical parser path.
#   radar_dim_modules ordered modules to read ``RADAR_END_DIM`` from for
#                ``--radar-end``; the FIRST one defining it wins, because the
#                width must come from the code that BUILDS the vector
DATASET_PROFILES = {
    "nuscenes": {
        "label": "nuScenes",
        "labels_cfg": os.path.join(REPO, "config", "labels",
                                    "nuscenes-lidarseg.yaml"),
        "version": "v1.0-trainval",
        "lidar_channel": "LIDAR_TOP",
        "sensor": None,
        "augmented": None,
        # Measured over 120 scene-spread v1.0-trainval keyframes with
        # ``files.snowfall_dir: null``, valid pixels only (proj_mask), pooled
        # 3,174,482 pixels: range 13.0386 +/- 13.6139, x 0.4050 +/- 12.2739,
        # y -0.3345 +/- 14.1325, z -0.5594 +/- 2.0918, intensity 20.3402 +/-
        # 19.8437.  With the augmented constants a plain frame normalizes to
        # range mean 0.387 / std 1.232 instead of 0/1.
        "plain": ((13.0386, 0.4050, -0.3345, -0.5594, 20.3402),
                  (13.6139, 12.2739, 14.1325, 2.0918, 19.8437),
                  # Same argument for the noise prior: with no sidecar, raw 32
                  # never occurs, so `content` must be the void-only pixel prior
                  # (noise 0.000351, clean 0.999649).  Leaving the augmented
                  # 0.164818 there makes `loss_w = 1/(content + epsilon_w)` hand
                  # noise 6.03 instead of 741.7, i.e. the rare real-noise class
                  # is under-weighted ~120x.
                  {0: 0.000351, 1: 0.999649, 255: 0.0}),
        # Measured on real returns from ALL FIVE radar units, merged exactly as
        # `NuScenesParser._radar_project_merge()` merges them (RCS = strongest
        # return per cell across the units, velocity = mean of the units that
        # returned a non-zero velocity in that cell), over the SAME full image
        # the parser normalises (empty cells included -- the parser divides by
        # std without an occupancy mask, so the constants must be the full-image
        # moments):
        #   rcs 0.0442 +/- 0.8169, radial velocity -0.0002 +/- 0.1073, pooled
        #   over 65,536,000 cells (32x1024 x 2000 keyframes) of which 338,467
        #   (0.516%) are occupied.
        # Sample: 2000 scene-spread v1.0-trainval TRAIN keyframes, drawn
        # round-robin over the split's scenes in sorted scene order (no RNG, so
        # the sample reproduces exactly), measured with
        # `tools/compute_dataset_stats.py --dataset /mnt/nuScenes -s train
        # --n 2000 --radar` and the calibrated beam ladder the parser uses.
        # Occupied cells only: rcs 8.56 +/- 7.50, velocity -0.040 +/- 1.492.
        # The previous pair (rcs 0.0148 +/- 0.4906, velocity 0.0000 +/- 0.0574
        # over 3,932,160 cells / 0.143% occupied) was measured on RADAR_FRONT
        # alone, i.e. a ~3.5x sparser image: with five units the occupancy and
        # both moments rise, so the old constants mis-scaled every radar value.
        #
        # OCCUPANCY NORMALISATION (`sensor.radar_norm`, written for image-mode
        # radar runs).  The full-image pair above is the right constant for a
        # cell that holds NOTHING, but a terrible one for a cell that holds a
        # return: 0.5% of the image carries every hit, so dividing by std 0.1073
        # turns a raw +/-13 m/s return into ~121 sigma.  Instead the parser now
        # normalises the radar channels itself, on the merge's occupancy mask:
        #     hit       -> clip((raw - mean) / std, +/-clip)
        #     empty cell -> clip((0 - mean) / std, +/-clip)
        # with the OCCUPIED-only moments below, so a hit lands near +/-1 sigma
        # and the tail is bounded.  Those channels' img_means/img_stds entries
        # are then (0.0, 1.0) -- the uniform per-channel pass of the whole stack
        # becomes a no-op for radar, and the lidar constants are untouched.
        # Empty cells therefore carry a shared constant (-1.1413 for rcs,
        # -0.0268 for velocity), which `--radar-empty` reproduces exactly: the
        # ablation and the fusion run keep one input geometry.
        #
        # The full-image pair is KEPT as the fallback: a config without
        # `radar_norm` (any run generated before this change, and every
        # checkpoint trained that way) still means exactly what it meant.
        # APPEND, never insert: index 4 must stay the lidar intensity.
        "radar_aug": ([0.0442, -0.0002], [0.8169, 0.1073]),
        # `radar_aug` and `radar_plain` are the SAME pair for nuScenes:
        # snowfall augmentation synthesises LIDAR points and never rewrites the
        # radar .pcd files, so the radar projection is identical with and
        # without sidecars.  (TruckScenes differs, because its converter
        # re-renders the radar raster.)
        "radar_plain": ([0.0442, -0.0002], [0.8169, 0.1073]),
        # Occupied-only moments of the same measurement, i.e. the 338,467 cells
        # that received a return: rcs 8.56 +/- 7.50, radial velocity
        # -0.040 +/- 1.492.  clip 3.0 keeps a hit inside +/-3 occupied sigma.
        # TruckScenes deliberately has no such key: its converter re-renders the
        # radar raster, so its constants are re-measured per augmentation mode.
        "radar_norm": {"mode": "occupancy",
                       "means": [8.56, -0.040],
                       "stds": [7.50, 1.492],
                       "clip": 3.0},
        "augmented_content": None,
        "radar_dim_modules": ("dataset.nuscenes.radar",),
        # Module that owns the authoritative radar channel NAMES for this
        # family.  nuScenes used to be None because the tracked arch config was
        # written as the single-unit rig (`radar_channels: ["RADAR_FRONT"]`);
        # the radar runs now fuse the full five-unit rig, and the tracked config
        # still carries the front-only list -- which would OVERRIDE the parser's
        # all-five default and hand the network 1/5 of the radar field while
        # looking like a --radar run.  Pointing at the module makes main() re-read
        # the names from `dataset.nuscenes.radar.RADAR_CHANNELS`, exactly as the
        # TruckScenes family already does (see the correction block there).
        "radar_channels_module": "dataset.nuscenes.radar",
    },
    # MAN TruckScenes (a.k.a. "mann").  Every number below was measured on this
    # repo's OWN TruckScenes projection, with
    # ``networks/train/tasks/semantic/dataset/mantruckscenes``: the parser run
    # with img_means 0 / img_stds 1 so the raw channel values are pooled,
    # LiDAR channels over proj_mask > 0 and radar channels over the FULL 64x1920
    # image (empty cells included) -- the same convention the nuScenes constants
    # above were fit with.  Channel order is range, x, y, z, remission, rcs,
    # radial velocity.  Scripts and the pooled raw sums live in
    # /home/mitch/mann_stats/ (measure_stats.py, measure_content.py, stats.json,
    # content.json).
    #
    #   augmented: 200 keyframes of the converted pilot mirror (5 scenes).
    #     The snow rate of that pilot is 1.38% of points, matching the 1.44% of
    #     the full 23,902-keyframe conversion, so the rate is representative;
    #     the SCENE diversity is not (one drive), which is the known limitation
    #     of these constants.
    #   plain:     200 keyframes drawn from 200 different scenes (of 7983).
    "mantruckscenes": {
        "label": "MAN TruckScenes",
        "labels_cfg": os.path.join(REPO, "config", "labels",
                                    "mantruckscenes-snowfall.yaml"),
        "version": "v1.2-trainval",
        "lidar_channel": "LIDAR_TOP_FRONT",
        # networks/fourdenoisenet.yml is the nuScenes grid, so a TruckScenes run
        # must re-point the geometry too, not only the constants: the parser
        # receives ``arch_cfg``'s dataset.sensor (trainer.py builds it from the
        # ARCH config, not the data config), so a stale fov/grid here would make
        # the run project onto nuScenes' 32x1024 while the labels config says
        # 64x1920.  radar_channels is the 6-channel TruckScenes rig; the names
        # are the ones on disk (samples/RADAR_LEFT_FRONT ... sweeps/...), and
        # main() re-reads them from dataset.mantruckscenes.metadata anyway --
        # see the correction block there for why a wrong name is silent.
        "sensor": {
            "name": "LIDAR_TOP_FRONT",
            "type": "spherical",
            "fov_up": 45.0,
            "fov_down": -45.0,
            "img_prop": {"height": 64, "width": 1920},
            "radar_channels": ["RADAR_LEFT_FRONT", "RADAR_LEFT_SIDE",
                               "RADAR_LEFT_BACK", "RADAR_RIGHT_FRONT",
                               "RADAR_RIGHT_SIDE", "RADAR_RIGHT_BACK"],
        },
        "augmented": ([6.532356, 3.685763, -0.273442, 1.191258, 7.347689],
                      [5.104909, 2.347164, 6.387856, 2.709092, 14.126409]),
        # A plain TruckScenes run has no simulated snow and TruckScenes ships no
        # unlabelled points either, so the noise slot is empty: `content` keys
        # are RAW ids mapped through learning_map (trainer.py:204-207), raw 1 is
        # the only label the converter ever writes, and raw 0 / raw 32 are 0.
        "plain": ((6.570262, 3.556697, -0.524351, 1.041455, 4.899427),
                  (5.117200, 2.386727, 6.563293, 2.563421, 11.762400),
                  {0: 0.0, 1: 1.0, 32: 0.0, 255: 0.0}),
        "radar_aug": ([0.080051, -0.002829], [1.094342, 0.175372]),
        "radar_plain": ([0.060813, -0.003735], [0.967185, 0.216249]),
        # TruckScenes runs get the WIDE radar stack: the velocity channel is
        # beam-filled over each return's angular footprint (gated on lidar
        # depth), `radar_valid` says measured / beamed-in / nothing, and
        # (velocity_prev, radar_valid_prev) rasterise the PRE-FRAME's own radar
        # -- see dataset/nuscenes/radar.beam_fill and
        # parser._radar_preframe_channels.  The pre-frame only carries a
        # different measurement on this dataset (100 ms keyframes, ego-local
        # scans, `ego_compensate_pre_frame: true` in the labels config), which
        # is why it is a per-family flag and not global; nuScenes stays on the
        # historical 7-channel stack.
        "radar_wide": True,
        # Validity flags are normalised as mean 0 / std 1 so the literal
        # {0.0, 0.5, 1.0} grid reaches the network unchanged; velocity_prev is
        # the same physical quantity as velocity, so it reuses that constant.
        # Order must match the stack: radar_valid, velocity_prev,
        # radar_valid_prev.
        "radar_wide_extra": ((0.0, None, 0.0), (1.0, None, 1.0)),
        # MEASURED AT PIXEL LEVEL over the same 200 augmented pilot keyframes
        # (3,841,840 valid pixels; 54,206 of them xentropy 2 = 1.4109%):
        # /home/mitch/mann_stats/content.json.  Keys are RAW ids, because
        # trainer.py:204-207 maps them through learning_map and ACCUMULATES
        # (raw 32 -> xentropy 2, raw 1 -> 1).  The copied nuScenes prior
        # {0: 0.164818} would hand the noise slot loss_w = 1/(0.165 + eps) while
        # TruckScenes snow covers only 1.4% of pixels, i.e. under-weight the
        # noise class ~6x relative to a correctly fitted run.
        "augmented_content": {0: 0.0, 1: 0.985891, 32: 0.014109, 255: 0.0},
        # dataset/mantruckscenes/radar_image.py renders the polar raster but the
        # aggregate vector is built by dataset.nuscenes.radar.aggregate_radar_points,
        # which the TruckScenes parser reuses; dataset.mantruckscenes.parser
        # re-exports the true width, so try the dataset's own module first and
        # fall back to the shared builder.
        "radar_dim_modules": ("dataset.mantruckscenes.radar_image",
                              "dataset.mantruckscenes.parser"),
        # dataset.mantruckscenes.metadata.RADAR_CHANNELS is the authoritative
        # list of the six units; main() copies it into the arch sensor (see the
        # comment there) because a channel name the loader cannot index is a
        # silent zero-radar run, not an error.
        "radar_channels_module": "dataset.mantruckscenes.metadata",
    },
}


def scenes_with_sidecars(snowfall_dir):
    """Map scene -> sorted [sample_token, ...] for COMPLETE sidecar pairs.

    Walks the mirror the converter writes
    (``<snowfall_dir>/snowfall/<scene>/<token>.snow.npz``) and requires both
    files, matching the parser, ``evaluate_iou`` and ``DROR_infer``: a lone
    ``.npz`` is a half-written conversion, not a usable keyframe.
    """
    suffix = snowfall_sidecar.SIDECAR_SUFFIX
    found = {}
    for path in glob.glob(os.path.join(snowfall_dir, "snowfall", "*",
                                       "*" + suffix)):
        stem = os.path.basename(path)[: -len(suffix)]
        scene = os.path.basename(os.path.dirname(path))
        labels = os.path.join(os.path.dirname(path), stem + ".snow.labels.bin")
        if os.path.isfile(labels):
            found.setdefault(scene, []).append(stem)
    for tokens in found.values():
        tokens.sort()
    return found


# Point ceiling a 360 deg merged TruckScenes keyframe needs.  A merged frame
# measures ~260k returns (see tools/tests/test_mann_lidar_merge.py), and the
# parent `__getitem__` rejects any scan above `dataset.max_points`, so
# --lidar-merge has to move that ceiling in the same breath as the files key.
LIDAR_MERGE_MAX_POINTS = 400000


def dilate_row_px(az_px):
  """Elevation radius paired with ``--radar-dilate AZPX``.

  The divisor belongs to the code that dilates --
  ``dataset/mantruckscenes/radar_image.py::DEFAULT_DILATE_ROW_DIV`` -- so it is
  read out of that file rather than duplicated here.  Parsed, not imported: the
  module pulls in numpy and the dataset package, which a config generator run
  outside the training environment need not have.
  """
  path = os.path.join(REPO, "networks", "train", "tasks", "semantic",
                      "dataset", "mantruckscenes", "radar_image.py")
  try:
    with open(path) as handle:
      match = re.search(r"^DEFAULT_DILATE_ROW_DIV\s*=\s*(\d+)", handle.read(), re.M)
    div = int(match.group(1)) if match else 6
  except OSError:
    div = 6
  return max(1, int(az_px) // max(1, div))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True,
                        help="directory to write the configs into")
    parser.add_argument("--snowfall-dir", default=None,
                        help="sidecar tree; omit for plain training on the "
                             "dataset's clean keyframes")
    parser.add_argument("--dataset", default="nuscenes",
                        choices=tuple(DATASET_PROFILES),
                        help="dataset family: picks the labels config, the "
                             "release, the measured normalisation constants and "
                             "the module that sizes the --radar-end vector.  "
                             "'mantruckscenes' is MAN TruckScenes and defaults "
                             "--data-cfg to config/labels/mantruckscenes-snowfall.yaml "
                             "and --version to v1.2-trainval")
    parser.add_argument("--version", default=None,
                        help="dataset release; defaults to the --dataset family's "
                             "(v1.0-trainval for nuscenes, v1.2-trainval for "
                             "mantruckscenes)")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--dataset-root", default=os.environ.get("FOURDENOISE_ROOT", ""),
                        help="recorded in run.json so `pipeline.sh --resume` can "
                             "recover the root a later session cannot")
    # action="append" (repeatable, one value per flag) rather than nargs="*":
    # the caller may build these flags dynamically, and repeating a nargs="*"
    # option silently keeps only the LAST group.
    parser.add_argument("--radar", action="store_true",
                        help="enable radar fusion: append the radar RCS and "
                             "radial-velocity channels to the input (new runs "
                             "only -- lidar-only checkpoints cannot be resumed "
                             "with the flag on).  Mutually exclusive with "
                             "--radar-end")
    parser.add_argument("--radar-end", action="store_true",
                        help="feed the RAW radar points to the head instead of "
                             "projecting them: the CNN input stays 5 channels "
                             "and a fixed-size aggregate of every radar return "
                             "of the keyframe is concatenated to the dense "
                             "layer's input vector.  Mutually exclusive with "
                             "--radar (new runs only)")
    parser.add_argument("--radar-empty", action="store_true",
                        help="ablation of --radar: build the SAME 7-channel "
                             "radar run (same architecture, same radar "
                             "normalisation constants) but feed the two radar "
                             "channels NOTHING -- the values a keyframe with "
                             "zero radar returns produces, i.e. raw 0, with "
                             "the radar files never read.  If this scores like "
                             "--radar, the gain came from the 2 extra channels; "
                             "if it scores like lidar-only, it came from radar "
                             "information.  Mutually exclusive with --radar and "
                             "--radar-end (new runs only)")
    parser.add_argument("--radar-shuffle", action="store_true",
                        help="ablation of --radar: read the radar files and "
                             "build the SAME 7-channel run, but feed every "
                             "keyframe the radar returns of a FAR-APART "
                             "keyframe (deterministic global permutation of "
                             "the radar index).  Radar statistics are kept, "
                             "spatial correspondence destroyed: if this "
                             "scores like --radar the network never used "
                             "radar content; if like --radar-empty, the gain "
                             "is real information.  Requires --radar")
    parser.add_argument("--radar-motion", action="store_true",
                        help="radar VELOCITY warp of the motion-guided attention "
                             "branch (the successor of --radar): the dataset emits "
                             "a (3, H, W) plane per keyframe holding, at every "
                             "radar pixel, the azimuth/row offset the SAME target "
                             "had in the pre-frame divided by the grid size, plus a "
                             "valid mask; the network resamples its pre-frame "
                             "features by those offsets, scaled by a gate that "
                             "starts at ZERO, so training begins at exactly the "
                             "lidar-only function and only moves where velocity "
                             "pays.  Implies `sensor.use_radar: true` (the radar "
                             "records are what the plane is built from), so the "
                             "input stack keeps the radar channels -- the model "
                             "reads only range+xyz and ignores the rest.  Mutually "
                             "exclusive with --radar-end, whose fusion path is gone")
    parser.add_argument("--radar-presence", action="store_true",
                        help="W2 radar-presence NOISE PRIOR (model side): a "
                             "zero-initialized 1x1 conv maps the motion plane's "
                             "radar-valid channel, max-pooled over 9 px, onto a "
                             "per-class LOGIT BIAS added to the classifier's scores, "
                             "so a scatterer nudges its whole blob toward the classes "
                             "radar says are objects.  Weight AND bias start at zero, "
                             "so step 0 is exactly the un-biased function and a "
                             "radar-free checkpoint warm-starts unchanged.  Needs the "
                             "same dataset plumbing as --radar-motion (the plane is "
                             "the bias's only input) but is its own arm: "
                             "`radar_presence: true` lands in arch_cfg.yaml and the "
                             "warp stays the separate --radar-motion flag.  Refused "
                             "with --radar-end, which emits no plane to pool")
    parser.add_argument("--scenes", action="append", default=None,
                        help="explicit train/valid scene name (a pilot); "
                             "repeatable; defaults to every scene that has "
                             "sidecars")
    parser.add_argument("--temporal", choices=("keyframe", "sweep"), default=None,
                        help="pre-frame source of the temporal branch: "
                             "`keyframe` (default, the previous 2 Hz keyframe, "
                             "~0.5 s back) or `sweep` (the nearest raw LIDAR_TOP "
                             "sweep strictly before the keyframe, ~50 ms back on "
                             "v1.0-trainval, which is what the paper's ~10 Hz "
                             "pairing corresponds to here)")
    parser.add_argument("--temporal-none", action="store_true",
                        help="ablation (paper Table III): feed the CURRENT scan as "
                             "its own pre-frame, so the temporal branch trains but "
                             "learns nothing new and its contribution is "
                             "measurable.  Overrides --temporal.")
    parser.add_argument("--ego-comp", action="store_true",
                        help="rigidly map the temporal pre-frame into the CURRENT "
                             "keyframe's ego frame before projection (nuScenes "
                             "ego_pose.json).  OFF by default and usually wrong "
                             "for nuScenes: the .pcd.bin keyframes are already in "
                             "a shared global frame, so mapping the pre-frame by "
                             "the ego pose delta (median 2.6 m / 1.3 deg over 116 "
                             "consecutive keyframe pairs) moves static structure "
                             "from 0.42 m raw to 1.03 m compensated -- raw wins "
                             "107 of 116 pairs, and 24 of 24 on a static-only "
                             "probe (0.93 m raw vs 2.42 m compensated).  Turn it "
                             "on only for a dataset whose scans really are "
                             "ego-local (e.g. an on-device export)")
    parser.add_argument("--no-ego-comp", action="store_true",
                        help="write `ego_compensate_pre_frame: false` explicitly "
                             "(that is already the parser default on nuScenes).  "
                             "Mutually exclusive with --ego-comp")
    parser.add_argument("--lidar-merge", action="store_true",
                        help="MAN-TruckScenes only: `files.lidar_merge: true`, i.e. "
                             "append the five NON-reference lidars of the same "
                             "keyframe (LIDAR_TOP_LEFT/RIGHT, LEFT, RIGHT, REAR) "
                             "to the reference cloud, each mapped into the "
                             "reference sensor's frame, closing the ~60 deg blind "
                             "sector behind the truck.  A merged keyframe is ~260k "
                             "points, so this flag also raises "
                             "`dataset.max_points` from 40000 to "
                             f"{LIDAR_MERGE_MAX_POINTS} -- without that the parser "
                             "raises ValueError on the first frame")
    parser.add_argument("--radar-dilate", type=int, metavar="AZPX", default=0,
                        help="MAN-TruckScenes only: smear every radar return over "
                             "its beam footprint -- AZPX pixels of azimuth with an "
                             "elliptical kernel (azimuth WRAPS, rows clamp), each "
                             "dilated cell filled with the mean of the hit values "
                             "around it.  Needs a radar-image run (--radar).  The "
                             "elevation radius is derived as "
                             "AZPX // radar_image.DEFAULT_DILATE_ROW_DIV because "
                             "the 64-row grid samples elevation far coarser than "
                             "the ~0.19 deg azimuth columns.  0 = off; the previews "
                             "used --radar-dilate 19 (=> rows 3)")
    parser.add_argument("--mini-chunk", type=int, default=0,
                        help="mini-epoch mode: cut the train split into fixed "
                             "N-keyframe chunks and make each chunk ONE epoch "
                             "(deterministic, cyclic wrap; trainer reads "
                             "files.epoch_chunk_size).  0 = off")
    parser.add_argument("--mini-valid", type=int, default=0,
                        help="mini-epoch mode: validate on the FIXED first M "
                             "val keyframes every (mini-)epoch so progress "
                             "graphs compare apples to apples (trainer reads "
                             "files.epoch_valid_size).  0 = off")
    parser.add_argument("--data-cfg", default=None,
                        help="tracked labels config to copy; defaults to the "
                             "--dataset family's own config")
    parser.add_argument("--arch-cfg", default=os.path.join(
        REPO, "networks", "fourdenoisenet.yml"))
    args = parser.parse_args(argv)
    if args.radar and args.radar_end:
        print("ERROR: --radar and --radar-end are mutually exclusive: the first "
              "appends 2 channels to the CNN input, the second keeps the input "
              "at 5 channels and widens the dense layer instead", file=sys.stderr)
        return 2
    if args.radar_empty and (args.radar or args.radar_end):
        print("ERROR: --radar-empty is mutually exclusive with --radar and "
              "--radar-end: it IS the --radar run with the radar channels "
              "zero-filled, so one run cannot be both the ablation and the "
              "real thing", file=sys.stderr)
        return 2
    if args.radar_shuffle and not args.radar:
        print("ERROR: --radar-shuffle requires --radar (it mispairs real "
              "radar reads; with no radar reads there is nothing to "
              "permute)", file=sys.stderr)
        return 2
    if args.radar_shuffle and (args.radar_empty or args.radar_end):
        print("ERROR: --radar-shuffle is mutually exclusive with "
              "--radar-empty and --radar-end", file=sys.stderr)
        return 2
    # `--radar-motion` implies `use_radar: true` because the offsets come from the
    # radar records' positions and Doppler velocities; `--radar-end` is refused
    # because the model no longer has the end-vector fusion at all, so a run with
    # both would emit a vector nobody reads.
    if args.radar_motion and args.radar_end:
        print("ERROR: --radar-motion and --radar-end are mutually exclusive: the "
              "radar end-vector fusion was removed from the network, so "
              "--radar-end would only add an ignored batch field",
              file=sys.stderr)
        return 2
    if args.radar_motion and args.radar_empty:
        print("note: --radar-motion with --radar-empty emits an ALL-ZERO motion "
              "plane, i.e. the warp stays identity -- that is the control run "
              "showing the injection costs nothing when radar has no data")

    # The bias pools the motion plane's valid channel, so it needs that plane.
    # `--radar-presence` enables the same DATASET plumbing as --radar-motion (see
    # `motion_on` below) while staying its own MODEL-side arm.  --radar-end is
    # refused for the same reason --radar-motion refuses it: no plane exists.
    if args.radar_presence and args.radar_end:
        print("ERROR: --radar-presence and --radar-end are mutually exclusive: the "
              "bias pools the (3, H, W) motion plane, which --radar-end does not "
              "emit", file=sys.stderr)
        return 2
    if args.radar_presence and args.radar_empty:
        print("note: --radar-presence with --radar-empty pools an ALL-ZERO valid "
              "map, so the bias adds a constant -- that is the control run showing "
              "the prior costs nothing when radar has no data")

    # Both new features are TruckScenes-specific, and both would be SILENT on
    # nuScenes -- a key nothing reads trains a normal run and still looks like an
    # ablation, which is the failure mode this script exists to prevent.
    if args.lidar_merge and args.dataset != "mantruckscenes":
        print("ERROR: --lidar-merge is a TruckScenes feature (six roof lidars); "
              "--dataset {} has one lidar, so files.lidar_merge would be dead "
              "config".format(args.dataset), file=sys.stderr)
        return 2
    if args.radar_dilate < 0:
        print("ERROR: --radar-dilate takes a non-negative azimuth radius in "
              "pixels (0 = dilation off)", file=sys.stderr)
        return 2
    if args.radar_dilate and args.dataset != "mantruckscenes":
        print("ERROR: --radar-dilate is read by the TruckScenes parser only",
              file=sys.stderr)
        return 2
    if args.radar_dilate and not (args.radar or args.radar_empty
                                  or args.radar_motion or args.radar_presence):
        print("ERROR: --radar-dilate dilates radar IMAGE channels, so it needs "
              "--radar (or --radar-empty / --radar-motion / --radar-presence, "
              "which enable the same channels): --radar-end has no raster to dilate",
              file=sys.stderr)
        return 2

    if args.mini_chunk < 0 or args.mini_valid < 0:
        print("ERROR: --mini-chunk/--mini-valid take a non-negative integer "
              "(0 = mini-epoch mode off)", file=sys.stderr)
        return 2

    try:
        import yaml
    except ImportError:
        print("ERROR: pyyaml is required", file=sys.stderr)
        return 2

    profile = DATASET_PROFILES[args.dataset]
    if args.data_cfg is None:
        args.data_cfg = profile["labels_cfg"]
    if args.version is None:
        args.version = profile["version"]
    cfg = yaml.safe_load(open(args.data_cfg))
    arch = yaml.safe_load(open(args.arch_cfg))
    # `dataset` in run.json is what tells a later session which family a run
    # dir belongs to; pipeline.sh --resume reads it back.
    summary = {"dataset": args.dataset}
    # True when any radar flag is set, including the ablations: `radar_empty`
    # and `radar_shuffle` build the same rig as `--radar` and only change what
    # is READ, so they must get the same channel list and constants.
    radar_on = bool(args.radar or args.radar_end or args.radar_empty
                    or args.radar_shuffle or args.radar_motion
                    or args.radar_presence)
    # DATASET-side switch that makes the (3, H, W) plane exist.  Both consumers
    # read it -- the velocity warp (--radar-motion) and the presence bias
    # (--radar-presence, whose input is the plane's valid channel) -- so either
    # flag turns it on; which MODEL-side module consumes it is decided by the
    # arch keys written before the yaml dump.
    motion_on = bool(args.radar_motion or args.radar_presence)
    # A family whose tracked networks/fourdenoisenet.yml describes the OTHER
    # family's grid must be re-pointed before anything reads dataset.sensor.
    if profile["sensor"]:
        for key, value in profile["sensor"].items():
            arch["dataset"]["sensor"][key] = (dict(value) if isinstance(value, dict)
                                              else list(value) if isinstance(value, list)
                                              else value)
    # The radar channel NAMES must be the ones the loader indexes.  A name
    # that is not in the metadata bucket is skipped by
    # dataset/mantruckscenes/parser.py::_build_radar_index, so a typo here
    # does NOT raise -- it indexes 0 keyframes and the run trains with
    # all-zero radar channels while looking like a --radar run.  The
    # metadata module is the single source of truth, so read it back.
    #
    # This runs for any family whose profile names a channel module, not only
    # for the one whose geometry needs rewriting: nuScenes has `sensor: None`
    # (the tracked arch config is already the right grid) yet its tracked
    # `radar_channels` is the single-unit `["RADAR_FRONT"]` list, and an
    # explicit config key always beats the parser's all-five default -- so a
    # nuScenes --radar run built from the tracked config would fuse one unit out
    # of five.  Written only when a radar flag is set, so a lidar-only run keeps
    # the tracked arch config byte-for-byte.  The TruckScenes profile used to be
    # corrected only inside the `sensor` block above; keeping that case here
    # (via `profile["sensor"]`) preserves its historical unconditional rewrite.
    if profile.get("radar_channels_module") and (radar_on or profile["sensor"]):
        sys.path.insert(0, os.path.join(REPO, "networks", "train",
                                        "tasks", "semantic"))
        try:
            names = list(importlib.import_module(
                profile["radar_channels_module"]).RADAR_CHANNELS)
        except (ImportError, AttributeError) as exc:
            names = []
            print("note: cannot import {} to confirm radar channel names "
                  "({}) -- using the profile's list".format(
                      profile["radar_channels_module"], exc))
        if names:
            previous = list(arch["dataset"]["sensor"].get("radar_channels") or [])
            arch["dataset"]["sensor"]["radar_channels"] = names
            if previous != names:
                print("radar_channels corrected to the metadata rig: {}"
                      .format(", ".join(names)))
            summary["radar_channels"] = names
        if profile["sensor"]:
            print("{} grid written into the arch config: {} x{}, fov {}/{}"
                  .format(profile["label"], arch["dataset"]["sensor"]["img_prop"]["width"],
                          arch["dataset"]["sensor"]["img_prop"]["height"],
                          arch["dataset"]["sensor"]["fov_up"],
                          arch["dataset"]["sensor"]["fov_down"]))
    cfg.setdefault("files", {})["snowfall_dir"] = args.snowfall_dir
    cfg["version"] = args.version          # rule 1
    cfg["files"]["version"] = args.version
    # Mini-epoch mode keys live in `files:` like the temporal keys; the trainer
    # reads them (modules/trainer.py::Trainer._mini_train_loader /
    # _mini_valid_loader).  Written only when > 0 so a run built without these
    # flags keeps the tracked config byte-for-byte.
    if args.mini_chunk > 0:
        cfg["files"]["epoch_chunk_size"] = int(args.mini_chunk)
        print("mini-epoch chunks ON: {} keyframes per (mini-)epoch".format(
            args.mini_chunk))
    if args.mini_valid > 0:
        cfg["files"]["epoch_valid_size"] = int(args.mini_valid)
        print("fixed validation subset ON: first {} val keyframes every epoch"
              .format(args.mini_valid))
    # The temporal keys live in `files:` (like `snowfall_dir`) because the parser
    # reads them from files_cfg; write them only when asked, so a run built
    # without these flags keeps exactly what the tracked config says.
    if args.temporal:
        cfg["files"]["temporal_source"] = args.temporal
    if args.temporal_none:
        cfg["files"]["temporal_mode"] = "none"
    if args.temporal_none and args.temporal == "sweep":
        print("note: --temporal-none overrides --temporal sweep (the duplicate "
              "pre-frame makes the sweep lookup irrelevant)")
    if args.ego_comp and args.no_ego_comp:
        print("ERROR: --ego-comp and --no-ego-comp are mutually exclusive",
              file=sys.stderr)
        return 2
    # Written only when a flag names it, so a run built without these flags keeps
    # whatever the tracked config says (the parser defaults to OFF anyway, see
    # dataset/nuscenes/parser.py: nuScenes keyframes are globally aligned).
    if args.ego_comp:
        cfg["files"]["ego_compensate_pre_frame"] = True
    if args.no_ego_comp:
        cfg["files"]["ego_compensate_pre_frame"] = False
    if (args.ego_comp or args.no_ego_comp) and cfg["files"].get("temporal_mode") == "none":
        print("note: ego-compensation is inert while temporal_mode=none -- the "
              "pre-frame IS the current scan")
    if cfg["files"].get("temporal_source") == "sweep" and args.dataset_root:
        # Cheap pre-flight: a nuScenes download without the sweep directory would
        # otherwise only reveal itself inside the first worker.
        chan = cfg["files"].get("lidar_channel", profile["lidar_channel"])
        if not os.path.isdir(os.path.join(args.dataset_root, "sweeps", chan)):
            print("WARNING: {} has no sweeps/{}; temporal_source: sweep falls "
                  "back to the previous keyframe for every frame"
                  .format(args.dataset_root, chan), file=sys.stderr)
    # 360 deg lidar merge.  `files:` because the parser reads it from files_cfg
    # (like the temporal keys), and it moves `dataset.max_points` in the same
    # breath: a merged keyframe is ~260k returns and the parent `__getitem__`
    # rejects anything above `dataset.max_points` -- see LIDAR_MERGE_MAX_POINTS.
    if args.lidar_merge:
        cfg["files"]["lidar_merge"] = True
        before = arch["dataset"].get("max_points")
        if before is not None and int(before) >= LIDAR_MERGE_MAX_POINTS:
            print("note: dataset.max_points already {}, left as is".format(before))
        else:
            arch["dataset"]["max_points"] = LIDAR_MERGE_MAX_POINTS
        summary["lidar_merge"] = True
        summary["max_points"] = arch["dataset"].get("max_points")
        print("lidar merge ON: the five lidars beside {} are appended to every "
              "keyframe ({} points per frame)"
              .format(cfg["files"].get("lidar_channel", profile["lidar_channel"]),
                      arch["dataset"].get("max_points")))
    summary.update({"snowfall_dir": args.snowfall_dir or None,
                    "version": args.version,
                    "dataset_root": args.dataset_root or None,
                    # what the parser will actually see, whatever the tracked
                    # config said and whether the flags were passed or not
                    "temporal_source": cfg["files"].get("temporal_source",
                                                        "keyframe"),
                    "temporal_mode": cfg["files"].get("temporal_mode", "full"),
                    "ego_compensate_pre_frame": cfg["files"].get(
                        "ego_compensate_pre_frame", False)})
    # run.json records the mini-epoch geometry so a later session can tell a
    # chunked run from a full-epoch one at a glance (keys absent = off).
    if args.mini_chunk > 0:
        summary["mini_chunk"] = int(args.mini_chunk)
    if args.mini_valid > 0:
        summary["mini_valid"] = int(args.mini_valid)
    if args.snowfall_dir:
        have = scenes_with_sidecars(args.snowfall_dir)
        if not have:
            print("ERROR: {} holds no complete sidecar pair; refusing to write "
                  "a config that would silently train on plain {}"
                  .format(args.snowfall_dir, profile["label"]), file=sys.stderr)
            return 2
        scenes = sorted(set(have) & set(args.scenes)) if args.scenes \
            else sorted(have)
        if not scenes:
            print("ERROR: none of the requested scenes have sidecars; have {}"
                  .format(sorted(have)[:5]), file=sys.stderr)
            return 2
        cfg["split"] = {"train": scenes, "valid": scenes, "test": []}   # rule 2
        # Counts only: the scene list itself is already in data_cfg.yaml, and
        # run.json gets printed verbatim by `pipeline.sh --list`.
        summary["n_scenes"] = len(scenes)
        summary["keyframes"] = sum(len(have[scene]) for scene in scenes)
        if args.scenes:
            skipped = sorted(set(have) - set(scenes))
            if skipped:
                print("note: {} converted scene(s) not in the pilot: {}"
                      .format(len(skipped), skipped[:5]))
        print("snowfall split: {} scenes, {} keyframes"
              .format(len(scenes), summary["keyframes"]))
        if profile["augmented"]:
            # The tracked networks/fourdenoisenet.yml constants are fitted to
            # the OTHER family's grid, so a snowfall run of this family has to
            # write its own augmented constants too (see DATASET_PROFILES).
            arch["dataset"]["sensor"]["img_means"] = list(profile["augmented"][0])
            arch["dataset"]["sensor"]["img_stds"] = list(profile["augmented"][1])
            print("{} augmented normalization constants written".format(profile["label"]))
        if profile["augmented_content"]:
            cfg["content"] = dict(profile["augmented_content"])
            print("{} augmented noise prior written".format(profile["label"]))
    else:
        print("no --snowfall-dir: plain {} training".format(profile["label"]))
        # The tracked arch/label constants are fitted to the SNOWFALL-AUGMENTED
        # distribution (see the comment block in networks/fourdenoisenet.yml).
        # Unaugmented keyframes are a materially different population -- the
        # simulated flakes are near-range, so they pull the range/x/y/z means
        # down by ~4 m and inflate the intensity std -- so a plain run must not
        # inherit them.  Measured over 120 scene-spread v1.0-trainval keyframes
        # with `files.snowfall_dir: null`, valid pixels only (proj_mask), pooled
        # 3,174,482 pixels: range 13.0386 +/- 13.6139, x 0.4050 +/- 12.2739,
        # y -0.3345 +/- 14.1325, z -0.5594 +/- 2.0918, intensity 20.3402 +/-
        # 19.8437.  With the augmented constants a plain frame normalizes to
        # range mean 0.387 / std 1.232 instead of 0/1.
        #
        # Same argument for the noise prior: with no sidecar, raw 32 never
        # occurs, so `content` must be the void-only pixel prior (noise 0.000351,
        # clean 0.999649).  Leaving the augmented 0.164818 there makes
        # `loss_w = 1/(content + epsilon_w)` hand noise 6.03 instead of 741.7,
        # i.e. the rare real-noise class is under-weighted ~120x.
        #
        # The per-family values live in DATASET_PROFILES['plain']; for nuScenes
        # they are the numbers above, unchanged.
        plain_means, plain_stds, plain_content = profile["plain"]
        arch["dataset"]["sensor"]["img_means"] = list(plain_means)
        arch["dataset"]["sensor"]["img_stds"] = list(plain_stds)
        cfg["content"] = dict(plain_content)
        print("plain run: unaugmented normalization constants and {} prior written"
              .format("void-only noise" if args.dataset == "nuscenes"
                      else "no-snow (empty noise slot)"))
        if not (cfg.get("split") or {}).get("train"):
            # TruckScenes keeps its split lists EMPTY and points at `split_file`:
            # 598 scene names do not belong in a labels config every run copies.
            # A plain run must therefore resolve the split here, or the parser
            # would train on zero scenes.
            path = cfg.get("split_file") or cfg["files"].get("split_file")
            if not path:
                print("ERROR: {} has no split and no split_file; pass "
                      "--snowfall-dir or a config that carries scenes"
                      .format(args.data_cfg), file=sys.stderr)
                return 2
            if not os.path.isabs(path):
                path = os.path.join(REPO, path)
            with open(path) as handle:
                listing = json.load(handle)
            train = sorted(listing.get("train") or [])
            valid = sorted(listing.get("valid") or [])
            if args.scenes:
                want = set(args.scenes)
                train = [s for s in train if s in want]
                valid = [s for s in valid if s in want]
            if not train:
                print("ERROR: {} yields no train scene{}"
                      .format(path, "" if not args.scenes else
                              " among " + ", ".join(sorted(args.scenes)[:5])),
                      file=sys.stderr)
                return 2
            cfg["split"] = {"train": train, "valid": valid, "test": []}
            summary["n_scenes"] = len(set(train) | set(valid))
            print("split from {}: {} train, {} valid scene(s)"
                  .format(os.path.basename(path), len(train), len(valid)))

    if args.epochs is not None:
        arch["train"]["max_epochs"] = int(args.epochs)
    if args.workers is not None:
        arch["train"]["workers"] = int(args.workers)
    # `use_radar` means "radar data participates" in BOTH modes; `radar_mode`
    # says where.  --radar -> "image" (2 appended channels, means/stds extended);
    # --radar-end -> "end" (input stays 5 channels, `radar_end_dim` extra dense
    # features).  The parser and FourDenoiseNet.NN read these two keys, so the
    # generated arch_cfg.yaml is what makes the two runs differ.
    # `radar_empty` is the --radar run minus the radar DATA: the architecture,
    # the channel count and the normalisation constants are those of --radar, so
    # run.json records it next to `use_radar`/`radar_mode` and a comparison of
    # the three runs (lidar-only / radar / radar-empty) attributes the difference
    # to radar information rather than to the extra channels.
    summary["use_radar"] = bool(args.radar or args.radar_end or args.radar_empty
                                or args.radar_motion or args.radar_presence)
    summary["radar_mode"] = ("end" if args.radar_end
                             else "image" if (args.radar or args.radar_empty
                                              or args.radar_motion
                                              or args.radar_presence)
                             else None)
    summary["radar_empty"] = bool(args.radar_empty)
    summary["radar_shuffle"] = bool(args.radar_shuffle)
    # Recorded next to the others so `pipeline.sh --resume` and `tools/compare_runs.py`
    # can tell a velocity-warp run from a channel-fusion run at a glance.
    summary["radar_motion"] = bool(args.radar_motion)
    # The W2 bias arm.  Kept separate from `radar_motion`: a --radar-presence run
    # also emits the plane (the bias reads it) without being a warp run.
    summary["radar_presence"] = bool(args.radar_presence)
    summary["radar_wide"] = bool(profile.get("radar_wide", False)) \
        and bool(args.radar or args.radar_empty or args.radar_motion
                 or args.radar_presence)
    sensor = arch["dataset"]["sensor"]
    if args.radar or args.radar_empty or motion_on:
        sensor["use_radar"] = True
        # The radar pair is APPENDED, never inserted: index 4 must stay the lidar
        # intensity, and --radar-empty takes THIS branch on purpose because the
        # ablation is only meaningful if its radar channels are normalised the
        # SAME way as a real radar run: with `radar_norm` the parser writes the
        # occupancy background constant into every cell, otherwise the channels
        # land on normalize(0) = (0 - mean)/std of the constants below instead of
        # whatever a lidar-only run would have used.
        # Do not recompute stats here; they live in DATASET_PROFILES (nuScenes:
        # rcs 0.0442 +/- 0.8169, radial velocity -0.0002 +/- 0.1073 over
        # 65,536,000 cells of which 338,467 (0.516%) are occupied, measured on
        # real returns of all five radar units over the SAME full image the
        # parser normalises, empty cells included, pooled over 2000 scene-spread
        # v1.0-trainval keyframes -- see the profile comment above).
        radar_means, radar_stds = (profile["radar_aug"] if args.snowfall_dir
                                   else profile["radar_plain"])
        radar_means, radar_stds = list(radar_means), list(radar_stds)
        # Occupancy normalisation, image mode only: the parser scales the radar
        # channels on the merge's occupancy mask, so their own constants become
        # the identity pair and the uniform pass of the whole stack cannot
        # rescale them behind the parser's back.  `--radar-empty` gets the block
        # too: its channels must carry the SAME empty-cell constant as a real
        # radar run, not the full-image normalize(0).
        radar_norm = profile.get("radar_norm")
        if radar_norm is not None and not args.radar_end:
            sensor["radar_norm"] = dict(radar_norm)
            radar_means = [0.0] * len(radar_means)
            radar_stds = [1.0] * len(radar_stds)
        wide = bool(profile.get("radar_wide", False))
        if wide:
            sensor["radar_beam_fill"] = True
            sensor["radar_preframe"] = True
            # None entries inherit the velocity constant (index 1 of the pair).
            extra_means, extra_stds = profile["radar_wide_extra"]
            radar_means += [m if m is not None else radar_means[1]
                            for m in extra_means]
            radar_stds += [s if s is not None else radar_stds[1]
                           for s in extra_stds]
        sensor["img_means"] = list(sensor["img_means"]) + radar_means
        sensor["img_stds"] = list(sensor["img_stds"]) + radar_stds
        # Beam-footprint dilation, sensor mode only (`--radar-dilate` is rejected
        # for --radar-end above).  The row radius comes from the divisor the
        # dilating code itself declares, so the config and the kernel cannot
        # drift apart; `resolve_dilate` would derive the same value from az_px.
        if args.radar_dilate:
            row_px = dilate_row_px(args.radar_dilate)
            sensor["radar_dilate_az_px"] = int(args.radar_dilate)
            sensor["radar_dilate_row_px"] = row_px
            summary["radar_dilate"] = {"az_px": int(args.radar_dilate),
                                       "row_px": row_px}
            print("radar dilation ON: elliptical kernel {} x {} px, azimuth "
                  "wraps, dilated cells filled with the mean of the hit values"
                  .format(args.radar_dilate, row_px))
        channels = "{}-channel".format(len(sensor["img_means"]))
        if args.radar_shuffle:
            sensor["radar_shuffle"] = True
            print("radar-shuffle ON: real radar reads, every keyframe "
                  "consumes the radar of a far-apart keyframe (same "
                  "statistics, zero spatial correspondence)")
        if args.radar_empty:
            # `radar_mode` is written explicitly (not left to the parser's
            # default) so arch_cfg.yaml says in words that this is the
            # radar-image architecture with empty radar channels.
            sensor["radar_mode"] = "image"
            sensor["radar_empty"] = True
            print("radar-empty ON: {} input, radar channels zero-filled"
                  .format(channels if wide else "7-channel"))
            if "radar_norm" in sensor:
                print("radar-empty ON: zero-filled cells carry the occupancy "
                      "background constant of a real radar run")
        elif wide:
            print("radar fusion ON: {} input (rcs raw, beam-filled velocity, "
                  "radar_valid, velocity_prev, radar_valid_prev appended)"
                  .format(channels))
        else:
            print("radar fusion ON: 7-channel input (rcs, radial velocity "
                  "appended)")
        if motion_on:
            # Written LAST so it survives whichever branch ran above.  The parser
            # needs `use_radar` (it reads the radar records through the same index
            # the channels use); `radar_mode` stays whatever the branch chose, since
            # the plane rides the batch as its own field and never depends on the
            # channel layout.  The model ignores every radar CHANNEL, so an
            # --radar-motion run warm-starts from a radar-empty checkpoint.
            sensor["radar_motion"] = True
            if args.radar_motion:
                print("radar-motion ON: (3, H, W) pre-frame offset plane emitted per "
                      "keyframe; MGA warp gate starts at 0, so step 0 == the "
                      "lidar-only function")
            if args.radar_presence:
                print("radar-presence ON: the plane's valid channel feeds the "
                      "zero-initialized logit bias, so step 0 == the un-biased "
                      "function")
        if "radar_norm" in sensor and not args.radar_empty:
            print("radar occupancy normalisation ON: hits scaled by the "
                  "occupied moments {} +/- {}, {} +/- {}, clipped to +/-{}; "
                  "radar constants set to (0.0, 1.0)".format(
                      sensor["radar_norm"]["means"][0],
                      sensor["radar_norm"]["stds"][0],
                      sensor["radar_norm"]["means"][1],
                      sensor["radar_norm"]["stds"][1],
                      sensor["radar_norm"]["clip"]))
    if args.radar_end:
        try:
            sys.path.insert(0, os.path.join(REPO, "networks", "train",
                                            "tasks", "semantic"))
        except OSError:
            pass
        # The width must come from the module that BUILDS the vector, so a
        # feature added there cannot leave the head with the wrong width.
        # DATASET_PROFILES lists the candidates in priority order: the family's
        # own module first, then the shared builder it reuses.
        dim = None
        for module_name in profile["radar_dim_modules"]:
            try:
                module = importlib.import_module(module_name)
            except ImportError as exc:
                print("ERROR: cannot import {} to size the dense radar "
                      "vector: {}".format(module_name, exc), file=sys.stderr)
                return 2
            if getattr(module, "RADAR_END_DIM", None) is not None:
                dim = int(module.RADAR_END_DIM)
                break
        if dim is None:
            print("ERROR: none of {} defines RADAR_END_DIM"
                  .format(", ".join(profile["radar_dim_modules"])),
                  file=sys.stderr)
            return 2
        sensor["use_radar"] = True
        sensor["radar_mode"] = "end"
        sensor["radar_end_dim"] = dim
        print("radar end-fusion ON: dense input +{} features from raw radar "
              "points".format(dim))

    # W2 model-side arm.  `radar_presence` is a TOP-LEVEL arch key because
    # `modules/FourDenoiseNet.NN` gets the whole ARCH dict as `params`
    # (train.py: `params = NN(nclasses, ARCH)`) and builds the bias only when
    # `params.get("radar_presence")` is set.  Beside it, `radar_motion` records
    # whether this run is the BIAS-ONLY arm (false, the documented W2 run) or was
    # combined with the separate --radar-motion flag (true).  `radar_warp` is the
    # switch for the warp itself: --radar-presence runs still receive the dataset
    # motion plane, so the bias-only arm must set `radar_warp: false` or the warp
    # would silently activate beside the bias.  --radar-motion writes
    # `radar_warp: true` explicitly; a run with neither flag writes no key, so
    # `NN`'s default-true path keeps every pre-existing checkpoint unchanged.
    # The dataset-side `radar_motion: true` in data_cfg.yaml records that the plane the
    # bias pools actually exists; the key the parser reads is
    # `arch.dataset.sensor.radar_motion`, written above whenever a plane consumer
    # is active.
    if args.radar_motion:
        arch["radar_warp"] = True
    if args.radar_presence:
        cfg["radar_motion"] = True
        arch["radar_presence"] = True
        arch["radar_motion"] = bool(args.radar_motion)
        if not args.radar_motion:
            arch["radar_warp"] = False

    os.makedirs(args.run, exist_ok=True)
    for name, payload in (("data_cfg.yaml", cfg), ("arch_cfg.yaml", arch)):
        with open(os.path.join(args.run, name), "w") as handle:
            yaml.safe_dump(payload, handle)
        print("wrote", os.path.join(args.run, name))
    # run.json is what makes `pipeline.sh --resume` possible: it records the
    # dataset root and epoch budget the run was created with, which is what a
    # later session cannot reconstruct.
    summary["epochs"] = arch["train"].get("max_epochs")
    with open(os.path.join(args.run, "run.json"), "w") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
