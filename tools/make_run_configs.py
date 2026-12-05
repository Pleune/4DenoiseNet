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

Usage (normally via tools/pipeline.sh)::

    python3 tools/make_run_configs.py --run <dir> --snowfall-dir <dir> \
        --version v1.0-trainval --epochs 10 --workers 4
"""

import argparse
import glob
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "tools"))

import snowfall_sidecar  # noqa: E402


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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True,
                        help="directory to write the configs into")
    parser.add_argument("--snowfall-dir", default=None,
                        help="sidecar tree; omit for plain nuScenes training")
    parser.add_argument("--version", default="v1.0-trainval")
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
    parser.add_argument("--data-cfg", default=os.path.join(
        REPO, "config", "labels", "nuscenes-lidarseg.yaml"))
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

    try:
        import yaml
    except ImportError:
        print("ERROR: pyyaml is required", file=sys.stderr)
        return 2

    cfg = yaml.safe_load(open(args.data_cfg))
    arch = yaml.safe_load(open(args.arch_cfg))
    cfg.setdefault("files", {})["snowfall_dir"] = args.snowfall_dir
    cfg["version"] = args.version          # rule 1
    cfg["files"]["version"] = args.version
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
        chan = cfg["files"].get("lidar_channel", "LIDAR_TOP")
        if not os.path.isdir(os.path.join(args.dataset_root, "sweeps", chan)):
            print("WARNING: {} has no sweeps/{}; temporal_source: sweep falls "
                  "back to the previous keyframe for every frame"
                  .format(args.dataset_root, chan), file=sys.stderr)
    summary = {"snowfall_dir": args.snowfall_dir or None,
               "version": args.version,
               "dataset_root": args.dataset_root or None,
               # what the parser will actually see, whatever the tracked config
               # said and whether the flags were passed or not
               "temporal_source": cfg["files"].get("temporal_source",
                                                   "keyframe"),
               "temporal_mode": cfg["files"].get("temporal_mode", "full"),
               "ego_compensate_pre_frame": cfg["files"].get(
                   "ego_compensate_pre_frame", False)}
    if args.snowfall_dir:
        have = scenes_with_sidecars(args.snowfall_dir)
        if not have:
            print("ERROR: {} holds no complete sidecar pair; refusing to write "
                  "a config that would silently train on plain nuScenes"
                  .format(args.snowfall_dir), file=sys.stderr)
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
    else:
        print("no --snowfall-dir: plain nuScenes training")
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
        arch["dataset"]["sensor"]["img_means"] = [13.0386, 0.4050, -0.3345,
                                                 -0.5594, 20.3402]
        arch["dataset"]["sensor"]["img_stds"] = [13.6139, 12.2739, 14.1325,
                                                2.0918, 19.8437]
        cfg["content"] = {0: 0.000351, 1: 0.999649, 255: 0.0}
        print("plain run: unaugmented normalization constants and void-only "
              "noise prior written")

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
    summary["use_radar"] = bool(args.radar or args.radar_end or args.radar_empty)
    summary["radar_mode"] = ("end" if args.radar_end
                             else "image" if (args.radar or args.radar_empty)
                             else None)
    summary["radar_empty"] = bool(args.radar_empty)
    sensor = arch["dataset"]["sensor"]
    if args.radar or args.radar_empty:
        sensor["use_radar"] = True
        # Measured on real RADAR_FRONT returns over the SAME full image the
        # parser normalises (empty cells included), pooled over 120 scene-spread
        # v1.0-trainval keyframes: rcs 0.0148 +/- 0.4906, radial velocity
        # 0.0000 +/- 0.0574 over 3,932,160 cells of which 5,626 (0.143%) are
        # occupied.  Documented in the comment block of
        # networks/fourdenoisenet.yml.  APPEND, never insert: index 4 must stay
        # the lidar intensity.
        #
        # --radar-empty takes THIS branch on purpose: the ablation is only
        # meaningful if the radar channels are normalised with the same
        # constants as a real radar run, so it lands on normalize(0) = (0 -
        # 0.0148)/0.4906 = -0.0302 (rcs) and 0.0 (velocity) instead of whatever
        # a lidar-only run would have used.  Do not recompute stats here.
        sensor["img_means"] = list(sensor["img_means"]) + [0.0148, 0.0000]
        sensor["img_stds"] = list(sensor["img_stds"]) + [0.4906, 0.0574]
        if args.radar_empty:
            # `radar_mode` is written explicitly (not left to the parser's
            # default) so arch_cfg.yaml says in words that this is the
            # radar-image architecture with empty radar channels.
            sensor["radar_mode"] = "image"
            sensor["radar_empty"] = True
            print("radar-empty ON: 7-channel input, radar channels zero-filled")
        else:
            print("radar fusion ON: 7-channel input (rcs, radial velocity "
                  "appended)")
    if args.radar_end:
        try:
            sys.path.insert(0, os.path.join(REPO, "networks", "train",
                                            "tasks", "semantic"))
            from dataset.nuscenes import radar as nusc_radar
        except ImportError as exc:
            print("ERROR: cannot import dataset.nuscenes.radar to size the "
                  "dense radar vector: {}".format(exc), file=sys.stderr)
            return 2
        # The width must come from the module that BUILDS the vector, so a
        # feature added there cannot leave the head with the wrong width.
        dim = int(nusc_radar.RADAR_END_DIM)
        sensor["use_radar"] = True
        sensor["radar_mode"] = "end"
        sensor["radar_end_dim"] = dim
        print("radar end-fusion ON: dense input +{} features from raw radar "
              "points".format(dim))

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
