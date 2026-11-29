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
                             "with the flag on)")
    parser.add_argument("--scenes", action="append", default=None,
                        help="explicit train/valid scene name (a pilot); "
                             "repeatable; defaults to every scene that has "
                             "sidecars")
    parser.add_argument("--data-cfg", default=os.path.join(
        REPO, "config", "labels", "nuscenes-lidarseg.yaml"))
    parser.add_argument("--arch-cfg", default=os.path.join(
        REPO, "networks", "fourdenoisenet.yml"))
    args = parser.parse_args(argv)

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

    summary = {"snowfall_dir": args.snowfall_dir or None,
               "version": args.version,
               "dataset_root": args.dataset_root or None}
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

    if args.epochs is not None:
        arch["train"]["max_epochs"] = int(args.epochs)
    if args.workers is not None:
        arch["train"]["workers"] = int(args.workers)
    summary["use_radar"] = bool(args.radar)
    if args.radar:
        sensor = arch["dataset"]["sensor"]
        sensor["use_radar"] = True
        # Measured on real RADAR_FRONT keyframes over the SAME full image the
        # parser normalises (empty cells included); documented in the comment
        # block of networks/fourdenoisenet.yml. APPEND, never insert: index 4
        # must stay the lidar intensity.
        sensor["img_means"] = list(sensor["img_means"]) + [0.016, 0.000]
        sensor["img_stds"] = list(sensor["img_stds"]) + [0.509, 0.063]
        print("radar fusion ON: 7-channel input (rcs, radial velocity appended)")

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
