#!/usr/bin/env python3
"""Scan real dataset statistics and emit ready-to-paste config values.

Run this against the *real* dataset before training.  It answers the questions
that the synthetic smoke test cannot:

  * how many points does the largest keyframe actually have   -> `max_points`
  * what fraction of points is the `noise` class              -> `content`
  * what fraction of scenes carries each weather bucket       -> how much
    snow-only evaluation you can actually expect

Usage
-----
  python tools/compute_dataset_stats.py --dataset /data/nuscenes \
      --data_cfg config/labels/nuscenes-lidarseg.yaml [--split train] [--n 200]

It needs numpy + pyyaml only (no torch, no devkit).
"""
import argparse
import json
import os
import sys

import numpy as np
import yaml


def nusc_meta(dataroot, version):
    def load(name):
        with open(os.path.join(dataroot, version, name + ".json")) as f:
            return json.load(f)

    scenes = load("scene")
    samples = load("sample")
    sample_data = load("sample_data")
    lidarseg = load("lidarseg")

    token2scene = {s["token"]: s["name"] for s in scenes}
    desc = {s["name"]: s.get("description", "") for s in scenes}
    sample_info = {s["token"]: token2scene.get(s["scene_token"], "") for s in samples}
    label_by_sd = {r["sample_data_token"]: r["filename"] for r in lidarseg}

    keyframes = []
    for sd in sample_data:
        if not sd.get("is_key_frame", False):
            continue
        if not sd.get("filename", "").startswith("samples/"):
            continue
        if "/LIDAR_TOP/" not in sd["filename"]:
            continue
        scene = sample_info.get(sd["sample_token"], "")
        if not scene:
            continue
        keyframes.append({
            "scene": scene, "token": sd["token"],
            "scan": os.path.join(dataroot, sd["filename"]),
            "label": os.path.join(dataroot, label_by_sd[sd["token"]]) if sd["token"] in label_by_sd else None,
        })
    return keyframes, desc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", "-d", required=True)
    ap.add_argument("--data_cfg", "-dc", required=True)
    ap.add_argument("--split", "-s", default="train")
    ap.add_argument("--n", type=int, default=200,
                    help="how many keyframes to sample (0 = all; slow)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    DATA = yaml.safe_load(open(args.data_cfg))
    files = DATA.get("files", {})
    version = DATA.get("version", "v1.0-trainval")
    feat = int(files.get("scan_feature_dim", 5))
    label_dtype = getattr(np, files.get("label_dtype", "uint8"))
    label_ext = files.get("label_ext", "_lidarseg.bin")

    keyframes, desc = nusc_meta(os.path.expanduser(args.dataset), version)
    wanted = set(str(s) for s in DATA["split"].get(args.split, []))
    keyframes = [k for k in keyframes if k["scene"] in wanted and k["label"]]
    if not keyframes:
        print("No keyframes found for split {} (version {})".format(args.split, version))
        return 1

    # The download is a tarball set that is often extracted in stages, so a
    # metadata record can exist while its scan/label file does not.  Skip those
    # (loudly) instead of crashing: statistics over the extracted subset are
    # what the user actually has to train on.
    n_meta = len(keyframes)
    missing = [k for k in keyframes
               if not (os.path.isfile(k["scan"]) and
                       k["label"] and os.path.isfile(k["label"]))]
    if missing:
        print("WARNING: {} of {} keyframes are not extracted yet "
              "(still downloading?); using the {} that are on disk."
              .format(len(missing), n_meta, n_meta - len(missing)))
        keyframes = [k for k in keyframes if k not in missing]
    if not keyframes:
        print("Nothing extracted yet for split {}.".format(args.split))
        return 1

    rng = np.random.default_rng(args.seed)
    if args.n and args.n < len(keyframes):
        keyframes = [keyframes[i] for i in rng.choice(len(keyframes), args.n, replace=False)]

    max_pts = 0
    n_noise = 0
    n_total = 0
    noise_by_scene = {}
    for i, k in enumerate(keyframes):
        npts = os.path.getsize(k["scan"]) // (4 * feat)
        max_pts = max(max_pts, npts)
        lab = np.fromfile(k["label"], dtype=label_dtype)
        if lab.shape[0] != npts:
            print("WARNING: {} points vs {} labels ({})".format(
                npts, lab.shape[0], k["label"]))
        c = int(np.count_nonzero(lab == 0))  # raw 0 == 'noise'
        n_noise += c
        n_total += lab.shape[0]
        a, b = noise_by_scene.get(k["scene"], (0, 0))
        noise_by_scene[k["scene"]] = (a + c, b + lab.shape[0])
        if (i + 1) % 50 == 0:
            print("  ... {}/{}".format(i + 1, len(keyframes)))

    kw = DATA.get("weather") or {"snow": ["snow", "snowy"], "rain": ["rain", "rainy", "wet"],
                                 "fog": ["fog", "foggy", "mist"]}
    scene_weather = {}
    for name in wanted:
        d = (desc.get(name, "") or "").lower()
        key = "clear"
        for kk, words in kw.items():
            if any(w in d for w in words):
                key = kk
                break
        scene_weather.setdefault(key, []).append(name)

    noise_ratio = n_noise / max(1, n_total)
    suggested_max_points = int(round(max_pts * 1.1, -3))

    print("\n" + "=" * 72)
    print("dataset      : {}  (version {}, split {})".format(args.dataset, version, args.split))
    print("keyframes    : {} scanned of {} in split ".format(
        len(keyframes), len(wanted) and len(wanted) or "-"))
    print("points       : max {}  (suggested max_points: {})".format(max_pts, suggested_max_points))
    print("noise class  : {:.4f} of all points  (suggested content: {:.4f})".format(
        noise_ratio, max(0.0001, round(noise_ratio, 4))))
    # LOUD because the premise depends on it: raw 0 is the devkit's void/ignore
    # label (~0.05%), NOT adverse-weather noise.  A `content` prior of ~0.97/0.03
    # would therefore be ~50x wrong, and the "noise" class carries no weather
    # signal for the network to learn.
    if noise_ratio < 0.01:
        print("NOTE         : raw 0 is only {:.3f}% of points across {} scenes."
              .format(100 * noise_ratio, len(noise_by_scene)))
        print("               This is the lidarseg void/ignore class, not weather")
        print("               noise -- see the warning printed above.")
    print("scenes by weather:")
    for key in ("snow", "rain", "fog", "clear"):
        scenes = scene_weather.get(key, [])
        if scenes:
            print("  {:6s} {:4d} scenes".format(key, len(scenes)))
    print("=" * 72)
    print("\npaste into the data config:")
    print("  content:")
    print("    0: {:.4f}     # noise".format(max(0.0001, round(noise_ratio, 4))))
    print("    1: {:.4f}     # clean".format(round(1.0 - noise_ratio, 4)))
    print("\npaste into the arch config:")
    print("  max_points: {}".format(suggested_max_points))
    return 0


if __name__ == "__main__":
    sys.exit(main())
