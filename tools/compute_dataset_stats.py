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
            # The snowfall converter names sidecars by SAMPLE TOKEN, which is a
            # different id from this record's own (sample_data) token.
            "sample_token": sd["sample_token"],
            "scan": os.path.join(dataroot, sd["filename"]),
            "label": os.path.join(dataroot, label_by_sd[sd["token"]]) if sd["token"] in label_by_sd else None,
        })
    return keyframes, desc


def snow_stats(snowfall_dir, keyframes, n, seed, snow_raw_id=32):
    """Measure the label mix of the SNOWFALL-AUGMENTED keyframes.

    This is the distribution the network actually trains on once
    ``files.snowfall_dir`` is set, and it is NOT the plain nuScenes mix: the
    simulator REPLACES points with snowflakes, so `clean` shrinks and a whole
    new class appears.  Measuring it is the only honest way to fill `content`
    for the snow task -- an earlier value (0.10) was a placeholder.

    The layout is spelled out here rather than imported so this tool keeps
    working with numpy + pyyaml alone; it is the same
    ``<out>/snowfall/<scene>/<sample_token>.snow.{npz,labels.bin}`` shape that
    ``dataset/nuscenes/sidecar.py:mirror_paths`` builds.

    The sidecars are FOUND rather than derived from `keyframes`: a conversion in
    progress covers only part of the split, and sampling keyframes at random
    would then almost always miss (at 10 % converted, ~1 in 10 hits, so a
    200-keyframe sample sees ~20 files and the estimate is needlessly noisy).
    Scanning the converter's own output measures exactly the files that exist.

    Returns (n_files, counts) where counts is {raw_id: point_count}.
    """
    pairs = []
    for scene in sorted(os.listdir(os.path.join(snowfall_dir, "snowfall"))) \
            if os.path.isdir(os.path.join(snowfall_dir, "snowfall")) else []:
        scene_dir = os.path.join(snowfall_dir, "snowfall", scene)
        if not os.path.isdir(scene_dir):
            continue
        for name in os.listdir(scene_dir):
            if name.endswith(".snow.labels.bin"):
                pairs.append(os.path.join(scene_dir, name))
    if not pairs:
        return 0, {}
    rng = np.random.default_rng(seed)
    if n and n < len(pairs):
        pairs = [pairs[i] for i in rng.choice(len(pairs), n, replace=False)]
    counts = {}
    for p in pairs:
        lab = np.fromfile(p, dtype=np.uint8)
        values, freq = np.unique(lab, return_counts=True)
        for v, f in zip(values, freq):
            counts[int(v)] = counts.get(int(v), 0) + int(f)
    return len(pairs), counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", "-d", required=True)
    ap.add_argument("--data_cfg", "-dc", required=True)
    ap.add_argument("--split", "-s", default="train")
    ap.add_argument("--n", type=int, default=200,
                    help="how many keyframes to sample (0 = all; slow)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--snowfall-dir", "-sd", default=None,
                    help="Also measure the snowfall-AUGMENTED label mix under "
                         "this converter output root (what the network trains "
                         "on once files.snowfall_dir is set).  The sidecars are "
                         "found by scanning the output, so a partially "
                         "converted tree is measured over what exists.")
    ap.add_argument("--all-sidecars", action="store_true",
                    help="With --snowfall-dir, measure EVERY sidecar present "
                         "instead of a sample (slower, exact).")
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

    snow_counts = None
    if args.snowfall_dir:
        n_snow_files, snow_counts = snow_stats(
            os.path.expanduser(args.snowfall_dir), keyframes,
            0 if args.all_sidecars else args.n, args.seed,
            snow_raw_id=int(files.get("snowfall_raw_id", 32)))
        total = sum(snow_counts.values())
        if total:
            print("\nsnowfall-AUGMENTED label mix ({} keyframes sampled of the "
                  "sidecars present):".format(n_snow_files))
            for raw_id in sorted(snow_counts):
                print("  raw {:3d}: {:9d}  {:.4f}".format(
                    raw_id, snow_counts[raw_id], snow_counts[raw_id] / total))
        else:
            print("\nsnowfall dir {} has no sidecars for this split yet"
                  .format(args.snowfall_dir))

    print("=" * 72)
    print("\npaste into the data config:")
    print("  content:")
    print("    0: {:.4f}     # noise".format(max(0.0001, round(noise_ratio, 4))))
    print("    1: {:.4f}     # clean".format(round(1.0 - noise_ratio, 4)))
    if snow_counts:
        total = sum(snow_counts.values())
        # These are the augmented fractions and they SUPERSEDE the plain ones:
        # `content` must describe the data the network trains on, and with
        # snowfall_dir set that data has snow in it.
        #
        # `content` is keyed by a REPRESENTATIVE raw id per xentropy class, and
        # every clean raw id 1..31 collapses to xentropy 1, so the whole clean
        # group must be summed under one key rather than read off raw 1 alone
        # (raw 1 is `barrier`, ~0 % of points -- printing it by itself reported
        # a clean fraction of 0.0000, which is nonsense as a prior).
        learning_map = DATA.get("learning_map", {})
        snow_raw = int(files.get("snowfall_raw_id", 32))
        groups = {}
        for raw_id, c in snow_counts.items():
            x = learning_map.get(raw_id, learning_map.get(str(raw_id)))
            if x is None:
                x = raw_id
            groups[int(x)] = groups.get(int(x), 0) + c
        print("\n  # WITH snowfall_dir set, use the AUGMENTED mix instead:")
        print("  # (measured over {} keyframes; raw {:d} = synthetic snow)"
              .format(n_snow_files, snow_raw))
        for x in sorted(groups):
            rep = DATA.get("learning_map_inv", {}).get(x, x)
            print("  #   {:3d}: {:.6f}   # xentropy {} ({:.4f} of points)"
                  .format(int(rep), groups[x] / total, x, groups[x] / total))
    print("\npaste into the arch config:")
    print("  max_points: {}".format(suggested_max_points))
    return 0


if __name__ == "__main__":
    sys.exit(main())
