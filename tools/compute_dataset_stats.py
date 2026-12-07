#!/usr/bin/env python3
"""Scan real dataset statistics and emit ready-to-paste config values.

Run this against the *real* dataset before training.  It answers the questions
that the synthetic smoke test cannot:

  * how many points does the largest keyframe actually have   -> `max_points`
  * what fraction of points is the `noise` class              -> `content`
  * what fraction of scenes carries each weather bucket       -> how much
    snow-only evaluation you can actually expect
  * what the two RADAR channels (rcs, radial velocity) average over the
    projection the network actually sees  -> `img_means`/`img_stds` slots 5/6,
    i.e. the `radar_aug`/`radar_plain` pair in tools/make_run_configs.py
    (--radar)

Usage
-----
  python tools/compute_dataset_stats.py --dataset /data/nuscenes \
      --data_cfg config/labels/nuscenes-lidarseg.yaml [--split train] [--n 200]

  # radar normalisation constants, all five channels, scene-spread sample:
  python tools/compute_dataset_stats.py --dataset /data/nuscenes \
      --data_cfg config/labels/nuscenes-lidarseg.yaml -s train \
      --n 2000 --radar

It needs numpy + pyyaml only (no torch, no devkit).
"""
import argparse
import json
import os
import sys

import numpy as np
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEMANTIC = os.path.join(REPO, "networks", "train", "tasks", "semantic")


def load_json(path):
    with open(path) as f:
        return json.load(f)


def nusc_meta(dataroot, version, sample_data=None):
    def load(name):
        return load_json(os.path.join(dataroot, version, name + ".json"))

    scenes = load("scene")
    samples = load("sample")
    # `sample_data.json` is 1.3 GB on v1.0-trainval, and `--radar` needs the
    # same table for its own index, so main() parses it once and hands it in.
    sample_data = sample_data if sample_data is not None else load("sample_data")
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


# --------------------------------------------------------------------- radar
# The two radar channels (`rcs`, `radial velocity`) are normalised by the
# parser exactly like lidar intensity: `(proj - mean) / std` over the WHOLE
# projection image, with no occupancy mask.  So the constants must be the mean
# and std of the FULL image, empty cells (0.0) included, or every radar value is
# mis-scaled.  See the profile comment in tools/make_run_configs.py.
def radar_grid(arch_cfg):
    """(H, W, fov_up, fov_down) from the arch config's `dataset.sensor` block."""
    cfg = yaml.safe_load(open(arch_cfg))
    sensor = cfg["dataset"]["sensor"]
    prop = sensor.get("img_prop", {})
    return (int(prop.get("height", 32)), int(prop.get("width", 1024)),
            float(sensor.get("fov_up", 10.67)),
            float(sensor.get("fov_down", -30.67)))


def scene_spread_sample(keyframes, n):
    """Deterministic scene-spread subset: round-robin over scenes, in sorted
    scene order.  No RNG, so re-running reproduces the identical sample, and
    scenes are visited evenly instead of whichever ones happen to come up first
    in token order.
    """
    if n <= 0 or n >= len(keyframes):
        return keyframes
    by_scene = {}
    for k in keyframes:
        by_scene.setdefault(k["scene"], []).append(k)
    scenes = sorted(by_scene)
    cursors = {s: 0 for s in scenes}
    picked = []
    while len(picked) < n:
        drained = True
        for s in scenes:
            if len(picked) >= n:
                break
            bucket = by_scene[s]
            if cursors[s] < len(bucket):
                picked.append(bucket[cursors[s]])
                cursors[s] += 1
                drained = False
        if drained:
            break
    return picked


def measure_radar_stats(dataroot, version, sample_data_tbl, keyframes,
                        channels, lidar_channel, H, W, fov_up, fov_down,
                        use_uniform_radar_rows=False, progress=250):
    """Pool the merged radar projection over `len(keyframes)` keyframes.

    Mirrors `dataset.nuscenes.parser.NuScenesParser._radar_project_merge()`
    exactly: every channel is rasterised on its own, RCS collapses to the
    strongest return per cell, velocity averages the NON-ZERO channels of that
    cell, occupancy is the union.  A keyframe whose radar produced nothing is
    still counted as a full empty image, because that is what the parser hands
    the network -- dropping it would silently inflate both means.

    Returns a dict of pooled statistics; nothing is pasted anywhere by this
    function, main() prints it.
    """
    if SEMANTIC not in sys.path:
        sys.path.insert(0, SEMANTIC)
    from dataset.nuscenes import radar as nusc_radar

    ver = os.path.join(dataroot, version)
    calib_tbl = load_json(os.path.join(ver, "calibrated_sensor.json"))
    pose_tbl = load_json(os.path.join(ver, "ego_pose.json"))
    sensor_tbl = load_json(os.path.join(ver, "sensor.json"))
    calib_by_token = {c["token"]: c for c in calib_tbl}
    pose_by_token = {p["token"]: p for p in pose_tbl}
    channel_by_calib = nusc_radar.channel_by_calibrated_sensor(calib_tbl,
                                                              sensor_tbl)

    wanted = set(channels)
    tokens = {k["sample_token"] for k in keyframes}
    radar_rows, lidar_rows = {}, {}
    for sd in sample_data_tbl:
        tok = sd.get("sample_token")
        if tok not in tokens:
            continue
        ch = nusc_radar.channel_of_record(sd, calib_by_token, channel_by_calib)
        if ch in wanted:
            radar_rows.setdefault((tok, ch), []).append(sd)
        elif ch == lidar_channel and sd.get("is_key_frame"):
            lidar_rows[tok] = sd

    beams = None
    if not use_uniform_radar_rows:
        try:
            from dataset.nuscenes import beams as nusc_beams
            beams = nusc_beams.CalibratedBeams(
                nusc_beams.beam_elevations(root=dataroot,
                                           channel=lidar_channel), H)
        except (OSError, ValueError) as exc:
            print("WARNING: calibrated beams unavailable ({}); radar rows "
                  "fall back to the uniform-angle mapping".format(exc))

    size = H * W
    sums = np.zeros(2, dtype=np.float64)
    sqs = np.zeros(2, dtype=np.float64)
    cells = 0
    occ = np.zeros(2, dtype=np.float64)
    occ_sq = np.zeros(2, dtype=np.float64)
    occ_n = 0
    chan_cells = {c: 0 for c in channels}
    counted = 0
    skipped = 0
    empty = 0
    missing = 0

    for i, k in enumerate(keyframes):
        if progress and i and i % progress == 0:
            print("  radar {}/{} keyframes".format(i, len(keyframes)))
        lidar_sd = lidar_rows.get(k["sample_token"])
        if lidar_sd is None:
            skipped += 1
            continue
        lidar_calib = calib_by_token.get(lidar_sd["calibrated_sensor_token"])
        lidar_pose = pose_by_token.get(lidar_sd["ego_pose_token"])
        if lidar_calib is None or lidar_pose is None:
            skipped += 1
            continue
        imgs = []
        for ch in channels:
            hits = radar_rows.get((k["sample_token"], ch), [])
            if not hits:
                missing += 1
                continue
            sd = ([s for s in hits if s.get("is_key_frame")] or hits)[0]
            path = os.path.join(dataroot, sd["filename"])
            try:
                pts = nusc_radar.read_radar_file(path)
            except (OSError, nusc_radar.RadarFormatError) as exc:
                print("WARNING: radar {}: {}".format(path, exc))
                continue
            if pts.shape[1] == 0:
                continue
            calib = calib_by_token.get(sd["calibrated_sensor_token"])
            pose = pose_by_token.get(sd["ego_pose_token"])
            if calib is None or pose is None:
                continue
            T = nusc_radar.radar_to_lidar_matrix(calib, pose, lidar_calib,
                                                 lidar_pose)
            xyz = nusc_radar.apply_transform(pts[[nusc_radar.COL_X,
                                                 nusc_radar.COL_Y,
                                                 nusc_radar.COL_Z], :].T, T)
            vel = nusc_radar.rotate_vectors(
                np.stack([pts[nusc_radar.COL_VX_COMP, :],
                          pts[nusc_radar.COL_VY_COMP, :],
                          np.zeros(pts.shape[1], dtype=np.float64)], axis=1), T)
            merged = pts.copy()
            merged[[nusc_radar.COL_X, nusc_radar.COL_Y, nusc_radar.COL_Z], :] = xyz.T
            merged[nusc_radar.COL_VX_COMP, :] = vel[:, 0]
            merged[nusc_radar.COL_VY_COMP, :] = vel[:, 1]
            rcs, vel_img, mask = nusc_radar.project_radar(
                merged, H, W, fov_up, fov_down, beam_elevations=beams)
            chan_cells[ch] += int(mask.sum())
            imgs.append((rcs, vel_img, mask))

        if imgs:
            rcs_img = np.maximum.reduce([m[0] for m in imgs])
            stacked = np.stack([m[1] for m in imgs])
            occupied = stacked != 0.0
            counts = occupied.sum(axis=0)
            vel_img = np.where(counts > 0,
                               stacked.sum(axis=0) / np.maximum(counts, 1.0),
                               0.0).astype(np.float32)
            mask = np.maximum.reduce([m[2] for m in imgs])
            if not mask.any():
                empty += 1
        else:
            empty += 1
            rcs_img = np.zeros((H, W), dtype=np.float32)
            vel_img = np.zeros((H, W), dtype=np.float32)
            mask = np.zeros((H, W), dtype=np.float32)

        for j, img in enumerate((rcs_img, vel_img)):
            flat = img.astype(np.float64)
            sums[j] += flat.sum()
            sqs[j] += (flat * flat).sum()
        hit = mask > 0
        if hit.any():
            occ_n += int(hit.sum())
            for j, img in enumerate((rcs_img, vel_img)):
                v = img[hit].astype(np.float64)
                occ[j] += v.sum()
                occ_sq[j] += (v * v).sum()
        cells += size
        counted += 1

    def stats(total, square, n):
        if n <= 0:
            return 0.0, 0.0
        mean = total / n
        var = max(square / n - mean * mean, 0.0)
        return float(mean), float(np.sqrt(var))

    full = [stats(sums[j], sqs[j], cells) for j in range(2)]
    occupied_stats = [stats(occ[j], occ_sq[j], occ_n) for j in range(2)]
    return {
        "keyframes": counted,
        "skipped": skipped,
        "empty": empty,
        "missing_records": missing,
        "cells": cells,
        "grid": (H, W),
        "beams": bool(beams is not None),
        "full_mean": [full[0][0], full[1][0]],
        "full_std": [full[0][1], full[1][1]],
        "occ_mean": [occupied_stats[0][0], occupied_stats[1][0]],
        "occ_std": [occupied_stats[0][1], occupied_stats[1][1]],
        "occupied_cells": occ_n,
        "channel_cells": chan_cells,
        "channels": list(channels),
    }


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
    ap.add_argument("--radar", action="store_true",
                    help="also measure the radar channels (rcs, radial "
                         "velocity) over the merged projection image, which is "
                         "what feeds the radar_aug/radar_plain pair in "
                         "tools/make_run_configs.py")
    ap.add_argument("--radar-channels", default=None,
                    help="comma-separated radar channels; default = all five "
                         "nuScenes units (dataset.nuscenes.radar.RADAR_CHANNELS)")
    ap.add_argument("--arch-cfg", default=os.path.join(REPO, "networks",
                                                       "fourdenoisenet.yml"),
                    help="arch config to read dataset.sensor from for the "
                         "radar grid (H, W, fov); default networks/"
                         "fourdenoisenet.yml")
    ap.add_argument("--use-uniform-radar-rows", action="store_true",
                    help="project radar rows by uniform FOV pitch instead of "
                         "the measured beam ladder (the parser uses the ladder)")
    args = ap.parse_args()

    DATA = yaml.safe_load(open(args.data_cfg))
    files = DATA.get("files", {})
    version = DATA.get("version", "v1.0-trainval")
    feat = int(files.get("scan_feature_dim", 5))
    label_dtype = getattr(np, files.get("label_dtype", "uint8"))
    label_ext = files.get("label_ext", "_lidarseg.bin")

    root = os.path.expanduser(args.dataset)
    # Parse the 1.3 GB sample_data table once; `--radar` indexes the same table.
    sample_data_tbl = load_json(os.path.join(root, version, "sample_data.json"))
    keyframes, desc = nusc_meta(root, version, sample_data=sample_data_tbl)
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
    # Keep the whole split around for `--radar`: sampling scene-spread over the
    # already-randomly-truncated list would visit far fewer scenes than `--n`
    # asks for, and the radar constants would inherit that skew.
    split_keyframes = keyframes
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
    if args.radar:
        if args.radar_channels:
            channels = [c.strip() for c in args.radar_channels.split(",")
                        if c.strip()]
        else:
            if SEMANTIC not in sys.path:
                sys.path.insert(0, SEMANTIC)
            from dataset.nuscenes import radar as nusc_radar
            channels = list(nusc_radar.RADAR_CHANNELS)
        H, W, fov_up, fov_down = radar_grid(args.arch_cfg)
        sample = (split_keyframes if args.n <= 0
                  else scene_spread_sample(split_keyframes, args.n))
        st = measure_radar_stats(root, version, sample_data_tbl, sample, channels,
                                 "LIDAR_TOP", H, W, fov_up, fov_down,
                                 use_uniform_radar_rows=args.use_uniform_radar_rows)
        occ_frac = st["occupied_cells"] / max(st["cells"], 1)
        print("\nRADAR CHANNELS (rcs, radial velocity), merged exactly as "
              "NuScenesParser\n  ._radar_project_merge() merges them, measured over "
              "the FULL {:d}x{:d} projection\n  image with empty cells INCLUDED "
              "(the parser normalises radar without an\n  occupancy mask, so the "
              "full-image numbers are the normalisation constants).".format(H, W))
        print("  channels      : {}".format(", ".join(st["channels"])))
        print("  keyframes     : {:d} (skipped {:d}, no radar returns {:d}, "
              "missing channel records {:d})".format(st["keyframes"],
                                                     st["skipped"], st["empty"],
                                                     st["missing_records"]))
        print("  beam ladder   : {}".format("calibrated" if st["beams"] else "uniform FOV"))
        print("  cells pooled  : {:,}".format(st["cells"]))
        print("  rcs           full-image mean {:9.4f}  std {:9.4f}"
              .format(st["full_mean"][0], st["full_std"][0]))
        print("  velocity      full-image mean {:9.4f}  std {:9.4f}"
              .format(st["full_mean"][1], st["full_std"][1]))
        print("  occupied only ({:.3%} of cells, n={:,}): rcs {:6.2f} +/- {:5.2f}, "
              "velocity {:6.3f} +/- {:5.3f}".format(occ_frac, st["occupied_cells"],
                                                    st["occ_mean"][0], st["occ_std"][0],
                                                    st["occ_mean"][1], st["occ_std"][1]))
        per_kf = max(st["keyframes"], 1)
        print("  occupied cells per keyframe, by channel:")
        for c in st["channels"]:
            print("    {:18s} {:8.1f}".format(c, st["channel_cells"][c] / per_kf))
        print("\npaste into the nuscenes profile of tools/make_run_configs.py:")
        # `radar_aug` and `radar_plain` are the SAME pair: snowfall augmentation
        # synthesises LIDAR points and never rewrites the radar .pcd files, so
        # the radar projection is identical with and without sidecars.
        print('  "radar_aug":   ([{:.4f}, {:.4f}], [{:.4f}, {:.4f}]),'
              .format(st["full_mean"][0], st["full_mean"][1],
                      st["full_std"][0], st["full_std"][1]))
        print('  "radar_plain": ([{:.4f}, {:.4f}], [{:.4f}, {:.4f}]),  # same, see above'
              .format(st["full_mean"][0], st["full_mean"][1],
                      st["full_std"][0], st["full_std"][1]))

    print("\npaste into the arch config:")
    print("  max_points: {}".format(suggested_max_points))
    return 0


if __name__ == "__main__":
    sys.exit(main())
