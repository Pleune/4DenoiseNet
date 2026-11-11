#!/usr/bin/env python3
"""Generate a tiny, *synthetic* nuScenes-lidarseg dataset.

Why this exists
---------------
The real nuScenes-lidarseg download is large and slow to obtain.  This script
writes the exact on-disk layout that `dataset/nuscenes/parser.py` expects, so the
whole pipeline (parser -> trainer -> infer -> evaluate_iou) can be smoke-tested
before the real data lands, and in CI afterwards.

It emits:
  <out>/<version>/scene.json            scene token -> name/description
  <out>/<version>/sample.json           sample token -> scene_token, timestamp
  <out>/<version>/sample_data.json      keyframe token -> samples/LIDAR_TOP/<tok>.pcd.bin
  <out>/<version>/lidarseg.json         token -> lidarseg/<version>/<scene>/<tok>_lidarseg.bin
  <out>/<version>/category.json         the 32 fine classes (noise = 0)
  <out>/samples/LIDAR_TOP/<tok>.pcd.bin Nx5 float32 (x, y, z, intensity, ring)
  <out>/lidarseg/<version>/<scene>/<tok>_lidarseg.bin  uint8, one class id per point

Usage
-----
  python tools/make_synthetic_nuscenes.py --out /tmp/nuscenes_synth \
      --version v1.0-mini --scenes 3 --frames 5 --points 6000
"""
import argparse
import json
import os
import sys

import numpy as np

# The 32 official nuScenes-lidarseg fine classes.  Index 0 is the general
# "noise" class (weather artefacts + overlaps); 1..31 are the real categories.
LIDARSEG_CLASSES = [
    "noise", "animal", "human.pedestrian.adult", "human.pedestrian.child",
    "human.pedestrian.construction_worker", "human.pedestrian.personal_mobility",
    "human.pedestrian.police_officer", "human.pedestrian.stroller",
    "human.pedestrian.wheelchair", "movable_object.barrier",
    "movable_object.debris", "movable_object.pushable_pullable",
    "movable_object.trafficcone", "static_object.bicycle_rack",
    "vehicle.bicycle", "vehicle.bus.bendy", "vehicle.bus.rigid", "vehicle.car",
    "vehicle.construction", "vehicle.emergency.ambulance",
    "vehicle.emergency.police", "vehicle.motorcycle", "vehicle.trailer",
    "vehicle.truck", "flat.driveable_surface", "flat.other", "flat.sidewalk",
    "flat.terrain", "static.manmade", "static.other", "static.vegetation",
    "vehicle.ego",
]

# Real nuScenes-lidarseg scene descriptions are SHORT traffic summaries and
# contain NO snow/fog: measured over v1.0-trainval, 0 of 850 scenes mention
# snow/fog/winter, 165 mention rain/wet, 8 mention ice.  The fixture therefore
# offers rain (a weather bucket that actually exists) and "clear"; the snow
# bucket is reachable only by counting a synthetic-only scene, and no test may
# depend on real-data snow.
WEATHER_DESCRIPTIONS = [
    "Intersection, rain, wet road surface",
    "Parking lot, barrier, exit parking lot",
    "Construction site, light rain, wet roads",
    "clear night scene, peds crossing",
]

# Synthetic-only marker used by tests that must exercise the snow code path
# (the real dataset cannot).  Deliberately not in WEATHER_DESCRIPTIONS.
SYNTHETIC_SNOW_DESCRIPTION = "snowy scene with snow falling on the road"


def make_scan(n_points, rng, noise_fraction=0.05):
    """Return (points Nx5 float32, labels N uint8).

    Points follow the HDL-32E geometry (32 beams, +10.67..-30.67 deg); labels
    are mostly `clean` (1 = animal) with a controllable `noise` (0) fraction.
    """
    n_beams = 32
    elev = np.deg2rad(np.linspace(10.67, -30.67, n_beams))
    # Real nuScenes scans are BEAM-INTERLEAVED: the stored ring column satisfies
    # `ring == i % 32` (verified on 50/50 probed scans, 1085 points per ring).
    # An earlier fixture used `repeat(arange(32), per_beam)`, i.e. an already
    # ring-SORTED scan -- which is exactly why the file-order/ring-order bug in
    # the sidecar writer stayed invisible to the whole test suite.  Interleaving
    # here keeps the fixture representative, so ordering mistakes are caught.
    beam_idx = np.arange(n_points) % n_beams
    elev_pt = elev[beam_idx]
    az = rng.uniform(-np.pi, np.pi, size=n_points)
    rng_r = rng.uniform(2.0, 80.0, size=n_points)
    x = rng_r * np.cos(elev_pt) * np.cos(az)
    y = rng_r * np.cos(elev_pt) * np.sin(az)
    z = rng_r * np.sin(elev_pt) + 1.8  # ~lidar height
    intensity = rng.uniform(0.0, 1.0, size=n_points).astype(np.float32)
    ring = beam_idx.astype(np.float32)
    pts = np.stack([x, y, z, intensity, ring], axis=1).astype(np.float32)

    # `noise_fraction` of the points are the lidarseg noise class (0); the rest
    # are "clean" and use a real clean class (driveable_surface == 24), so the
    # fixture exercises the raw-24 -> xentropy-1 mapping rather than raw 1.
    labels = np.full(n_points, 24, dtype=np.uint8)
    n_noise = int(n_points * noise_fraction)
    labels[:n_noise] = 0  # noise
    rng.shuffle(labels)
    return pts, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--scenes", type=int, default=3)
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--points", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise-fraction", type=float, default=0.05,
                    help="fraction of LIDARSEG_CLASSES[0] ('noise') points")
    ap.add_argument("--synthetic-snow-scene", type=int, default=None,
                    metavar="N",
                    help="set scene index N's description to the synthetic-only "
                         "snow string.  Real nuScenes-lidarseg contains no snow "
                         "scene, so the snow code path is only reachable in a "
                         "test that opts in here.")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    root = os.path.abspath(os.path.expanduser(args.out))
    ver_dir = os.path.join(root, args.version)
    scan_dir = os.path.join(root, "samples", "LIDAR_TOP")
    os.makedirs(ver_dir, exist_ok=True)
    os.makedirs(scan_dir, exist_ok=True)

    scenes, samples, sample_data, lidarseg = [], [], [], []
    counter = 0

    for si in range(args.scenes):
        scene_token = "scene%04d" % si
        scene_name = "scene-%04d" % (si + 1)
        desc = WEATHER_DESCRIPTIONS[si % len(WEATHER_DESCRIPTIONS)]
        if args.synthetic_snow_scene is not None and si == args.synthetic_snow_scene:
            desc = SYNTHETIC_SNOW_DESCRIPTION
        scenes.append({"token": scene_token, "name": scene_name, "description": desc})
        os.makedirs(os.path.join(root, "lidarseg", args.version), exist_ok=True)

        for fi in range(args.frames):
            counter += 1
            sample_token = "sample%08d" % counter
            sd_token = "sd%08d" % counter
            ts = 1532400000000000 + counter * 500000  # 2 Hz keyframes

            pts, labels = make_scan(args.points, rng,
                                    noise_fraction=args.noise_fraction)
            # REAL nuScenes names scans after <log>__LIDAR_TOP__<timestamp> (the
            # stem is NOT the token) and stores labels FLAT keyed by the
            # sample_data token.  The fixture must mimic that, otherwise it
            # cannot catch the bug where Layout reconstructed
            # 'samples/LIDAR_TOP/<token>.pcd.bin' + per-scene label dirs (which
            # silently made evaluate_iou find nothing on real data).
            log_stem = "n%03d-2018-07-18-11-07-57+0800__LIDAR_TOP__%d" % (
                si, ts)
            scan_rel = os.path.join("samples", "LIDAR_TOP", log_stem + ".pcd.bin")
            pts.tofile(os.path.join(root, scan_rel))

            label_rel = os.path.join("lidarseg", args.version,
                                     sd_token + "_lidarseg.bin")
            labels.tofile(os.path.join(root, label_rel))

            samples.append({"token": sample_token, "scene_token": scene_token,
                            "timestamp": ts})
            sample_data.append({"token": sd_token, "sample_token": sample_token,
                                "filename": scan_rel.replace(os.sep, "/"),
                                "is_key_frame": True, "channel": "LIDAR_TOP"})
            lidarseg.append({"sample_data_token": sd_token,
                             "filename": label_rel.replace(os.sep, "/")})

    category = [{"token": "cat%02d" % i, "name": n, "index": i}
                for i, n in enumerate(LIDARSEG_CLASSES)]

    for name, tbl in [("scene", scenes), ("sample", samples),
                      ("sample_data", sample_data), ("lidarseg", lidarseg),
                      ("category", category)]:
        with open(os.path.join(ver_dir, name + ".json"), "w") as f:
            json.dump(tbl, f, indent=1)

    print("Wrote synthetic nuScenes to {}".format(root))
    print("  version {}  scenes {}  keyframes {}".format(
        args.version, len(scenes), len(samples)))
    print("  scenes:", ", ".join("%s (%s)" % (s["name"], s["description"][:24])
                                 for s in scenes))
    return 0


if __name__ == "__main__":
    sys.exit(main())
