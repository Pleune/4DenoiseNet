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

With `--radar` it additionally emits:
  <out>/<version>/sensor.json           LIDAR_TOP + RADAR_FRONT channels
  <out>/<version>/calibrated_sensor.json  their extrinsics
  <out>/<version>/ego_pose.json         one ego pose per keyframe
  <out>/samples/RADAR_FRONT/<log>__RADAR_FRONT__<ts>.pcd
                                        devkit-format 18-field mixed-type PCD
                                        plus the matching sample_data records

Usage
-----
  python tools/make_synthetic_nuscenes.py --out /tmp/nuscenes_synth \
      --version v1.0-mini --scenes 3 --frames 5 --points 6000
  python tools/make_synthetic_nuscenes.py --out /tmp/nuscenes_radar \
      --version v1.0-mini --scenes 1 --frames 2 --radar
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

# ---- radar fixture schema -------------------------------------------------
# Copied from the devkit's RadarPointCloud so the fixture is byte-compatible
# with a real `samples/RADAR_FRONT/*.pcd`: an ASCII PCD header followed by a
# binary payload of 18 fields with MIXED types.  A plain float32 dump would not
# exercise the decoder's struct/named-dtype path at all, so the fixture would
# pass while the real reader was broken.
RADAR_FIELDS = ("x y z dyn_prop id rcs vx vy vx_comp vy_comp "
               "is_quality_valid ambig_state x_rms y_rms invalid_state "
               "pdh0 vx_rms vy_rms")
RADAR_SIZES = "4 4 4 1 2 4 4 4 4 4 1 1 1 1 1 1 1 1"
RADAR_TYPES = "F F F I I F F F F F I I I I I I I I"
RADAR_COUNT = " ".join(["1"] * 18)


def radar_dtype():
    """The named numpy dtype matching RADAR_SIZES/RADAR_TYPES."""
    return np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("dyn_prop", "i1"),
        ("id", "<i2"), ("rcs", "<f4"), ("vx", "<f4"), ("vy", "<f4"),
        ("vx_comp", "<f4"), ("vy_comp", "<f4"), ("is_quality_valid", "i1"),
        ("ambig_state", "i1"), ("x_rms", "i1"), ("y_rms", "i1"),
        ("invalid_state", "i1"), ("pdh0", "i1"), ("vx_rms", "i1"),
        ("vy_rms", "i1"),
    ])


def make_radar_returns(rng, lidar_points, radar_to_lidar, n_returns=160):
    """Synthetic radar returns for one channel, as the fixture record array.

    Derived from the LIDAR geometry on purpose.  Independent random radar would
    still rasterise, but then no test could tell a correct extrinsic chain from
    a missing one: the radar image would land on lidar cells at roughly the
    chance rate either way.  By sampling lidar surfaces and pushing them back
    through ``inv(radar_to_lidar)``, a correct chain puts the radar overlay
    back on top of the lidar image, and forgetting the transform drops the
    overlap to chance.  That is what `test_radar_pipeline.py` asserts.

    RCS and velocity are assigned per surface type: ground returns are weak and
    near-zero velocity, the stronger clusters are objects, and a few returns
    are movers, so the velocity channel has both signs populated.
    """
    n = n_returns
    rec = np.zeros(n, dtype=radar_dtype())
    pts = np.asarray(lidar_points, dtype=np.float64)[:, :3]
    if pts.shape[0] == 0:
        return rec

    # Sample lidar surfaces, preferring nearer points (radar detection falls
    # off with range) without excluding the far ones entirely.
    rng_r = np.linalg.norm(pts, axis=1)
    weight = 1.0 / (1.0 + rng_r)
    weight = weight / weight.sum()
    idx = rng.choice(pts.shape[0], size=n, replace=True, p=weight)
    lidar_xyz = pts[idx] + rng.normal(0.0, 0.15, (n, 3))

    # lidar -> radar frame, so the parser's radar->lidar transform restores it.
    inv = np.linalg.inv(radar_to_lidar)
    hom = np.hstack([lidar_xyz, np.ones((n, 1))])
    radar_xyz = (inv @ hom.T).T[:, :3]
    rec["x"], rec["y"], rec["z"] = radar_xyz.T
    rec["id"] = np.arange(n, dtype=np.int16)

    # Ground (low in the lidar frame) is weak; elevated returns are objects.
    is_ground = lidar_xyz[:, 2] < -1.0
    rec["rcs"][is_ground] = rng.uniform(-6.0, 6.0, int(is_ground.sum()))
    rec["rcs"][~is_ground] = rng.uniform(12.0, 40.0, int((~is_ground).sum()))

    # Ego-compensated velocity: static surfaces read ~0, a few movers do not.
    rec["vx_comp"] = rng.normal(0.0, 0.15, n)
    rec["vy_comp"] = rng.normal(0.0, 0.15, n)
    movers = rng.random(n) < 0.15
    rec["vx_comp"][movers] = rng.normal(-6.0, 2.0, int(movers.sum()))
    rec["vx"] = rec["vx_comp"]
    rec["vy"] = rec["vy_comp"]
    # `dyn_prop` 7 means "stopped"; the devkit's default filter drops it, so the
    # fixture must contain some, otherwise the filter is never exercised.
    rec["dyn_prop"] = rng.choice(np.arange(8), n).astype(np.int8)
    # `ambig_state` 3 is the only unambiguous Doppler state; sprinkle others in.
    rec["ambig_state"] = rng.choice([0, 1, 2, 3, 3, 3], n).astype(np.int8)
    rec["invalid_state"] = 0
    rec["is_quality_valid"] = 1
    rec["x_rms"] = rng.integers(0, 4, n).astype(np.int8)
    rec["y_rms"] = rng.integers(0, 4, n).astype(np.int8)
    rec["pdh0"] = rng.integers(0, 2, n).astype(np.int8)
    rec["vx_rms"] = rng.integers(0, 4, n).astype(np.int8)
    rec["vy_rms"] = rng.integers(0, 4, n).astype(np.int8)
    return rec


def quat_to_matrix(quaternion):
    """(w, x, y, z) -> 3x3 rotation matrix.

    A SECOND, independent implementation of the devkit formula (the production
    one lives in `dataset/nuscenes/radar.py`).  The fixture must not call the
    production helper, otherwise a bug in it would be baked into the fixture as
    well and the round-trip test would pass by construction.
    """
    w, x, y, z = [float(v) for v in quaternion]
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def tf_matrix(translation, quaternion):
    T = np.eye(4)
    T[:3, :3] = quat_to_matrix(quaternion)
    T[:3, 3] = np.asarray(translation, dtype=float)
    return T


def write_radar_file(path, rec):
    """Write one radar PCD in the devkit's exact header + binary layout."""
    header = "\n".join([
        "# .PCD v0.7 - Point Cloud Data file format",
        "VERSION 0.7",
        "FIELDS " + RADAR_FIELDS,
        "SIZE " + RADAR_SIZES,
        "TYPE " + RADAR_TYPES,
        "COUNT " + RADAR_COUNT,
        "WIDTH %d" % rec.size,
        "HEIGHT 1",
        "VIEWPOINT 0 0 0 1 0 0 0",
        "POINTS %d" % rec.size,
        "DATA binary",
    ]) + "\n"
    with open(path, "wb") as f:
        f.write(header.encode("utf-8"))
        f.write(rec.tobytes())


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
    ap.add_argument("--radar", action="store_true",
                    help="also emit the radar fixture: samples/RADAR_FRONT/*.pcd "
                         "in the devkit's 18-field mixed-type binary format, "
                         "plus sensor.json / calibrated_sensor.json / "
                         "ego_pose.json and the matching sample_data records. "
                         "Off by default so lidar-only tests keep their exact "
                         "file set.")
    ap.add_argument("--radar-channel", default="RADAR_FRONT",
                    help="which radar channel directory to emit (default "
                         "RADAR_FRONT, the parser's default reference channel)")
    ap.add_argument("--sweeps", type=int, default=0, metavar="N",
                    help="also emit N raw LIDAR_TOP SWEEPS per keyframe under "
                         "sweeps/LIDAR_TOP/ with is_key_frame=false rows, at "
                         "50 ms spacing (nuScenes runs the lidar at ~20 Hz while "
                         "its samples are 2 Hz keyframes).  Needed by "
                         "files.temporal_source: sweep, which pairs the "
                         "pre-frame with the scan ~50 ms before a keyframe "
                         "instead of the previous keyframe.  Off by default so "
                         "every other fixture keeps its exact file set.")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    root = os.path.abspath(os.path.expanduser(args.out))
    ver_dir = os.path.join(root, args.version)
    scan_dir = os.path.join(root, "samples", "LIDAR_TOP")
    os.makedirs(ver_dir, exist_ok=True)
    os.makedirs(scan_dir, exist_ok=True)
    sweep_dir = os.path.join(root, "sweeps", "LIDAR_TOP")
    if args.sweeps:
        os.makedirs(sweep_dir, exist_ok=True)
    if args.radar:
        os.makedirs(os.path.join(root, "samples", args.radar_channel),
                    exist_ok=True)

    scenes, samples, sample_data, lidarseg = [], [], [], []
    counter = 0

    # Fixed sensor rig.  All five radar sensors ride the same vehicle and sit
    # at fixed offsets from LIDAR_TOP; nuScenes records these in
    # calibrated_sensor.json and resolves them through ego_pose, so the fixture
    # must carry the same tables or the parser's transform chain cannot run.
    lidar_calib_token = "calib_lidar"
    ego_pose_token = "ego_pose_0"
    radar_calib_token = "calib_" + args.radar_channel.lower()
    lidar_calib = {"token": lidar_calib_token, "sensor_token": "sensor_lidar",
                   "translation": [0.943713, 0.0, 1.84023],
                   "rotation": [0.7077955119163518, -0.006492242056004365,
                                0.010646214713995808, -0.7063073142877817]}
    radar_calib = {"token": radar_calib_token,
                   "sensor_token": "sensor_" + args.radar_channel.lower(),
                   "translation": [2.5, 0.0, 1.0],
                   "rotation": [1.0, 0.0, 0.0, 0.0]}
    ego_pose = {"token": ego_pose_token, "timestamp": 0,
                "translation": [0.0, 0.0, 0.0],
                "rotation": [1.0, 0.0, 0.0, 0.0]}
    sensors = [{"token": "sensor_lidar", "channel": "LIDAR_TOP",
                "modality": "lidar"},
               {"token": radar_calib["sensor_token"],
                "channel": args.radar_channel, "modality": "radar"}]
    calibrated_sensors = [lidar_calib, radar_calib]
    ego_poses = [ego_pose]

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
            # REAL sample_data records have NO `channel` field -- the channel
            # lives on sensor.json, reached through calibrated_sensor.json.
            # Writing one here made every channel lookup pass in tests while
            # silently resolving NOTHING on the real download, so the fixture
            # now matches reality and the code must use the metadata path.
            sample_data.append({"token": sd_token, "sample_token": sample_token,
                                "filename": scan_rel.replace(os.sep, "/"),
                                "is_key_frame": True,
                                "calibrated_sensor_token": lidar_calib_token,
                                "ego_pose_token": ego_pose_token})
            lidarseg.append({"sample_data_token": sd_token,
                             "filename": label_rel.replace(os.sep, "/")})

            # SWEEPS: real nuScenes stores the raw scans between keyframes in
            # sweeps/LIDAR_TOP, named by log + their OWN timestamp, and records
            # them with is_key_frame=false under the sample_token of the
            # keyframe they lead up to.  They carry no lidarseg row, which is
            # exactly why the sweep pre-frame must not need a label.
            #
            # The FIRST keyframe of a scene gets none: on v1.0-trainval the
            # scans before a scene's first sample belong to no sample at all,
            # so `temporal_source: sweep` must fall back there -- which is only
            # testable if the fixture reproduces that hole.
            if fi > 0:
              for si_ in range(1, args.sweeps + 1):
                sw_ts = ts - si_ * 50000        # 50 ms older, ~20 Hz
                sw_stem = "n%03d-2018-07-18-11-07-57+0800__LIDAR_TOP__%d" % (
                    si, sw_ts)
                sw_rel = os.path.join("sweeps", "LIDAR_TOP",
                                      sw_stem + ".pcd.bin")
                sw_pts, _sw_labels = make_scan(args.points, rng,
                                               noise_fraction=args.noise_fraction)
                sw_pts.tofile(os.path.join(root, sw_rel))
                sample_data.append({
                    "token": "sw%08d_%d" % (counter, si_),
                    "sample_token": sample_token,
                    "filename": sw_rel.replace(os.sep, "/"),
                    "timestamp": sw_ts,
                    "is_key_frame": False,
                    "calibrated_sensor_token": lidar_calib_token,
                    "ego_pose_token": ego_pose_token})

            if args.radar:
                radar_stem = "n%03d-2018-07-18-11-07-57+0800__%s__%d" % (
                    si, args.radar_channel, ts)
                radar_rel = os.path.join("samples", args.radar_channel,
                                         radar_stem + ".pcd")
                # Radar returns are placed ON the lidar surfaces and pushed
                # back through inv(radar_to_lidar), so a correct transform
                # chain in the parser puts them back on the lidar image.
                ego = tf_matrix(ego_pose["translation"], ego_pose["rotation"])
                radar_to_lidar = (np.linalg.inv(
                    tf_matrix(lidar_calib["translation"],
                              lidar_calib["rotation"]))
                    @ np.linalg.inv(ego)
                    @ ego
                    @ tf_matrix(radar_calib["translation"],
                                radar_calib["rotation"]))
                write_radar_file(os.path.join(root, radar_rel),
                                 make_radar_returns(
                                     rng, pts[:, :3].astype(np.float64),
                                     radar_to_lidar))
                sample_data.append({
                    "token": "rd%08d" % counter,
                    "sample_token": sample_token,
                    "filename": radar_rel.replace(os.sep, "/"),
                    "is_key_frame": True,
                    "calibrated_sensor_token": radar_calib_token,
                    "ego_pose_token": ego_pose_token})

    category = [{"token": "cat%02d" % i, "name": n, "index": i}
                for i, n in enumerate(LIDARSEG_CLASSES)]

    for name, tbl in [("scene", scenes), ("sample", samples),
                      ("sample_data", sample_data), ("lidarseg", lidarseg),
                      ("category", category)]:
        with open(os.path.join(ver_dir, name + ".json"), "w") as f:
            json.dump(tbl, f, indent=1)

    # Always written: a real download always has them, and the parser resolves
    # a record's channel THROUGH calibrated_sensor -> sensor, so they are part
    # of the layout rather than a radar-only extra.
    for name, tbl in [("sensor", sensors),
                      ("calibrated_sensor", calibrated_sensors),
                      ("ego_pose", ego_poses)]:
        with open(os.path.join(ver_dir, name + ".json"), "w") as f:
            json.dump(tbl, f, indent=1)

    print("Wrote synthetic nuScenes to {}".format(root))
    print("  version {}  scenes {}  keyframes {}".format(
        args.version, len(scenes), len(samples)))
    if args.sweeps:
        print("  sweeps/LIDAR_TOP: {} raw sweeps per keyframe".format(
            args.sweeps))
    if args.radar:
        print("  radar: {} x {} keyframes with {} returns each".format(
            args.radar_channel, len(samples), 160))
    print("  scenes:", ", ".join("%s (%s)" % (s["name"], s["description"][:24])
                                 for s in scenes))
    return 0


if __name__ == "__main__":
    sys.exit(main())
