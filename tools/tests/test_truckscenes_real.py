#!/usr/bin/env python3
# This file is covered by the LICENSE file in the root of this project.
"""Run the TruckScenes stack against the REAL MAN TruckScenes MINI split.

What this test defends
----------------------
``test_truckscenes_radar.py`` proves the loader, the table joins and the
raster on a fixture we wrote ourselves.  Fixtures only ever prove what we
already believed, so this file checks the parts a fixture cannot:

* the real PCL header (``FIELDS x y z vrel_x vrel_y vrel_z rcs``, float32,
  ``DATA binary``) really parses, and the LiDAR flavour
  (``DATA binary_compressed``) decodes through liblzf as field-major data
  instead of being mis-read as PCL-interleaved records;
* ``sample_data -> calibrated_sensor -> sensor`` really yields the 6 radar
  channels, because ``sample_data`` carries no channel field;
* transforming all 6 radars into the keyframe ego frame really tiles the full
  360 degrees -- the premise behind a full-circle grid;
* ``tools/render_truckscenes_radar.py`` runs end-to-end on the shared
  ``LaserScan`` image space and writes the PNGs, ``.npy`` arrays and ``.npz``
  bundles it advertises.

MINI ONLY, deliberately: the trainval sensor archives are still downloading,
so this test reads ``v1.2-mini`` metadata and ``samples/``/``sweeps/`` for mini
scenes and never touches ``v1.2-trainval``.

The dataset lives on a separate disk, so the test SKIPS (exit 0) when it is
not present.  Point it at a copy with:

    TRUCKSCENES_ROOT=/path/to/man-truckscenes python3 tools/tests/test_truckscenes_real.py
"""
import json
import os
import subprocess
import sys

import numpy as np

import _common as C

VERSION = "v1.2-mini"
ENV_VAR = "TRUCKSCENES_ROOT"

for _path in (C.TRAIN, C.SEMANTIC):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from dataset.mantruckscenes import metadata as ts_meta      # noqa: E402
from dataset.mantruckscenes import pcd as ts_pcd            # noqa: E402
from dataset.mantruckscenes import radar_image as ts_radar  # noqa: E402
from dataset.mantruckscenes import ts_image as ts_image     # noqa: E402

FAILED = []


def check(fn):
    try:
        fn()
    except Exception as exc:  # noqa: BLE001 - a failing check is the report
        FAILED.append("%s: %s" % (fn.__name__, exc))


def list_entries(base):
    try:
        names = sorted(os.listdir(base))
    except OSError:
        return []
    return [n for n in names
            if not n.startswith(".") and n not in ("lost+found",)]


def find_root():
    """Locate a TruckScenes root with mini metadata *and* extracted samples."""
    cands = []
    env = os.environ.get(ENV_VAR)
    if env:
        cands.append(env)
    # The documented download location plus the usual removable-drive spots.
    cands.append("/mnt/TruckScenes/man-truckscenes")
    for base in ("/run/media", "/media", "/mnt"):
        if not os.path.isdir(base):
            continue
        for entry in list_entries(base):
            path = os.path.join(base, entry)
            cands.append(os.path.join(path, "man-truckscenes"))
            cands.append(path)
    cands.append(os.path.join(os.path.expanduser("~"), "data", "truckscenes"))
    for cand in cands:
        if not os.path.isdir(cand):
            continue
        if not os.path.isfile(os.path.join(cand, VERSION, "sample_data.json")):
            continue
        if not os.path.isdir(os.path.join(cand, "samples")):
            continue
        return cand
    return None


def extractable_scenes(ts):
    """Scenes whose radar keyframe files are all present on disk.

    The trainval archives are still downloading, so a scene with missing
    ``samples/`` files is not a failure -- it is simply not usable yet.
    """
    usable = []
    for scene in ts.scene_records():
        records = []
        for sample in ts.keyframe_samples(scene["token"]):
            records.extend(ts.radar_records(sample["token"]))
        if records and all(os.path.exists(row["path"]) for row in records):
            usable.append(scene)
    return usable


def metadata_on_mini(ts):
    """The mini tables join exactly as the loader assumes."""
    summary = ts.summarize()
    print("scenes     : %d  samples: %d  keyframe records: %d"
          % (summary["scenes"], summary["samples"], summary["keyframe_records"]))
    print("weathers   : %s" % summary["weather"])
    print("channels   : %s" % sorted(summary["channels"]))
    assert summary["scenes"] == 10, summary["scenes"]
    assert summary["samples"] == 400, summary["samples"]
    assert len(ts.keyframe_samples()) == 400, len(ts.keyframe_samples())
    # 6 radar channels x 400 keyframes; extra entries are cameras/lidar.
    radar_total = sum(len(ts.radar_records(row["token"]))
                      for row in ts.samples[:8])
    assert radar_total == 48, radar_total
    assert set(ts_meta.RADAR_CHANNELS) <= set(summary["channels"]), summary["channels"]
    assert "snow" in summary["weather"] and "rain" in summary["weather"], \
        summary["weather"]
    # Every scene tag must decode into the weather/time-of-day families.
    for scene in ts.scene_records():
        assert scene["weather"], scene["name"]
        assert scene["time_of_day"], scene["name"]


def radar_files_are_binary_pcd(ts, records):
    """Real radar PCDs: float32 x y z vrel_* rcs, DATA binary."""
    assert records, "no radar records"
    sizes = set()
    for record in records[:5]:
        assert record["record"]["filename"].endswith(".pcd"), record["record"]
        values, meta = ts_pcd.read_pcd(record["path"], fields=ts_radar.RADAR_FIELDS)
        assert meta["fields"] == list(ts_radar.RADAR_FIELDS), meta["fields"]
        assert meta["data"] == "binary", meta["data"]
        assert meta["version"] == "0.7", meta["version"]
        assert set(meta["types"]) == {"F"}, meta["types"]
        assert set(meta["sizes"]) == {4}, meta["sizes"]
        assert values.shape[0] == meta["n_points"] > 0, values.shape
        sizes.add(values.shape[0])
    print("radar pts  : %s per scan (mini is sparse)" % sorted(sizes))
    assert min(sizes) > 0, sizes


def lidar_files_are_lzf_planar(ts):
    """Real LiDAR PCDs decode: liblzf payload, field-major columns."""
    records = ts.lidar_records(ts.samples[0]["token"])
    present = [row for row in records if os.path.exists(row["path"])]
    if not present:
        print("lidar      : no lidar files on disk, check skipped")
        return
    for record in present[:2]:
        values, meta = ts_pcd.read_pcd(record["path"])
        assert meta["data"] == "binary_compressed", meta["data"]
        assert values.shape == (meta["n_points"], len(meta["fields"])), values.shape
        assert np.isfinite(values[:, :3]).all(), "non-finite xyz"
        # Field-major proof: the timestamp column is a microsecond epoch.  An
        # interleaved read would return a float32 exponent instead.
        stamps = values[:, meta["fields"].index("timestamp")]
        assert (stamps > 1e14).all() and (stamps < 1e18).all(), stamps[:4]
        span = values[:, :3].max(axis=0) - values[:, :3].min(axis=0)
        assert span.max() < 1000.0, span
    print("lidar      : %s decoded, %d pts, %d fields"
          % (os.path.basename(present[0]["path"]), values.shape[0],
             len(meta["fields"])))


def scan_points_and_geometry(ts, records):
    """Transformed points are finite, and |vrel| / rcs stay in physical range."""
    points = ts_radar.scan_points(records)
    print("points     : %d from %d channel files" % (points["n_points"],
                                                    len(records)))
    assert points["xyz"].shape == (points["n_points"], 3), points["xyz"].shape
    assert np.isfinite(points["xyz"]).all(), "non-finite coordinates"
    assert np.isfinite(points["speed"]).all() and np.isfinite(points["rcs"]).all()
    depth = np.linalg.norm(points["xyz"], axis=1)
    print("range      : min %.1f m, p50 %.1f m, max %.1f m"
          % (depth.min(), np.median(depth), depth.max()))
    assert depth.min() >= 0.0
    # A truck-mounted radar sees static clutter near the ego frame; nothing
    # should sit beyond the sensor's usable range.
    assert depth.max() < 400.0, depth.max()
    assert points["speed"].max() < 120.0, points["speed"].max()
    assert points["rcs"].max() < 100.0 and points["rcs"].min() > -60.0, \
        (points["rcs"].min(), points["rcs"].max())


def full_circle_coverage(ts, records):
    """The 6 radars tile 360 degrees once transformed into the ego frame."""
    points = ts_radar.scan_points(records)
    cols = ts_radar.azimuth_columns(points["xyz"][:, 0], points["xyz"][:, 1])
    sectors = cols * 12 // ts_radar.N_AZIM
    counts = np.bincount(sectors, minlength=12)
    print("azimuth    : %s points per 30 deg sector" % counts.tolist())
    assert counts.min() > 0, (
        "some 30 deg sector has no radar return -- a 360-bin grid would have "
        "dead columns: %s" % counts.tolist())


def renderer_on_real_data(ts, records):
    """Shapes, dtypes and merge behaviour on a real scan."""
    scan = ts_radar.render_records(records)
    print("pixels     : %d of %d cells (%d points)"
          % (scan.n_pixels, scan.mask.size, scan.n_points))
    assert scan.velocity.shape == ts_radar.IMG_SHAPE, scan.velocity.shape
    assert scan.velocity.shape == (100, 360)
    assert scan.velocity.dtype == np.uint8 and scan.rcs.dtype == np.uint8
    assert scan.mask.dtype == np.float32
    assert scan.velocity.max() <= 255 and scan.rcs.max() <= 255
    assert scan.n_pixels == int(scan.mask.sum()), (scan.n_pixels, scan.mask.sum())
    assert scan.n_pixels > 100, scan.n_pixels
    # Raw arrays hold physical units; the unit maps hold 0..1.
    assert scan.velocity_raw[scan.mask > 0].min() >= 0.0
    assert scan.velocity_unit.max() <= 1.0 and scan.rcs_unit.max() <= 1.0
    assert scan.rcs_raw[scan.mask > 0].min() >= ts_radar.RCS_MIN, \
        scan.rcs_raw[scan.mask > 0].min()
    assert scan.velocity.max() > 0 and scan.rcs.max() > 0
    # Background stays exactly black, and only where there is no return.
    assert scan.velocity[scan.mask == 0].max() == 0
    assert scan.rcs[scan.mask == 0].max() == 0


def render_tool_end_to_end(ts, root, work):
    """The CLI writes the PNGs, the .npy arrays and an honest manifest."""
    out = os.path.join(work, "truckscenes_render")
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = (C.STUB + os.pathsep + C.TRAIN + os.pathsep + C.SEMANTIC
                         + os.pathsep + env.get("PYTHONPATH", ""))
    proc = subprocess.run(
        [sys.executable, os.path.join(C.REPO, "tools", "render_truckscenes_radar.py"),
         "--root", root, "--version", VERSION,
         "--scene", "weather.snow", "--frames", "1", "--out", out],
        capture_output=True, text=True, env=env, cwd=C.REPO, timeout=600)
    assert proc.returncode == 0, proc.stdout[-1500:] + proc.stderr[-1500:]
    print("tool       : %s" % proc.stdout.strip().splitlines()[-1])

    manifest = json.load(open(os.path.join(out, "manifest.json")))
    space = manifest["image_space"]
    # The image space is the training one, not a private grid.
    assert space["source"] == "common.laserscan.LaserScan (project=True)", space
    assert space["H"] == ts_image.IMAGE_H, space
    assert space["W"] == ts_image.IMAGE_W, space
    assert abs(space["degrees_per_column"] - 360.0 / ts_image.IMAGE_W) < 1e-9
    assert abs(space["degrees_per_row"]
               - (ts_image.FOV_UP - ts_image.FOV_DOWN) / ts_image.IMAGE_H) < 1e-9
    assert manifest["version"] == VERSION, manifest["version"]
    assert manifest["frames"], manifest

    entry = manifest["frames"][0]
    assert entry["shape"] == [ts_image.IMAGE_H, ts_image.IMAGE_W], entry["shape"]
    assert entry["reference_frame"] == ts_image.DEFAULT_REFERENCE, entry
    assert entry["lidar_channels"][0] == ts_image.DEFAULT_REFERENCE, entry
    assert entry["lidar_pixels"] > 1000 and entry["lidar_points"] > 0, entry
    assert entry["radar_pixels"] > 100 and entry["radar_points"] > 0, entry
    stats = entry["registration"]
    assert stats["n_static"] > 0, stats
    print("registration: %.1f%% of static radar pixels are LiDAR pixels"
          % (100.0 * stats["occupied_static"]))

    def one(suffix):
        for name in entry["files"]:
            if name.endswith(suffix):
                return os.path.join(out, name)
        raise AssertionError("no %s in %s" % (suffix, entry["files"]))

    lidar = np.load(one("_lidar.npy"))
    velocity = np.load(one("_radar_velocity.npy"))
    rcs = np.load(one("_radar_rcs.npy"))
    overlay = np.load(one("_overlay_velocity.npy"))
    shape = (ts_image.IMAGE_H, ts_image.IMAGE_W)
    for name, array in (("lidar", lidar), ("velocity", velocity),
                        ("rcs", rcs), ("overlay", overlay)):
        assert array.dtype == np.uint8, (name, array.dtype)
        assert array.shape == shape, (name, array.shape)
        assert array.max() > 0, name
    arrays = np.load(one("_arrays.npz"))
    assert set(arrays.files) == {"lidar_range", "lidar_remission", "lidar_xyz",
                                 "lidar_mask", "radar_velocity", "radar_rcs",
                                 "radar_mask", "radar_row", "radar_col",
                                 "radar_depth", "H", "W", "fov_up",
                                 "fov_down"}, arrays.files
    # Pixel-for-pixel: one grid, no second geometry.
    assert arrays["lidar_mask"].shape == arrays["radar_mask"].shape == shape
    assert arrays["radar_mask"].sum() == entry["radar_pixels"], arrays["radar_mask"].sum()
    assert arrays["radar_row"].max() < ts_image.IMAGE_H
    assert arrays["radar_col"].max() < ts_image.IMAGE_W
    # Radar dots land on LiDAR returns for most pixels.
    hits = int((arrays["radar_mask"] & arrays["lidar_mask"]).sum())
    print("dot on lidar: %d of %d radar pixels" % (hits, entry["radar_pixels"]))
    assert hits > 0.5 * entry["radar_pixels"], hits
    # PNGs are optional (PIL may be absent), but a real devshell has it.
    pngs = [os.path.join(out, name) for name in entry["files"]
            if name.endswith(".png")]
    if pngs:
        for path in pngs:
            assert os.path.getsize(path) > 1000, path
        print("pngs       : %s" % ", ".join(os.path.basename(p) for p in pngs))
    else:
        print("pngs       : skipped (no PIL in this interpreter)")


def main() -> int:
    root = find_root()
    if root is None:
        print("SKIP: no MAN TruckScenes root found (%s metadata + samples/)."
              % VERSION)
        print("      set %s=/path/to/man-truckscenes to run this test." % ENV_VAR)
        return 0
    print("dataset    : %s (%s, mini only)" % (root, VERSION))

    ts = ts_meta.TruckScenes(root, version=VERSION)
    usable = extractable_scenes(ts)
    print("extracted  : %d of %d scenes fully on disk"
          % (len(usable), len(ts.scene_records())))
    if not usable:
        print("SKIP: mini sensor files not extracted under %s yet." % root)
        return 0

    # Prefer the snow scene, then rain, so the images exercise mixed returns.
    ordered = sorted(usable, key=lambda s: (s["weather"] != "snow",
                                            s["weather"] != "rain", s["name"]))
    scene = ordered[0]
    print("scene      : %s (%s)" % (scene["name"], scene["weather"]))
    sample = ts.keyframe_samples(scene["token"])[0]
    records = ts.radar_records(sample["token"])

    for fn in (lambda: metadata_on_mini(ts),
               lambda: radar_files_are_binary_pcd(ts, records),
               lambda: lidar_files_are_lzf_planar(ts),
               lambda: scan_points_and_geometry(ts, records),
               lambda: full_circle_coverage(ts, records),
               lambda: renderer_on_real_data(ts, records),
               lambda: render_tool_end_to_end(ts, root, C.WORK)):
        check(fn)

    if FAILED:
        print("\nFAILURES:")
        for failure in FAILED:
            print("  " + failure)
        return 1
    print("\nTRUCKSCENES MINI OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
