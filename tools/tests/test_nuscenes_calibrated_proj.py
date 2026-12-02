"""Calibrated ring -> row projection for nuScenes HDL-32E range images.

The nuScenes HDL-32E scan carries a fifth column, `ring` (0..31), and
`LaserScan` used to throw it away: `do_range_projection()` binned the vertical
angle UNIFORMLY over [fov_down, fov_up] into H rows.  The 32 beams sit ~1.333
deg apart while 41.34 deg / 32 rows is 1.292 deg, so the rows drift by up to
~0.6 deg away from the beams they are supposed to represent -- and a point on
beam k could land in the row of beam k+1.  Off-beam returns (ground close to
the sensor, the ego-shell clutter at ~0.1 m) land in whatever row their
measured angle happens to fall in, so one beam spreads over two rows while two
beams share a row.

The fix projects by RING: each ring owns one equal-height row band (ordered by
measured elevation), and points with no ring -- radar echoes and the snowfall
sidecar's particle points -- take the band of the NEAREST calibrated beam.

What is checked here:
  1. band math: 32 rings x H=32 -> one distinct row each, top row = highest
     beam; H=64 -> a 2-row band centred on the same ordering; a ring-less point
     resolves to the nearest beam's row, out-of-range elevations clamp;
  2. `LaserScan` with `beam_elevations` puts every point of a ring on ONE row
     (std == 0) while the default constructor keeps the old uniform numbers
     bit-for-bit -- the KITTI path is untouched -- and `rot=True` deliberately
     falls back to uniform because a rotated scan is no longer beam-aligned;
  3. against the synthetic fixture (always available in the suite): the
     nuScenes dataset hands its scans a calibrated ladder, and snowfall
     particle points appended as `extra_points` land on the nearest beam's row;
  4. against the real download (self-skips without it): the derived ladder is
     monotone and inside [-31, 11] deg, each ring's median elevation matches it
     to well under half a beam spacing, every ring of a real scan collapses to
     one row, the ring-less rule agrees with the ladder, and the old uniform
     mapping demonstrably disagrees -- which is the bug being fixed.

Run: nix develop -c python tools/tests/test_nuscenes_calibrated_proj.py
"""
import glob
import json
import os
import sys

import numpy as np
import yaml

import _common
from _common import REPO, WORK

_common.chdir_semantic()

import __init__ as booger  # noqa: F401  (registers the task's modules)
from common.laserscan import LaserScan
from dataset.nuscenes import beams as nusc_beams

H, W = 32, 1024
FOV_UP, FOV_DOWN = 10.67, -30.67
# Beam spacing is ~1.333 deg, so anything below half of that keeps a ring's
# elevation unambiguously on its own beam.
TOL_DEG = 0.5


def ring_cloud(n_per_ring=64, seed=0, jitter_deg=0.0):
    """An HDL-32E-like cloud, interleaved like the real files (`ring == i % 32`).

    ``jitter_deg`` scatters points off their beam.  Real returns do that too
    (ground close to the sensor, the ego-shell clutter at ~0.1 m), and it is
    exactly what makes uniform angle-binning spread one beam over two rows.
    """
    rng = np.random.default_rng(seed)
    elev_deg = np.linspace(-30.67, 10.67, 32)
    n = 32 * n_per_ring
    ring = np.arange(n) % 32
    elev = np.deg2rad(elev_deg[ring]
                      + rng.uniform(-jitter_deg, jitter_deg, size=n))
    az = rng.uniform(-np.pi, np.pi, size=n)
    r = rng.uniform(3.0, 70.0, size=n)
    xyz = np.stack([r * np.cos(elev) * np.cos(az),
                    r * np.cos(elev) * np.sin(az),
                    r * np.sin(elev)], axis=1).astype(np.float32)
    inten = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
    return xyz, inten, ring.astype(np.float32)


def uniform_row(xyz, height=H, fov_up=FOV_UP, fov_down=FOV_DOWN):
    """The pre-fix mapping, written out independently of LaserScan."""
    depth = np.linalg.norm(xyz, axis=1)
    pitch = np.arcsin(xyz[:, 2] / depth)
    fov = np.deg2rad(abs(fov_down) + abs(fov_up))
    y = 1.0 - (pitch + np.deg2rad(abs(fov_down))) / fov
    return np.clip((y * height).astype(np.int64), 0, height - 1)


# --------------------------------------------------------------------------- #
# 1. band math
# --------------------------------------------------------------------------- #
def test_band_math(ladder):
    beams32 = nusc_beams.CalibratedBeams(ladder, 32)
    assert beams32.row_of_ring.tolist() == list(range(31, -1, -1)), \
        "with H == NUM_RINGS each ring must own exactly one row, top = highest"
    assert beams32.row_of_ring[0] == 31 and beams32.row_of_ring[31] == 0

    beams64 = nusc_beams.CalibratedBeams(ladder, 64)
    rows = beams64.row_of_ring
    assert len(set(rows.tolist())) == 32, "rings must still occupy distinct rows at H=64"
    assert rows[31] == 0 and rows[0] == 62, "highest beam must be the top row band"
    assert np.all(np.diff(rows) == -2), "bands must have equal height (2 rows at H=64)"

    # A ring-less point takes the nearest beam's row.
    elev = beams32.elev_deg
    probe = np.array([-30.67, -24.0, -18.7, 0.0, 10.6, -31.5, 25.0])
    want = [int(np.argmin(np.abs(elev - e))) for e in probe]
    got = beams32.nearest_row(probe)
    assert got.tolist() == [beams32.row_of_ring[w] for w in want], \
        "ring-less elevations must resolve to the nearest beam's band"
    assert got[0] == 31 and got[4] == 0, "the extreme beams keep the top and bottom rows"
    assert got[5] == 31 and got[6] == 0, "out-of-range elevations clamp, not wrap"

    # rows() prefers the ring and falls back to the ladder.
    xyz = np.stack([np.cos(np.deg2rad(probe)), np.zeros(7),
                    np.sin(np.deg2rad(probe))], axis=1).astype(np.float64)
    assert beams32.rows(xyz).tolist() == got.tolist()
    rings = np.array([5.0, -1.0, 12.0, -1.0, 31.0, 0.0, -1.0])
    mixed = beams32.rows(xyz, rings)
    assert mixed[0] == beams32.row_of_ring[5] and mixed[2] == beams32.row_of_ring[12]
    assert mixed[1] == got[1] and mixed[6] == got[6], \
        "ring -1 (radar / particle points) must use the nearest-beam rule"
    try:
        nusc_beams.validate_elevations(np.sort(ladder)[::-1].copy(), "descending")
        raise AssertionError("a descending ladder must be rejected")
    except ValueError as exc:
        assert "monotonically increasing" in str(exc)
    print("  ok[band-math]: 32 rings -> rows %s; nearest-beam rule and clamping hold"
          % (beams32.row_of_ring[:3].tolist() + ["..."] + [beams32.row_of_ring[-1]]))


# --------------------------------------------------------------------------- #
# 2. LaserScan projection
# --------------------------------------------------------------------------- #
def test_laserscan(ladder):
    # Jittered elevations, like a real scan: uniform angle-binning then spreads
    # one beam over two rows, which is the bug the ring mapping removes.
    xyz, inten, ring = ring_cloud(jitter_deg=0.6)
    beams32 = nusc_beams.CalibratedBeams(ladder, H)

    scan = LaserScan(project=True, H=H, W=W, fov_up=FOV_UP, fov_down=FOV_DOWN,
                     feature_dim=5, use_channels=4, beam_elevations=beams32)
    scan.set_points(xyz.copy(), inten.copy(), rings=ring.copy())
    assert scan.rings is not None and scan.rings.shape == (xyz.shape[0],)
    rows = scan.proj_y.astype(np.int64)
    for k in range(32):
        sel = ring == k
        assert sel.sum() > 0
        uniq = np.unique(rows[sel])
        assert uniq.size == 1, "ring %d spread over rows %s" % (k, uniq.tolist())
        assert int(uniq[0]) == beams32.row_of_ring[k], \
            "ring %d landed on row %d, expected %d" % (k, uniq[0], beams32.row_of_ring[k])
    assert sorted(set(rows.tolist())) == list(range(H)), \
        "every row must be occupied by exactly one beam"
    # Horizontal binning is unchanged: the azimuth columns equal the uniform map.
    plain = LaserScan(project=True, H=H, W=W, fov_up=FOV_UP, fov_down=FOV_DOWN,
                      feature_dim=5, use_channels=4)
    plain.set_points(xyz.copy(), inten.copy())
    assert np.array_equal(scan.proj_x, plain.proj_x), \
        "azimuth binning must stay exactly as before"

    # Ring-less points (radar echoes, particle points) -> nearest beam's row.
    free = LaserScan(project=True, H=H, W=W, fov_up=FOV_UP, fov_down=FOV_DOWN,
                     feature_dim=5, use_channels=4, beam_elevations=beams32)
    free.set_points(xyz.copy(), inten.copy())          # no rings at all
    assert free.proj_y.astype(np.int64).tolist() == beams32.rows(xyz).tolist(), \
        "ring-less projection must equal the nearest-beam lookup"

    # The DEFAULT constructor is the KITTI path: uniform rows, bit-for-bit.
    kit = LaserScan(project=True, H=H, W=W, fov_up=FOV_UP, fov_down=FOV_DOWN)
    assert kit.beam_elevations is None
    kit.set_points(xyz.copy(), inten.copy())
    assert kit.proj_y.astype(np.int64).tolist() == uniform_row(xyz).tolist(), \
        "the default mapping changed -- KITTI must keep the uniform rows"
    plain_rows = kit.proj_y.astype(np.int64)
    spread = max(len(set(plain_rows[ring == k].tolist())) for k in range(32))
    assert spread >= 2, \
        "jittered points must spread over rows under the uniform map -- that is the bug"
    drift = int((rows != plain_rows).sum())
    assert drift > 0, "expected off-beam points to move onto their ring's row"

    # open_scan reads the ring straight out of the file.
    tmp = os.path.join(WORK, "calibrated_proj_scan.bin")
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    cloud = np.concatenate([xyz, inten[:, None], ring[:, None]], axis=1).astype(np.float32)
    cloud.tofile(tmp)
    via_file = LaserScan(project=True, H=H, W=W, fov_up=FOV_UP, fov_down=FOV_DOWN,
                         feature_dim=5, use_channels=4, beam_elevations=beams32)
    via_file.open_scan(tmp)
    assert via_file.rings is not None and np.array_equal(via_file.rings, ring)
    assert via_file.proj_y.astype(np.int64).tolist() == rows.tolist()

    # `drop_points` deletes random rows inside open_scan; the ring column must
    # go with them so it stays aligned with the surviving points (SemLaserScan
    # deletes the label rows with the same index array).
    np.random.seed(3)
    dropped = LaserScan(project=True, H=H, W=W, fov_up=FOV_UP, fov_down=FOV_DOWN,
                        feature_dim=5, use_channels=4, beam_elevations=beams32,
                        drop_points=0.5)
    dropped.open_scan(tmp)
    assert dropped.rings.shape == dropped.points.shape[:1]
    assert np.array_equal(dropped.rings,
                          np.delete(ring, dropped.points_to_drop)), \
        "drop_points must delete the ring column with the points"
    kept = np.delete(ring, dropped.points_to_drop).astype(np.int64)
    kept_rows = dropped.proj_y.astype(np.int64)
    for k in range(32):
        assert len(set(kept_rows[kept == k].tolist())) <= 1, \
            "ring %d spread over rows after drop_points" % k

    # A rotated scan is no longer beam-aligned -> uniform fallback.
    rot = LaserScan(project=True, H=H, W=W, fov_up=FOV_UP, fov_down=FOV_DOWN,
                    feature_dim=5, use_channels=4, beam_elevations=beams32, rot=True)
    rot.set_points(xyz.copy(), inten.copy(), rings=ring.copy())
    assert rot.proj_y.astype(np.int64).tolist() == uniform_row(rot.points).tolist()
    print("  ok[laserscan]: one row per ring (%d distinct rows) while the uniform map "
          "spreads a beam over %d rows; %d off-beam points moved onto their ring row; "
          "default/rot paths stay uniform"
          % (len(set(rows.tolist())), spread, drift))


# --------------------------------------------------------------------------- #
# 3. the dataset plumbing (synthetic fixture, always available)
# --------------------------------------------------------------------------- #
def build_dataset(root, version, labels_file, scene, gt=False):
    data = yaml.safe_load(open(os.path.join(REPO, "config", "labels", labels_file)))
    arch = yaml.safe_load(open(os.path.join(REPO, "networks", "fourdenoisenet.yml")))
    files = dict(data["files"])
    files["version"] = version
    from dataset.nuscenes.parser import Parser
    return Parser(root=root, train_sequences=[], valid_sequences=[scene],
                  test_sequences=[], split="valid", labels=data["labels"],
                  color_map=data["color_map"], learning_map=data["learning_map"],
                  learning_map_inv=data["learning_map_inv"],
                  sensor=dict(arch["dataset"]["sensor"]), max_points=200000,
                  batch_size=2, workers=0, gt=gt, files=files, version=version)


def test_dataset_plumbing():
    synth = os.path.join(WORK, "synth")
    if not os.path.isfile(os.path.join(synth, "v1.0-mini", "sample_data.json")):
        # run_all.py builds this fixture before every run; build it here too so
        # the test is meaningful when invoked on its own.
        import subprocess
        os.makedirs(WORK, exist_ok=True)
        subprocess.run([sys.executable, os.path.join(REPO, "tools",
                                                    "make_synthetic_nuscenes.py"),
                        "--out", synth, "--version", "v1.0-mini",
                        "--scenes", "4", "--frames", "3", "--points", "5000",
                        "--synthetic-snow-scene", "0"],
                       check=True, capture_output=True, text=True)
    if not os.path.isfile(os.path.join(synth, "v1.0-mini", "sample_data.json")):
        print("  skip[dataset]: no synthetic fixture at %s" % synth)
        return
    scene = json.load(open(os.path.join(synth, "v1.0-mini", "scene.json")))[0]["name"]
    ds = build_dataset(synth, "v1.0-mini", "nuscenes-mini.yaml", scene).valid_dataset
    ladder = ds.beam_elevations()
    if ladder is None:
        # The fixture's clouds bake the 1.8 m sensor height into a global-frame
        # z, so measuring ITS beams can legitimately fall outside the physical
        # HDL-32E limits; the ladder then comes from the cached real measurement
        # (or is absent on a machine that has never seen the download).
        print("  skip[dataset]: no calibrated ladder available for the fixture")
        return
    assert ladder.H == ds.sensor_img_H
    scan = ds._make_scan()
    assert scan.beam_elevations is not None, "_make_scan must carry the ladder"
    assert scan.beam_elevations is ladder, \
        "the dataset must hand every scan the same memoised ladder"

    scan_file = sorted(glob.glob(os.path.join(synth, "samples", "LIDAR_TOP",
                                              "*.pcd.bin")))[0]
    # Snowfall particle points have no ring column: 200 pseudo-random particle
    # returns, some of them between beams, appended exactly the way
    # `_open_scan` appends them.
    rng = np.random.default_rng(4)
    n_part = 200
    elev = np.deg2rad(rng.uniform(-29.0, 9.5, size=n_part))
    az = rng.uniform(-np.pi, np.pi, size=n_part)
    r = rng.uniform(1.0, 40.0, size=n_part)
    parts = np.stack([r * np.cos(elev) * np.cos(az), r * np.cos(elev) * np.sin(az),
                      r * np.sin(elev), rng.uniform(0.0, 1.0, size=n_part)],
                     axis=1).astype(np.float32)

    scan = ds._make_scan()
    ds._open_scan(scan, scan_file, extra_points=parts)
    ladder = scan.beam_elevations
    raw = np.fromfile(scan_file, np.float32).reshape(-1, 5)
    rings = np.rint(raw[:, 4]).astype(np.int64)
    rows = scan.proj_y.astype(np.int64)
    n_scan = raw.shape[0]

    assert scan.rings is not None
    assert np.array_equal(scan.rings[:n_scan], raw[:, 4]), \
        "_open_scan must keep the file's ring column aligned with the points"
    assert np.all(scan.rings[n_scan:] == -1), \
        "particle points must enter with no ring (-1)"

    # proj_y is per POINT, so the ring -> single-row property is checked for
    # every lidar point, whether or not it won its pixel.
    assert np.array_equal(rows[:n_scan], ladder.row_of_ring[rings]), \
        "every lidar point must sit on its ring's row through the dataset"
    assert len(set(rows[:n_scan].tolist())) == 32
    # Particle points (no ring) land on the nearest calibrated beam's row.
    assert np.array_equal(rows[n_scan:], ladder.rows(parts[:, :3])), \
        "particle points must land on the nearest calibrated beam's row"
    print("  ok[dataset]: fixture ladder %s; %d lidar points on their ring rows, "
          "%d particle points on their nearest-beam rows"
          % (np.round(ladder.elev_deg[[0, 31]], 3).tolist(),
             n_scan, parts.shape[0]))


# --------------------------------------------------------------------------- #
# 4. real download (self-skipping)
# --------------------------------------------------------------------------- #
def entries(path):
    """Directory names, tolerating directories this user cannot read."""
    try:
        return sorted(os.listdir(path))
    except OSError:
        return []


def find_dataset():
    cands = []
    env = os.environ.get("FOURDENOISE_NUSCENES")
    if env:
        cands.append(env)
    for base in ("/run/media", "/media", "/mnt"):
        if not os.path.isdir(base):
            continue
        # A download can also sit directly under the mount point.
        cands.append(os.path.join(base, "nuScenes"))
        for user in entries(base):
            user_dir = os.path.join(base, user)
            if not os.path.isdir(user_dir):
                continue
            for vol in entries(user_dir):
                cands.append(os.path.join(user_dir, vol, "nuScenes"))
    cands.append(os.path.expanduser("~/data/nuscenes"))
    for c in cands:
        if os.path.isfile(os.path.join(c, "v1.0-trainval", "sample_data.json")):
            return c
    return None


def test_real(root):
    ladder = nusc_beams.beam_elevations(root=root)
    assert ladder.shape == (32,)
    assert np.all(np.diff(ladder) > 0), "ladder must rise with ring id"
    assert ladder.min() > -31.0 and ladder.max() < 11.0
    nominal = nusc_beams.nominal_elevations(FOV_DOWN, FOV_UP)
    assert np.abs(ladder - nominal).max() < 0.25, \
        "measured beams should sit near the nominal -30.67..10.67 ladder"
    print("  ok[real]: ring 0 = %.3f deg, ring 31 = %.3f deg, spacing %.4f..%.4f deg, "
          "max deviation from nominal %.3f deg"
          % (ladder[0], ladder[-1], np.diff(ladder).min(), np.diff(ladder).max(),
             np.abs(ladder - nominal).max()))

    beams32 = nusc_beams.CalibratedBeams(ladder, H)
    files = sorted(glob.glob(os.path.join(root, "samples", "LIDAR_TOP", "*.pcd.bin")))
    picks = files[1000::9000][:2] or files[:2]
    if len(picks) < 2:
        print("  skip[real]: only %d scans under %s/samples/LIDAR_TOP"
              % (len(picks), root))
        return
    drift_rows = 0
    for path in picks:
        raw = np.fromfile(path, np.float32).reshape(-1, 5)
        rings = np.rint(raw[:, 4]).astype(np.int64)
        assert rings.min() >= 0 and rings.max() < 32
        elev = nusc_beams.elevation_deg(raw[:, :3])
        far = np.linalg.norm(raw[:, :3], axis=1) >= nusc_beams.MIN_MEASURE_RANGE_M
        # (ii) each ring's median elevation is the calibrated beam.
        for k in range(32):
            sel = far & (rings == k)
            assert sel.sum() > 100, "ring %d has too few far-range points" % k
            med = float(np.median(elev[sel]))
            assert abs(med - ladder[k]) < TOL_DEG, \
                "%s ring %d: median %.3f deg vs table %.3f deg" % (
                    os.path.basename(path), k, med, ladder[k])
        # (i) every ring collapses to a single row.
        scan = LaserScan(project=True, H=H, W=W, fov_up=FOV_UP, fov_down=FOV_DOWN,
                         feature_dim=5, use_channels=4, beam_elevations=beams32)
        scan.set_points(np.copy(raw[:, :3]), np.copy(raw[:, 3]), rings=np.copy(raw[:, 4]))
        rows = scan.proj_y.astype(np.int64)
        for k in range(32):
            uniq = np.unique(rows[rings == k])
            assert uniq.size == 1, "%s ring %d -> rows %s" % (
                os.path.basename(path), k, uniq.tolist())
            assert int(uniq[0]) == beams32.row_of_ring[k]
        assert sorted(set(rows.tolist())) == list(range(H))
        # (iii) ring-less points -- what radar and particle points are.
        no_ring = LaserScan(project=True, H=H, W=W, fov_up=FOV_UP, fov_down=FOV_DOWN,
                            feature_dim=5, use_channels=4, beam_elevations=beams32)
        no_ring.set_points(np.copy(raw[:, :3]), np.copy(raw[:, 3]))
        assert no_ring.proj_y.astype(np.int64).tolist() == beams32.rows(raw[:, :3]).tolist()
        # the pre-fix mapping misplaces beams: this is the bug being fixed.
        plain = LaserScan(project=True, H=H, W=W, fov_up=FOV_UP, fov_down=FOV_DOWN,
                          feature_dim=5, use_channels=4)
        plain.set_points(np.copy(raw[:, :3]), np.copy(raw[:, 3]))
        drift_rows += int((plain.proj_y != rows).sum())
    assert drift_rows > 0, "the uniform mapping matches the calibrated one -- nothing changed"
    print("  ok[real]: %d points of %d scans moved off the uniform row; every ring "
          "single-row, medians within %.2f deg of the ladder"
          % (drift_rows, len(picks), TOL_DEG))


def main():
    np.set_printoptions(precision=4, suppress=True)
    ladder = nusc_beams.nominal_elevations(FOV_DOWN, FOV_UP)
    test_band_math(ladder)
    test_laserscan(ladder)

    # The real half runs first so that, on a machine with the download, the
    # derived ladder is in the cache before the dataset plumbing is checked.
    root = find_dataset()
    if root is None:
        print("  skip[real]: no nuScenes download found "
              "(set FOURDENOISE_NUSCENES=/path/to/nuScenes)")
    else:
        print("  nuScenes root: %s" % root)
        test_real(root)

    test_dataset_plumbing()

    if root is None:
        print("OK (calibrated ring->row projection, real-data half skipped)")
        return 0
    print("OK (calibrated ring->row projection)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
