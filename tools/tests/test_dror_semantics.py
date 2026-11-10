"""DROR must actually denoise on nuScenes-shaped data.

test_dror_regression.py proves the refactor did not change KITTI behaviour, but
that fixture is one-point-per-cell, which is exactly the restricted input class
where the OLD code happened to work.  This test asks the complementary question:
given an arbitrary-order scan with a realistic point budget (the nuScenes case
that used to crash), does DROR flag the sparse off-surface returns and leave the
dense surface returns alone?

The scan is built the way a real lidar sees the world:
  * ~60k points on range-image cell centres -> a dense, well-sampled surface
  * a few % of points jittered far off that surface -> "noise"

Two properties are asserted, both of which the pre-refactor code could not
satisfy on this input (it raised ValueError on the reshape):
  1. it runs at all at this point count / ordering
  2. the flagged fraction tracks the injected noise fraction, and the flag-set
     overlaps the injected noise far above chance
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common  # noqa: F401  (sets up sys.path)
from _common import REPO, SEMANTIC  # noqa: E402

H, W = 32, 1024
FOV_UP, FOV_DOWN = 10.67, -30.67


def make_surface_scan(n_cells=60000, noise_fraction=0.04, seed=7):
    """Return (points (N,4), is_noise (N,)) in SHUFFLED order like real nuScenes.

    Points are placed on cell centres of a smooth analytic surface so the DROR
    radius test sees a genuine neighbourhood (not a single isolated point per
    cell, which is what the regression fixture intentionally uses).
    """
    rng = np.random.default_rng(seed)
    cells = rng.choice(H * W, size=n_cells, replace=True)
    rows, cols = np.divmod(cells, W)
    # cell centres -> yaw/pitch within the HDL-32E FOV
    yaw = -np.pi + (cols + 0.5) / W * 2.0 * np.pi
    pitch = np.radians(FOV_UP) - (rows + 0.5) / H * np.radians(FOV_UP - FOV_DOWN)
    # a smooth ground-ish surface: range grows with pitch magnitude
    rng_m = 12.0 + 30.0 * np.abs(pitch) / np.radians(abs(FOV_DOWN))
    x = rng_m * np.cos(pitch) * np.cos(yaw)
    y = rng_m * np.cos(pitch) * np.sin(yaw)
    z = rng_m * np.sin(pitch)
    # nuScenes .pcd.bin stores Nx5 float32: x, y, z, intensity, ring.  The
    # ring column matters even though the parser drops it -- with feature_dim=5
    # a 4-column file silently truncates to 4/5 of the points.
    ring = (rows % H).astype(np.float32)
    pts = np.stack([x, y, z, np.full_like(x, 0.4), ring], axis=1).astype(np.float32)

    n_noise = int(round(n_cells * noise_fraction))
    noise_idx = rng.choice(n_cells, size=n_noise, replace=False)
    # push the noise points off-surface: large radial jitter
    pts[noise_idx, :3] += rng.normal(0.0, 6.0, size=(n_noise, 3)).astype(np.float32)
    is_noise = np.zeros(n_cells, dtype=bool)
    is_noise[noise_idx] = True

    order = rng.permutation(n_cells)  # arbitrary order: the nuScenes case
    return pts[order], is_noise[order]


def dror_flags(points):
    """Run the refactored dror_predict exactly as DROR_infer.py calls it."""
    import tempfile

    from common.laserscan import LaserScan
    from common.dataset_paths import resolve_sensor
    import yaml

    with open(os.path.join(REPO, "config", "labels",
                          "nuscenes-lidarseg.yaml")) as f:
        cfg = yaml.safe_load(f)
    hh, ww, fov_up, fov_down = resolve_sensor(cfg)
    scan = LaserScan(project=True, H=hh, W=ww, fov_up=fov_up,
                     fov_down=fov_down, feature_dim=5, use_channels=4)
    # `open_scan` reads a file, so round-trip through one, exactly like
    # DROR_infer.py does with a real keyframe.
    with tempfile.NamedTemporaryFile(suffix=".pcd.bin", delete=False) as fh:
        bin_path = fh.name
    try:
        points.astype(np.float32).tofile(bin_path)
        scan.open_scan(bin_path)
    finally:
        os.unlink(bin_path)

    import importlib
    sys.path.insert(0, SEMANTIC)
    dror = importlib.import_module("DROR_infer")
    proj_xyz = dror.torch.from_numpy(
        np.ascontiguousarray(scan.proj_xyz))
    preds = dror.dror_predict(
        scan.points, proj_xyz, scan.proj_idx, hh, ww)
    return np.asarray(preds).reshape(-1).astype(bool)


def main():
    points, is_noise = make_surface_scan()
    assert len(points) == 60000, len(points)
    assert points.shape[1] == 5, points.shape

    flags = dror_flags(points)
    assert flags.shape == is_noise.shape, (flags.shape, is_noise.shape)

    n_flag = int(flags.sum())
    n_noise = int(is_noise.sum())
    tp = int((flags & is_noise).sum())
    precision = tp / max(n_flag, 1)
    recall = tp / max(n_noise, 1)
    chance = n_noise / len(points)

    print("  points=%d  injected_noise=%d (%.1f pct)  flagged=%d (%.1f pct)"
          % (len(points), n_noise, 100.0 * chance, n_flag,
             100.0 * n_flag / len(points)))
    print("  precision=%.3f  recall=%.3f  chance=%.3f"
          % (precision, recall, chance))

    # (1) it runs on arbitrary-order, 60k-point input at all
    assert n_flag > 0, "DROR flagged nothing; the whole scan looks like surface"

    # (2) the flagged set is enriched for the injected noise far above chance.
    #     DROR is a local-radius filter, not a ground-truth detector, so we do
    #     not demand precision 1.0; we demand it beat random by a wide margin.
    assert precision > 5.0 * chance, \
        ("flagged points are not enriched for real noise: precision %.3f vs "
         "chance %.3f -- DROR neighbourhoods are probably wrong" % (precision, chance))
    assert recall > 0.10, \
        ("DROR recovered almost none of the injected noise: recall %.3f" % recall)

    # A neighbourhood bug that made every point look isolated would flag
    # everything; one that made everything look surrounded would flag nothing.
    assert n_flag < len(points), "DROR flagged every point (isolation bug)"
    print("  ok: DROR denoises nuScenes-shaped scans (arbitrary order, 60k pts)")

    # (3) DIRECTION of the written ids.  Every earlier check only looked at
    #     which points DROR flags; the WRITE mapping (flagged -> positive raw
    #     id, else negative) was untested, so inverting np.where(pos, neg)
    #     would still have emitted values in {0,1} and passed.  This is exactly
    #     the nuScenes-vs-KITTI orientation the migration had to get right.
    import importlib
    sys.path.insert(0, SEMANTIC)
    dror = importlib.import_module("DROR_infer")
    import yaml
    cfg = yaml.safe_load(open(os.path.join(
        REPO, "config", "labels", "nuscenes-lidarseg.yaml")))
    pos_raw, neg_raw = dror.resolve_weather_classes(cfg)
    assert (pos_raw, neg_raw) == (0, 1), (pos_raw, neg_raw)
    written = np.asarray(dror.apply_weather_mask(
        np.array([True, False]), pos_raw, neg_raw))
    assert written.tolist() == [pos_raw, neg_raw] == [0, 1], written
    # and the KITTI orientation is the reverse (snow = raw 1 = positive)
    kcfg = yaml.safe_load(open(os.path.join(REPO, "networks/train/tasks/"
        "semantic/config/labels/snowy-kitti.yaml")))
    kpos, kneg = dror.resolve_weather_classes(kcfg)
    kwritten = np.asarray(dror.apply_weather_mask(
        np.array([True, False]), kpos, kneg))
    assert (kpos, kneg) == (1, 0) and kwritten.tolist() == [1, 0], kwritten
    print("  ok: write direction noise/snow -> raw %d (nuScenes), raw %d (KITTI)"
          % (pos_raw, kpos))


if __name__ == "__main__":
    main()
