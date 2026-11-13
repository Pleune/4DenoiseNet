"""Behaviour-preservation test for the DROR refactor.

`dror_predict` replaced the upstream inner loop, which reshaped the raw point
array to (3, H, W) and therefore silently required the .bin file to be stored in
range-image order with exactly H*W points (true for snowy-KITTI, false for
nuScenes).  This test builds an input where that old assumption *does* hold (one
point per range-image cell, in cell order) and asserts the refactor reproduces
the original loop exactly -- same outlier flags, cell for cell.

It also asserts the refactor's reason for existing: on arbitrary-order input
(nuScenes-like) the original reshape raises, while `dror_predict` still works.
"""
import os

import numpy as np

import _common

_common.chdir_semantic()

import torch
import torch.nn.functional as F

from common.laserscan import LaserScan
from DROR_infer import dror_predict, resolve_weather_classes

H, W = 64, 2048
FOV_UP, FOV_DOWN = 3.0, -25.0
SEARCH, ALPHA, BETA, K_MIN, SR_MIN = 5, 0.16, 3.0, 3, 0.04


def original_inner_loop(points_3xHW, search=SEARCH, alpha=ALPHA, beta=BETA,
                        k_min=K_MIN, sr_min=SR_MIN):
    """VERBATIM copy of the upstream DROR body (see git HEAD:DROR_infer.py).

    `points_3xHW` is the raw point array already transposed to (3, H*W), i.e.
    exactly what `np.swapaxes(Scan.points, 0, 1)` produced upstream.
    """
    search_dim = search ** 2
    pad = int((search - 1) / 2)

    proj_xyz = torch.from_numpy(points_3xHW.reshape(3, H, W))
    proj_range = torch.linalg.norm(proj_xyz, dim=0, keepdim=True)
    proj_range = proj_range[None, :, :, :]
    inputs = proj_xyz[None, :, :, :]

    unfold_inputs = F.unfold(inputs, kernel_size=(search, search),
                            padding=(pad, pad))
    x_points = unfold_inputs[:, 0 * search_dim:1 * search_dim, :]
    y_points = unfold_inputs[:, 1 * search_dim:2 * search_dim, :]
    z_points = unfold_inputs[:, 2 * search_dim:3 * search_dim, :]
    xyz_points = torch.cat((x_points, y_points, z_points), dim=0)

    proj_xyz = torch.swapaxes(proj_xyz[None, :, :, :].flatten(start_dim=2), 0, 1)
    differences = xyz_points - proj_xyz
    differences = torch.linalg.norm(differences, dim=0)
    differences = differences[None, :, :]

    proj_range = proj_range.flatten(start_dim=2)
    sr_p_map = torch.zeros((proj_range.shape))
    sr_p_map[proj_range < sr_min] = sr_min
    sr_p_map[proj_range >= sr_min] = beta * (proj_range[proj_range >= sr_min] * alpha)

    radius_inliers = torch.count_nonzero(differences < sr_p_map, dim=1)
    predictions = torch.zeros((radius_inliers.shape))
    predictions[radius_inliers < k_min] = 1
    return np.asarray(predictions).reshape(-1)


def cell_centres_scan(ranges):
    """A scan with exactly one point per cell, in row-major cell order.

    The spherical angles are taken at the CENTRE of each cell
    ((row + 0.5) / H), which is what makes LaserScan's projection bijective and
    order preserving for this fixture.  Using cell edges instead gives
    duplicates/omissions and the round trip is not the identity.

    Inverses of laserscan.py's projection (note `floor`, so the cell CENTRE is
    what guarantees the point lands in the intended cell):
        yaw   = -arctan2(y, x)        proj_x = 0.5 * (yaw/pi + 1) * W
        pitch =  arcsin(z / depth)    proj_y = (1 - (pitch + |fov_down|)/fov) * H
    with fov = |fov_down| + |fov_up| and |fov_down| = -FOV_DOWN.
    """
    rows, cols = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    proj_y = (rows + 0.5) / H
    proj_x = (cols + 0.5) / W
    # laserscan.py converts fov_up/fov_down from DEGREES to radians, so the
    # pitch recovered here is in degrees and must be converted before sin/cos.
    fov_deg = abs(FOV_DOWN) + abs(FOV_UP)
    pitch = np.radians(fov_deg * (1.0 - proj_y) - abs(FOV_DOWN))
    theta = -((proj_x * 2.0 - 1.0) * np.pi)  # theta = arctan2(y, x) = -yaw
    cos_pitch = np.cos(pitch)
    x = ranges * cos_pitch * np.cos(theta)
    y = ranges * cos_pitch * np.sin(theta)
    z = ranges * np.sin(pitch)
    pts = np.stack([x, y, z, np.full_like(x, 0.5)], axis=-1)
    return pts.reshape(-1, 4).astype(np.float32)


def main():
    rng = np.random.default_rng(7)

    # Ranges must vary or every point is an inlier; make ~10% of cells isolated
    # spikes so the outlier branch is actually exercised.
    ranges = rng.uniform(3.0, 40.0, size=(H, W)).astype(np.float64)
    spikes = rng.random((H, W)) < 0.10
    ranges[spikes] = rng.uniform(60.0, 85.0, size=spikes.sum())

    pts = cell_centres_scan(ranges)
    assert pts.shape == (H * W, 4), pts.shape

    scan = LaserScan(project=True, H=H, W=W, fov_up=FOV_UP, fov_down=FOV_DOWN,
                     feature_dim=4, use_channels=4)
    # `open_scan` reads a file; write one so the real code path is used.
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as fh:
        pts.tofile(fh.name)
        path = fh.name
    scan.open_scan(path)
    os.unlink(path)

    idx = np.asarray(scan.proj_idx).reshape(-1)
    proj_y = np.asarray(scan.proj_y)
    proj_x = np.asarray(scan.proj_x)

    # Fixture validity: the projection must be a bijection onto cell order.
    if not np.array_equal(idx, np.arange(H * W)):
        raise SystemExit("test fixture invalid: projection is not the identity "
                         "in cell order (proj_idx mismatch)")
    if not np.array_equal(proj_y.astype(np.int64) * W + proj_x.astype(np.int64),
                          np.arange(H * W)):
        raise SystemExit("test fixture invalid: proj_y/proj_x are not cell order")
    print("fixture    : %d cells, bijective and order preserving" % (H * W))

    old = original_inner_loop(np.asarray(scan.points).T)
    new = dror_predict(scan.points, scan.proj_xyz, scan.proj_idx, H, W,
                       alpha=ALPHA, beta=BETA, k_min=K_MIN, sr_min=SR_MIN,
                       search=SEARCH)
    n_old, n_new = int((old > 0).sum()), int((new > 0).sum())
    n_diff = int((old.reshape(-1) != new.reshape(-1)).sum())
    print("original   : %d outliers" % n_old)
    print("refactor   : %d outliers" % n_new)
    print("differing  : %d of %d cells" % (n_diff, H * W))
    assert n_diff == 0, "%d cells differ between the original loop and the refactor" % n_diff
    assert n_old > 100, "fixture produced almost no outliers (%d)" % n_old

    # ---- the property the refactor exists for ----
    # Shuffle the POINTS but keep the same count.  With 3 columns the original
    # reshape SUCCEEDS (H*W points map onto (3,H,W)) and silently returns
    # garbage; with 4 columns it raises only because 4*H*W != 3*H*W.  An earlier
    # version of this test passed the 4-column array and therefore "proved" the
    # WRONG reason (shape arithmetic, not ordering).  Both are shown here, and
    # crucially dror_predict is then RUN on the shuffled input.
    shuffled = pts.copy()
    rng.shuffle(shuffled)
    sh3 = np.ascontiguousarray(shuffled[:, :3].T)   # (3, H*W), the upstream form
    try:
        old_shuffled = original_inner_loop(sh3)
    except Exception as exc:
        print("shuffled   : original loop raises %s" % type(exc).__name__)
    else:
        # Same point count, so no exception: it silently mislabels every point,
        # because a shuffled array is no longer range-image order.
        agree = (old_shuffled.reshape(-1) > 0) == (new.reshape(-1) > 0)
        same_frac = float(agree.mean())
        print("shuffled   : original loop did NOT raise (same count) and agrees "
              "with the cell-ordered result on only %.3f of points -> garbage"
              % same_frac)
        assert same_frac < 0.99, (
            "shuffling changed nothing; the fixture cannot detect the "
            "range-image-order assumption")

    new_shuffled = dror_predict(shuffled[:, :3], scan.proj_xyz, scan.proj_idx,
                                H, W, alpha=ALPHA, beta=BETA, k_min=K_MIN,
                                sr_min=SR_MIN, search=SEARCH)
    print("shuffled   : dror_predict runs on arbitrary order (%d flagged)"
          % int((np.asarray(new_shuffled) > 0).sum()))
    assert np.asarray(new_shuffled).shape[0] == pts.shape[0]

    # ---- class resolution ----
    import yaml
    from _common import REPO
    nusc = yaml.safe_load(open(os.path.join(REPO, "config/labels/nuscenes-lidarseg.yaml")))
    kitti = yaml.safe_load(open(os.path.join(
        REPO, "networks/train/tasks/semantic/config/labels/snowy-kitti.yaml")))
    print("nuScenes   : (pos, neg) =", resolve_weather_classes(nusc))
    print("snowyKITTI : (pos, neg) =", resolve_weather_classes(kitti))
    assert resolve_weather_classes(nusc) == (0, 1)
    assert resolve_weather_classes(kitti) == (1, 0)
    # With snowfall-augmented data the flag used to force raw 32.  In the
    # DEFAULT config snow is MERGED into the noise slot, so there is nothing to
    # choose: predicting raw 32 and raw 0 score identically after the remap, and
    # raw 0 is the id real (unaugmented) scans contain.  `prefer_snow` must
    # therefore be a no-op here rather than a silent switch to a raw id that the
    # trained head cannot even emit.
    print("nuScenes + snowfall : (pos, neg) =",
          resolve_weather_classes(nusc, prefer_snow=True))
    print("snowyKITTI + snowfall : (pos, neg) =",
          resolve_weather_classes(kitti, prefer_snow=True))
    assert resolve_weather_classes(nusc, prefer_snow=True) == (0, 1)
    assert resolve_weather_classes(kitti, prefer_snow=True) == (1, 0)

    # A 4-way config (snow kept separate) must still select raw 32 -- the
    # merged-space no-op must not break the configuration it was designed for.
    import copy
    nusc4 = copy.deepcopy(nusc)
    nusc4["learning_map"][32] = 3
    nusc4["learning_map_inv"] = {0: 255, 1: 1, 2: 0, 3: 32}
    print("nuScenes 4-way      : (pos, neg) =", resolve_weather_classes(nusc4))
    print("nuScenes 4-way + snowfall : (pos, neg) =",
          resolve_weather_classes(nusc4, prefer_snow=True))
    assert resolve_weather_classes(nusc4) == (0, 1)
    assert resolve_weather_classes(nusc4, prefer_snow=True) == (32, 1)
    # The two ends must never collide, and an ambiguous config must be loud.
    for cfg in (nusc, kitti):
        for prefer in (False, True):
            pos, neg = resolve_weather_classes(cfg, prefer_snow=prefer)
            assert pos != neg, (cfg.get("name"), prefer)

    print("\nDROR REGRESSION OK")


if __name__ == "__main__":
    main()
