#!/usr/bin/env python3
"""Beam fill: every lidar pixel sees a velocity, but only a measured one.

A radar beam is a few degrees wide, so a single return covers an angular
FOOTPRINT, not one pixel, and the sparse radar raster leaves most lidar pixels
with velocity 0 -- indistinguishable from "approaching at 0 m/s".  ``beam_fill``
spreads each return's radial velocity over that footprint, gated on the lidar
depth of the target cell so the velocity cannot bleed onto a wall standing
behind the car the beam actually hit.

This test checks the fill against a brute-force reference written as plain
pixel loops: same eligibility rule, same wrap convention, so a vectorisation
change cannot silently alter the semantics.  numpy only, no dataset, no GPU.
"""
import os
import sys

import numpy as np

import _common as C

FAILED = []


def check(name, fn):
    try:
        fn()
    except AssertionError as exc:
        FAILED.append((name, str(exc)))
        print("  FAIL: {}: {}".format(name, exc))
    except Exception as exc:  # noqa: BLE001 - report, do not abort the file
        FAILED.append((name, "{}: {}".format(type(exc).__name__, exc)))
        print("  ERROR: {}: {}".format(name, exc))
    else:
        print("  ok: {}".format(name))


def load_radar():
    sys.path.insert(0, C.SEMANTIC)
    from dataset.nuscenes import radar
    return radar


def reference_fill(value_img, mask_img, lidar_depth, return_depth_img=None,
                   radius=2, depth_tol=2.5):
    """Slow pixel-loop reference for radar.beam_fill (test-only).

    Deliberately written the long way round: target cell (i, j) collects every
    measured source within `radius` rows/cols -- rows clipped, columns wrapping
    because azimuth is periodic -- whose depth gate passes, and takes their
    MEAN.  Averaging (rather than last-writer-wins) is what makes the real
    implementation order-independent, so this reference is too.
    """
    H, W = value_img.shape
    out_value = np.where(mask_img > 0.0, value_img, 0.0).astype(np.float32)
    out_mask = np.where(mask_img > 0.0, 1.0, 0.0).astype(np.float32)
    src_depth = lidar_depth if return_depth_img is None else return_depth_img
    for i in range(H):
        for j in range(W):
            if mask_img[i, j] > 0.0 or lidar_depth[i, j] <= 0.0:
                continue
            vals = []
            for dr in range(-radius, radius + 1):
                for dc in range(-radius, radius + 1):
                    if dr == 0 and dc == 0:
                        continue
                    si, sj = i + dr, (j + dc) % W
                    if si < 0 or si >= H or mask_img[si, sj] <= 0.0:
                        continue
                    if src_depth[si, sj] <= 0.0:
                        continue
                    if abs(float(lidar_depth[i, j]) - float(src_depth[si, sj])) \
                            > depth_tol:
                        continue
                    vals.append(float(value_img[si, sj]))
            if vals:
                out_value[i, j] = np.mean(vals)
                out_mask[i, j] = 0.5
    return out_value, out_mask


def grid(H=8, W=16):
    return (np.zeros((H, W), np.float32), np.zeros((H, W), np.float32),
            np.zeros((H, W), np.float32))


def check_single_return_footprint():
    """One return must cover the (2r+1)^2 angular cells around it."""
    radar = load_radar()
    value, mask, depth = grid()
    value[3, 5] = 3.0
    mask[3, 5] = 1.0
    depth[:] = 10.0                      # flat scene: the gate never bites
    out_value, out_mask = radar.beam_fill(value, mask, depth, radius=2,
                                          depth_tol=2.5)

    want_rows = range(1, 6)               # 3 +/- 2
    want_cols = range(3, 8)               # 5 +/- 2
    for i in want_rows:
        for j in want_cols:
            tag = "cell ({},{})".format(i, j)
            assert out_value[i, j] == 3.0, "{}: velocity {!r}, want 3.0".format(
                tag, out_value[i, j])
            assert out_mask[i, j] == (1.0 if (i, j) == (3, 5) else 0.5), \
                "{}: valid {!r}".format(tag, out_mask[i, j])
    # Outside the footprint nothing appears.
    assert out_mask[0, 5] == 0.0 and out_value[0, 5] == 0.0, \
        "row 0 is 3 rows away and must stay empty"
    assert out_mask[3, 9] == 0.0, "col 9 is 4 columns away and must stay empty"
    assert set(np.unique(out_mask)) <= {0.0, 0.5, 1.0}, \
        "radar_valid must be exactly {0.0, 0.5, 1.0}, got {}".format(
            np.unique(out_mask))
    assert out_mask.dtype == np.float32 and out_value.dtype == np.float32, \
        "fill must stay float32 like every other radar channel"


def check_depth_gate_stops_bleeding():
    """A farther cell inside the footprint must NOT inherit the velocity."""
    radar = load_radar()
    value, mask, depth = grid()
    value[3, 5] = 3.0
    mask[3, 5] = 1.0
    depth[:] = 10.0
    depth[3, 7] = 13.0                   # 3 m behind the car, tol 2.5 -> blocked
    depth[3, 6] = 12.0                   # 2 m behind, inside tol -> filled
    depth[2, 4] = 0.0                    # no lidar measurement -> blocked
    out_value, out_mask = radar.beam_fill(value, mask, depth, radius=2,
                                          depth_tol=2.5)
    assert out_mask[3, 7] == 0.0 and out_value[3, 7] == 0.0, \
        "velocity bled onto a cell 3 m behind the return (tol 2.5)"
    assert out_mask[3, 6] == 0.5 and out_value[3, 6] == 3.0, \
        "a cell 2 m behind the return is inside the tolerance and must fill"
    assert out_mask[2, 4] == 0.0, "a cell the lidar did not measure must stay 0"
    assert out_mask[3, 5] == 1.0 and out_value[3, 5] == 3.0, \
        "the measured cell is never gated -- it IS the measurement"


def check_return_depth_is_the_gate_reference():
    """`return_depth_img` gates on the RETURN's depth, not the source pixel's."""
    radar = load_radar()
    value, mask, depth = grid()
    value[4, 4] = -2.0
    mask[4, 4] = 1.0
    depth[:] = 20.0                      # the lidar pixel of the return itself
    rd = np.zeros_like(depth)
    rd[4, 4] = 6.0                       # the beam actually hit at 6 m
    depth[4, 5] = 6.5                    # the wall right behind the return
    depth[4, 6] = 30.0                   # a building far behind it
    out_value, out_mask = radar.beam_fill(value, mask, depth,
                                          return_depth_img=rd, radius=2,
                                          depth_tol=2.5)
    assert out_value[4, 5] == -2.0 and out_mask[4, 5] == 0.5, \
        "the cell at the return's own depth must fill"
    assert out_mask[4, 6] == 0.0, \
        "gate used the lidar depth of the SOURCE cell instead of the return's"
    # Without return_depth_img the source cell's lidar depth is the reference.
    out_value2, out_mask2 = radar.beam_fill(value, mask, depth, radius=2,
                                            depth_tol=2.5)
    assert out_mask2[4, 5] == 0.0 and out_mask2[4, 6] == 0.0, \
        "with no return depth, the source's lidar depth (20 m) must gate"


def check_matches_pixel_loop_reference():
    """The vectorised fill must equal the brute-force fill, cell by cell."""
    radar = load_radar()
    rng = np.random.RandomState(11)
    H, W = 24, 40
    for trial in range(4):
        value = np.zeros((H, W), np.float32)
        mask = np.zeros((H, W), np.float32)
        lidar = np.zeros((H, W), np.float32)
        rd = np.zeros((H, W), np.float32)
        n = 25 + trial * 9
        rows = rng.randint(0, H, n)
        cols = rng.randint(0, W, n)
        for r, c in zip(rows, cols):
            value[r, c] = float(rng.uniform(-8.0, 8.0))
            mask[r, c] = 1.0
            rd[r, c] = float(rng.uniform(2.0, 60.0))
        # Depth field with hard steps, plus unmeasured cells.
        lidar[:] = np.round(rng.uniform(2.0, 60.0) * 0.2) * 5.0 + rd * 0.0
        lidar[rng.rand(H, W) < 0.15] = 0.0
        radius = 1 + (trial % 2)
        got_v, got_m = radar.beam_fill(value, mask, lidar,
                                       return_depth_img=rd, radius=radius,
                                       depth_tol=2.5)
        exp_v, exp_m = reference_fill(value, mask, lidar, return_depth_img=rd,
                                      radius=radius, depth_tol=2.5)
        assert np.array_equal(got_m, exp_m), \
            "trial {}: radar_valid grid differs from the pixel-loop reference " \
            "in {} cells".format(trial, int((got_m != exp_m).sum()))
        assert np.allclose(got_v, exp_v, rtol=1e-5, atol=1e-5), \
            "trial {}: filled velocity differs from the reference (max " \
            "{:.6f})".format(trial, float(np.abs(got_v - exp_v).max()))


def check_order_independent_and_mean_of_sources():
    """Two beams overlapping one cell must average, whatever the insertion order."""
    radar = load_radar()
    value, mask, depth = grid(H=8, W=8)
    value[2, 2] = 4.0
    value[2, 4] = -1.0
    mask[2, 2] = mask[2, 4] = 1.0
    depth[:] = 10.0
    a_v, a_m = radar.beam_fill(value, mask, depth, radius=2, depth_tol=2.5)
    # Same scene, returns written in the opposite order.
    value2, mask2, depth2 = grid(H=8, W=8)
    value2[2, 4] = -1.0
    value2[2, 2] = 4.0
    mask2[2, 4] = mask2[2, 2] = 1.0
    depth2[:] = 10.0
    b_v, b_m = radar.beam_fill(value2, mask2, depth2, radius=2, depth_tol=2.5)
    assert np.array_equal(a_v, b_v) and np.array_equal(a_m, b_m), \
        "fill depends on the order the returns were written"
    assert a_v[2, 3] == 1.5, "cell (2,3) sees both beams: mean(4.0, -1.0) = 1.5, " \
        "got {}".format(a_v[2, 3])
    assert np.array_equal(a_v, radar.beam_fill(value, mask, depth, radius=2,
                                               depth_tol=2.5)[0]), \
        "fill is not reproducible"


def check_azimuth_wraps_and_elevation_does_not():
    """Azimuth is periodic (the seam is one direction); elevation is not."""
    radar = load_radar()
    value, mask, depth = grid(H=8, W=16)
    value[3, 0] = 5.0
    mask[3, 0] = 1.0
    depth[:] = 10.0
    out_value, out_mask = radar.beam_fill(value, mask, depth, radius=2,
                                          depth_tol=2.5)
    assert out_mask[3, 15] == 0.5 and out_value[3, 15] == 5.0, \
        "the azimuth seam must wrap -- col 15 and col 0 are the same direction"
    assert out_mask[0, 0] == 0.0, \
        "row 0 is 3 beams away in ELEVATION and must not wrap"
    assert out_mask[7, 0] == 0.0


def check_empty_and_degenerate_inputs():
    radar = load_radar()
    value, mask, depth = grid()
    v, m = radar.beam_fill(value, mask, depth)
    assert np.all(v == 0.0) and np.all(m == 0.0), "an empty raster fills nothing"
    value[2, 2] = 1.0
    mask[2, 2] = 1.0
    v, m = radar.beam_fill(value, mask, depth, radius=0)
    assert m[2, 2] == 1.0 and np.count_nonzero(m) == 1, \
        "radius=0 must pass the measurement through with no fill"
    v, m = radar.beam_fill(np.zeros((0, 4), np.float32), np.zeros((0, 4), np.float32),
                           np.zeros((0, 4), np.float32))
    assert v.shape == (0, 4) and m.shape == (0, 4), "H=0 must not crash"


def check_project_radar_depth_channel():
    """`with_depth` gives the per-cell nearest return depth for the gate."""
    radar = load_radar()
    H, W = 32, 64
    points = np.zeros((len(radar.RADAR_FIELDS), 2), np.float64)
    # Two returns at the same bearing, 10 m and 25 m out.
    for k, d in enumerate((10.0, 25.0)):
        points[radar.COL_X, k] = d
        points[radar.COL_Y, k] = 0.0
        points[radar.COL_Z, k] = 0.0
        points[radar.COL_RCS, k] = 5.0 if d == 25.0 else 1.0
        points[radar.COL_VX_COMP, k] = 2.0
        points[radar.COL_VY_COMP, k] = 0.0
    out = radar.project_radar(points, H, W, 10.0, -10.0, with_depth=True)
    assert len(out) == 4, "with_depth must append the depth array, got {}".format(
        len(out))
    rcs, vel, mask, depth = out
    assert mask.sum() == 1, "both returns share one cell: {}".format(mask.sum())
    assert depth[int(mask.argmax() // W), int(mask.argmax() % W)] == 10.0, \
        "the gate needs the NEAREST return depth (10 m), got {}".format(depth.max())
    assert len(radar.project_radar(points, H, W, 10.0, -10.0)) == 3, \
        "the default call must keep its 3-array contract (existing readers)"


def main():
    checks = [
        ("single_return_footprint", check_single_return_footprint),
        ("depth_gate_stops_bleeding", check_depth_gate_stops_bleeding),
        ("return_depth_is_gate_reference", check_return_depth_is_the_gate_reference),
        ("matches_pixel_loop_reference", check_matches_pixel_loop_reference),
        ("order_independent_mean_of_sources",
         check_order_independent_and_mean_of_sources),
        ("azimuth_wraps_elevation_does_not",
         check_azimuth_wraps_and_elevation_does_not),
        ("empty_and_degenerate_inputs", check_empty_and_degenerate_inputs),
        ("project_radar_depth_channel", check_project_radar_depth_channel),
    ]
    print("beam fill (dataset.nuscenes.radar.beam_fill)")
    for name, fn in checks:
        check(name, fn)
    if FAILED:
        print("\n{} FAILED".format(len(FAILED)))
        for name, msg in FAILED:
            print("  - {}: {}".format(name, msg))
        return 1
    print("\nOK: beam fill spreads velocity over the beam footprint, gated on "
          "lidar depth, matching the pixel-loop reference")
    return 0


if __name__ == "__main__":
    sys.exit(main())
