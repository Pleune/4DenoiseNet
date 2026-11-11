"""Guard the ground-plane band used by the vendored snowfall simulator.

The simulator estimates the road plane with RANSAC over a band of candidate
points, then uses the resulting ``|z.w + h| < 0.5`` ground set to fit an
adaptive noise threshold.  Upstream's band was tuned for SeeingThroughFog (an
HDL-64E on a truck): ``z < -1.55 & z > -1.86 - 0.01*x & 10 < x < 70 & |y| < 3``.
That band is wrong for nuScenes in a way that is SILENT and then fatal:

  * it is forward-only with a +-3 m lateral corridor, so it needs the ego to be
    in the middle of a road;
  * its vertical window is ~0.3 m tall with a fixed slope.

Measured over 1553 real keyframes the STF band yields zero candidate points on
32.8% of scans, and on 29 of 86 probed scans RANSAC either threw or returned a
non-downward plane (``h`` reached +3.25 -- a plane ABOVE the sensor).  The
degenerate ground set then crashed ``augment()`` with ``TypeError: expected
non-empty vector for x`` from ``np.polyfit``.

These tests encode the numeric findings on a synthetic scan whose ground is a
known plane, so they run without the dataset and without the simulator's heavy
dependencies, and they fail loudly if the band is ever reverted to the STF
geometry.

Run:  python3 tools/tests/test_snowfall_ground.py
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
THIRD_PARTY = os.path.join(REPO, "third_party")
sys.path.insert(0, os.path.join(THIRD_PARTY, "LiDAR_snow_sim"))
sys.path.insert(0, THIRD_PARTY)

from wet_ground.planes import (          # noqa: E402
    GROUND_BAND_DZ, GROUND_BAND_X, GROUND_SENSOR_HEIGHT, calculate_plane,
    set_ground_band)


def make_scan(n_ground=9000, n_offground=6000, slope=(0.002, -0.001),
              height=-1.84, seed=0):
    """A scan with a known sloped ground plane plus off-ground clutter.

    The plane is ``z = height + slope . (x, y)``; ``calculate_plane`` returns
    ``(w, h)`` with ``w`` the normal and the plane given by ``z.w + h = 0``.
    """
    rng = np.random.default_rng(seed)
    # ground: a wide, spread-out disc so RANSAC has real structure to find
    radius = rng.uniform(2.0, 45.0, n_ground)
    theta = rng.uniform(-np.pi, np.pi, n_ground)
    x = radius * np.cos(theta)
    y = radius * np.sin(theta)
    z = height + slope[0] * x + slope[1] * y + rng.normal(0, 0.02, n_ground)
    ground = np.stack([x, y, z, rng.integers(0, 256, n_ground).astype(np.float32),
                       (np.arange(n_ground) % 32).astype(np.float32)], axis=1)
    # off-ground: walls/vegetation well outside any sane ground band
    x2 = rng.uniform(-40.0, 40.0, n_offground)
    y2 = rng.uniform(-40.0, 40.0, n_offground)
    z2 = rng.uniform(-8.0, 12.0, n_offground)
    clutter = np.stack([x2, y2, z2, rng.integers(0, 256, n_offground).astype(np.float32),
                        (np.arange(n_offground) % 32).astype(np.float32)], axis=1)
    return np.concatenate([ground, clutter], axis=0)


def ground_set_size(scan, w, h, tol=0.5):
    return int((np.abs(scan[:, :3] @ np.asarray(w, float) + h) < tol).sum())


def check_known_plane():
    """The band must recover a known plane on a scan with plenty of ground."""
    scan = make_scan()
    w, h = calculate_plane(scan)
    w = np.asarray(w, float)
    assert abs(w[2] + 1.0) < 0.05, "plane normal not downward: %r" % (w,)
    assert np.all(np.isfinite(w)) and np.isfinite(h), "non-finite plane: %r %r" % (w, h)
    # h is the plane's offset in `z.w + h = 0`, with the fitted normal
    # w = (c0, c1, -1)/|.|, so for z = -1.84 + slope.(x, y) the offset is
    # h = c2/|.| ~= -1.84 (the sensor height, negated).
    assert abs(h + 1.84) < 0.25, "fitted offset %.3f, expected about -1.84" % h
    n = ground_set_size(scan, w, h)
    assert n > 5000, "ground set too small: %d of %d" % (n, len(scan))
    print("  ok: known plane recovered w=%s h=%.3f ground=%d/%d"
          % (np.round(w, 3), h, n, len(scan)))


def check_band_is_not_stf():
    """The STF band must NOT be what is in effect.

    The STF band is forward-only (x in 10..70) with a +-3 m lateral corridor.
    A 360-degree sensor's ground surrounds the origin, so the active band must
    keep points at BOTH signs of y and at ranges the STF band drops.
    """
    scan = make_scan()
    z_lo = GROUND_SENSOR_HEIGHT + GROUND_BAND_DZ[0]
    z_hi = GROUND_SENSOR_HEIGHT + GROUND_BAND_DZ[1]
    keep = ((scan[:, 2] > z_lo) & (scan[:, 2] < z_hi) &
            (scan[:, 0] > GROUND_BAND_X[0]) & (scan[:, 0] < GROUND_BAND_X[1]))
    kept = scan[keep]
    assert len(kept) > 1000, "band keeps almost nothing: %d" % len(kept)
    assert (kept[:, 1] > 0).any() and (kept[:, 1] < 0).any(), \
        "band has a lateral corridor; a 360-degree sensor needs spread in y"
    # no lateral limit is applied at all
    assert np.abs(kept[:, 1]).max() > 10.0, \
        "band still restricts lateral extent (max |y| = %.2f)" % np.abs(kept[:, 1]).max()
    assert GROUND_BAND_X[0] < 10.0, \
        "band starts at x=%.1f; near-range ground is lost" % GROUND_BAND_X[0]
    stf = ((scan[:, 2] < -1.55) & (scan[:, 2] > -1.86 - 0.01 * scan[:, 0]) &
           (scan[:, 0] > 10) & (scan[:, 0] < 70) & (np.abs(scan[:, 1]) < 3))
    assert int(stf.sum()) < len(kept), "STF band would keep at least as much"
    print("  ok: band is 360-degree (|y| up to %.1f), keeps %d vs STF's %d"
          % (np.abs(kept[:, 1]).max(), len(kept), int(stf.sum())))


def check_degenerate_scan_is_reported_not_crashed():
    """A scan with no ground must produce a sane error signal, not a plane.

    ``calculate_plane`` returns a fallback; the point of the guard is that the
    value is a DOWNWARD normal, because a caller selects ground with
    ``|z.w + h| < 0.5`` and an upward normal would select the sky.
    """
    scan = make_scan()
    # keep only the clutter, i.e. everything far from the road plane, so the
    # band has candidates that are not ground at all
    scan = scan[scan[:, 2] > 5.0]
    assert len(scan) > 0
    w, h = calculate_plane(scan)
    w = np.asarray(w, float)
    assert w[2] < 0, "degenerate fallback returned an upward normal: %r" % (w,)
    print("  ok: degenerate scan -> downward fallback w=%s" % np.round(w, 3))


def check_override_works():
    """set_ground_band() must change the band, and restore it."""
    scan = make_scan()

    def candidates(sensor_height, dz, x_range):
        set_ground_band(sensor_height=sensor_height, dz=dz, x_range=x_range)
        lo = sensor_height + dz[0]
        hi = sensor_height + dz[1]
        return int(((scan[:, 2] > lo) & (scan[:, 2] < hi) &
                    (scan[:, 0] > x_range[0]) & (scan[:, 0] < x_range[1])).sum())

    try:
        default = candidates(-1.84, (-0.6, 0.2), (3.0, 50.0))
        # a window that does not contain the road plane at z=-1.84 at all
        shifted = candidates(-0.5, (-0.2, 0.2), (1.0, 20.0))
        assert shifted != default, "override did not take effect"
        assert shifted * 4 < default, \
            "override barely changed the band (%d vs %d)" % (shifted, default)
        set_ground_band(sensor_height=-0.5, dz=(-0.2, 0.2), x_range=(1.0, 20.0))
        w, h = calculate_plane(scan)
        assert np.all(np.isfinite(w)), "override broke the fit"
    finally:
        set_ground_band(sensor_height=-1.84, dz=(-0.6, 0.2), x_range=(3.0, 50.0))
    w2, h2 = calculate_plane(scan)
    assert abs(np.asarray(w2, float)[2] + 1.0) < 0.05, "restore failed"
    print("  ok: set_ground_band() overrides and restores")


def main():
    print("checking the vendored ground-plane band")
    check_known_plane()
    check_band_is_not_stf()
    check_degenerate_scan_is_reported_not_crashed()
    check_override_works()
    print("\nSNOWFALL GROUND OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
