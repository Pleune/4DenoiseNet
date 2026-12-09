#!/usr/bin/env python3
"""Radar hit dilation: a return covers a beam footprint, not one pixel.

A radar beam is degrees wide, so a single return lands in ONE cell of the
64 x 1920 range image and the neighbourhood reads "nothing there".  The
``sensor.radar_dilate_az_px`` / ``radar_dilate_row_px`` keys spread every hit
over an ELLIPTICAL kernel -- wide along azimuth (the beam width), narrow along
the other axis -- and fill each covered cell with the MEAN of the original hit
values inside the kernel.  Three properties matter and are checked here against
a brute-force pixel-loop reference:

  1. azimuth WRAPS (column 0 and column W-1 are the same bearing, so a return at
     the +-pi seam must dilate across the seam) while the row axis does NOT;
  2. the EMPTY-CELL CONSTANT is untouched -- normalization happens before
     rasterization (``_radar_occupancy_background`` / the ``img_means``
     constants), so dilating must spread already-normalized values and must
     never renormalize, otherwise every background pixel of the run shifts;
  3. dilation OFF (``az_px = 0``) is the exact identity, so a config without the
     key trains byte-for-byte what it trained before the feature existed.

numpy only: no dataset, no torch forward, no GPU.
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
  except Exception as exc:                       # noqa: BLE001 - test harness
    FAILED.append((name, "{}: {}".format(type(exc).__name__, exc)))
    print("  ERROR: {}: {}".format(name, exc))
  else:
    print("  ok: {}".format(name))


def load_ts_radar():
  sys.path.insert(0, C.SEMANTIC)
  from dataset.mantruckscenes import radar_image
  return radar_image


def reference(value, hit, az, row):
  """Slow pixel-loop reference for ``dilate_hits`` (test-only, deliberately long).

    * kernel ``{(dx, dy) : (dx/az)^2 + (dy/row)^2 <= 1}`` with ``dx`` on the
      column axis (WRAPPING) and ``dy`` on the row axis (rows outside the grid
      contribute nothing -- no elevation wrap);
    * a cell is covered when at least one hit sits in its kernel, and then takes
      the MEAN of those hit values; an uncovered cell keeps its own value.
  """
  h, w = value.shape
  out = value.astype(np.float32).copy()
  covered = np.zeros((h, w), dtype=bool)
  for i in range(h):
    for j in range(w):
      total = 0.0
      count = 0
      for dc in range(-az, az + 1):
        for dy in range(-row, row + 1):
          if az and (dc / float(az)) ** 2 + (dy / float(row)) ** 2 > 1.0:
            continue
          si, sj = i + dy, (j + dc) % w
          if si < 0 or si >= h:
            continue
          if hit[si, sj]:
            total += float(value[si, sj])
            count += 1
      if count:
        out[i, j] = np.float32(total / count)
        covered[i, j] = True
  return out, covered


def grid(h, w, background, hits):
  """``(value, hit)`` with ``hits`` = [(row, col, value), ...] on a constant floor."""
  value = np.full((h, w), background, dtype=np.float32)
  hit = np.zeros((h, w), dtype=np.float32)
  for r, c, v in hits:
    value[r, c] = np.float32(v)
    hit[r, c] = 1.0
  return value, hit


def main():
  ts_radar = load_ts_radar()
  H, W = 8, 64
  BG = 0.42                       # stands in for the occupancy/mean constant

  # ------------------------------------------------------------- key resolution
  def check_resolve():
    assert ts_radar.resolve_dilate(0) == (0, 0)
    assert ts_radar.resolve_dilate(0, 5) == (0, 0), "az 0 must mean OFF"
    assert ts_radar.resolve_dilate(None) == (0, 0)
    # the preview default: 19 px of azimuth, 3 rows (19 // DEFAULT_DILATE_ROW_DIV)
    assert ts_radar.DEFAULT_DILATE_ROW_DIV == 6
    assert ts_radar.resolve_dilate(19) == (19, 3), ts_radar.resolve_dilate(19)
    assert ts_radar.resolve_dilate(6) == (6, 1)
    assert ts_radar.resolve_dilate(5) == (5, 1), "row radius floor is 1"
    assert ts_radar.resolve_dilate(19, 0) == (19, 0), "explicit row 0 = horizontal smear"
    assert ts_radar.resolve_dilate(19, 7) == (19, 7)
    for bad in (-1, -19):
      try:
        ts_radar.resolve_dilate(bad)
      except ValueError:
        pass
      else:
        raise AssertionError("negative az radius {} accepted".format(bad))
    try:
      ts_radar.resolve_dilate(4, -2)
    except ValueError:
      pass
    else:
      raise AssertionError("negative row radius accepted")

  # -------------------------------------------------------------- identity
  def check_identity():
    value, hit = grid(H, W, BG, [(3, 5, 0.8), (3, 62, 0.2)])
    out, covered = ts_radar.dilate_hits(value, hit, 0, 0)
    assert np.array_equal(out, value), "radius 0 must be the exact identity"
    assert np.array_equal(covered, hit.astype(bool)), "radius 0 must return the hit mask"

  # --------------------------------------------------------- coverage + wrap
  def check_coverage_and_wrap():
    value, hit = grid(H, W, BG, [(3, 5, 0.8), (3, 62, 0.2)])
    out, covered = ts_radar.dilate_hits(value, hit, az_radius=3, row_radius=1)
    assert int(covered.sum()) > int(hit.sum()), \
        "dilation must cover more cells than the hits themselves ({} vs {})".format(
            int(covered.sum()), int(hit.sum()))
    # elliptical footprint per hit: dy=0 gives 2*az+1 columns, dy=+-1 only dc=0.
    # 2 hits, kernels disjoint -> exactly 2 * (7 + 2) cells.
    assert int(covered.sum()) == 18, (int(covered.sum()), np.argwhere(covered).tolist())
    # azimuth WRAPS: the seam hit at col 62 must reach cols 0 and 1.
    assert covered[3, 0] and covered[3, 1] and covered[3, 59], \
        "no wrap across the azimuth seam: {}".format(np.argwhere(covered[3]).tolist())
    assert not covered[3, 9], "wrap must stop at the kernel edge"
    assert not covered[3, 58], "wrap must stop on the other side of the seam"
    # the row axis does NOT wrap: a row-3 kernel cannot reach row 0 or row 7.
    assert not covered[0].any() and not covered[7].any(), \
        "rows wrapped: {}".format(np.argwhere(covered).tolist())
    # rows 2/4 are covered only at dc = 0 (the ellipse closes off-axis).
    assert covered[2, 5] and covered[4, 5] and not covered[2, 6], \
        "kernel is not elliptical off the azimuth axis"

  # -------------------------------------------------- background untouched
  def check_background_constant():
    value, hit = grid(H, W, BG, [(3, 5, 0.8), (3, 62, 0.2)])
    out, covered = ts_radar.dilate_hits(value, hit, 3, 1)
    untouched = ~covered
    assert np.array_equal(out[untouched], value[untouched]), \
        "background cells changed: {}".format(
            np.unique(out[untouched]).tolist())
    assert np.all(out[untouched] == BG), "empty constant drifted from {}".format(BG)

  # --------------------------------------------------------- mean fill
  def check_fill_is_neighborhood_mean():
    value, hit = grid(H, W, BG, [(3, 5, 0.8), (3, 62, 0.2)])
    out, covered = ts_radar.dilate_hits(value, hit, 3, 1)
    ref, ref_cov = reference(value, hit, 3, 1)
    assert np.array_equal(covered, ref_cov), \
        "footprint differs from the pixel-loop reference: {}".format(
            np.argwhere(covered != ref_cov).tolist())
    assert np.allclose(out, ref, atol=1e-6), \
        "fill differs from the neighborhood mean (max dev {})".format(
            float(np.max(np.abs(out - ref))))

    # Two hits inside one kernel must average (not last-writer-wins).
    value, hit = grid(H, W, BG, [(3, 5, 0.8), (3, 7, 0.2)])
    out, covered = ts_radar.dilate_hits(value, hit, 3, 1)
    assert np.isclose(out[3, 5], 0.5) and np.isclose(out[3, 6], 0.5) \
        and np.isclose(out[3, 8], 0.5), \
        "kernel must hold the mean of BOTH hits, got {}".format(out[3, 4:9].tolist())
    # A cell whose kernel sees only one hit takes that hit's value verbatim.
    # Target col 2 looks at cols 63..5, so it sees the 0.8 return and nothing else.
    assert np.isclose(out[3, 2], 0.8), out[3, 0:6].tolist()
    assert np.isclose(out[3, 1], BG), out[3, 0:6].tolist()

  # --------------------------------------------------------- order independence
  def check_order_independent():
    rng = np.random.default_rng(7)
    value, hit = grid(H, W, BG, [(3, 5, 0.8), (3, 62, 0.2)])
    extra = [(int(r), int(c), float(rng.random()))
             for r, c in rng.integers(0, [H, W], size=(24, 2))]
    value, hit = grid(H, W, BG, [(3, 5, 0.8), (3, 62, 0.2)] + extra)
    out, covered = ts_radar.dilate_hits(value, hit, 5, 2)
    ref, ref_cov = reference(value, hit, 5, 2)
    assert np.array_equal(covered, ref_cov) and np.allclose(out, ref, atol=1e-6), \
        "dense random hits disagree with the reference"

  # ------------------------------------------- render_scan-level integration
  def check_render_scan():
    # Two returns in an 8 x 64 polar grid.  azimuth_columns/range_rows are the
    # repo's own mapping, so the cells the test asserts are the real cells.
    def point(depth, col):
      # invert azimuth_columns: yaw = -atan2(y, x), frac = 0.5*(yaw/pi + 1)
      frac = (col + 0.5) / 64.0
      yaw = (2.0 * frac - 1.0) * np.pi
      return np.array([[depth * np.cos(yaw), -depth * np.sin(yaw), 0.0]])

    # Both returns sit in ROW 3 so the footprint analysis matches the raster
    # tests above: `range_rows` bins depth 3.5 into row 3 of an 8-row grid whose
    # range window is [0, 8).
    xyz = np.concatenate([point(3.5, 5), point(3.5, 62)], axis=0)
    speed = np.array([4.0, -1.0])
    rcs = np.array([10.0, -5.0])
    kw = dict(n_azim=W, n_range=H, min_range=0.0, max_range=8.0,
              vel_floor=-10.0, vel_cap=10.0, rcs_min=-20.0, rcs_max=20.0)
    plain = ts_radar.render_scan(xyz, speed, rcs, **kw)
    spread = ts_radar.render_scan(xyz, speed, rcs, dilate_az_px=3, dilate_row_px=1,
                                  **kw)
    assert int(plain.mask.sum()) == 2, plain.mask.sum()
    assert int(spread.mask.sum()) == 18, spread.mask.sum()
    assert spread.n_pixels == int(spread.mask.sum())
    # Empty cells keep the pre-dilation constant (0 here: normalize_unit zeroes
    # them and nothing re-normalizes afterwards).
    assert np.all(spread.velocity_unit[spread.mask == 0.0] == 0.0), \
        "empty velocity cells are no longer the constant"
    assert np.all(spread.rcs_unit[spread.mask == 0.0] == 0.0)
    # No renormalization: dilated values stay inside the 0..1 unit range and are
    # means of the ORIGINAL normalized hits, never rescaled.
    assert spread.velocity_unit.max() <= 1.0 and spread.rcs_unit.max() <= 1.0
    hits = plain.mask == 1.0
    ref_v, cov_v = ts_radar.dilate_hits(plain.velocity_unit, plain.mask, 3, 1)
    ref_r, cov_r = ts_radar.dilate_hits(plain.rcs_unit, plain.mask, 3, 1)
    assert np.array_equal(spread.mask > 0.0, cov_v) and np.array_equal(cov_v, cov_r), \
        "the two channels must dilate over the same footprint"
    assert np.allclose(spread.velocity_unit, ref_v, atol=1e-6)
    assert np.allclose(spread.rcs_unit, ref_r, atol=1e-6)
    assert np.allclose(np.rint(ref_v * 255.0), spread.velocity.astype(np.float32))
    assert np.allclose(np.rint(ref_r * 255.0), spread.rcs.astype(np.float32))
    # the measured return's own cell now carries the kernel mean, and a cell the
    # seam return reaches across the wrap exists at all.
    assert cov_v[3, 0], "render_scan did not dilate across the azimuth seam"
    off = ts_radar.render_scan(xyz, speed, rcs, dilate_az_px=0, **kw)
    assert np.array_equal(off.mask, plain.mask) and np.array_equal(
        off.velocity_unit, plain.velocity_unit) and np.array_equal(
        off.rcs_unit, plain.rcs_unit), "dilate_az_px=0 changed the raster"

  # ------------------------------------------- parser wiring (no real data)
  def check_parser_wiring():
    """The stack-level dilator: valid channel becomes 1.0 where dilated."""
    sys.path.insert(0, C.SEMANTIC)
    from dataset.mantruckscenes import parser as mp

    class Fake:
      radar_dilate_az_px = 3
      radar_dilate_row_px = 1

      def _radar_occupancy_background(self, channel):
        return BG

    value, hit = grid(H, W, BG, [(3, 5, 0.8), (3, 62, 0.2)])
    valid = hit.copy()                       # 1.0 measured, 0.5 beamed, 0 none
    valid[0, 0] = 0.5                        # a beamed-in cell is NOT a hit
    planes = (value.copy(), value.copy(), valid)
    out = mp.TruckScenes._radar_dilated(Fake(), planes, valid_index=2)
    ref, cov = reference(value, hit, 3, 1)
    assert np.allclose(out[0], ref, atol=1e-6), "rcs plane not dilated"
    assert np.allclose(out[1], ref, atol=1e-6), "velocity plane not dilated"
    assert np.all(out[2][cov] == 1.0), "dilated cells are not marked measured"
    assert out[2][0, 0] == 0.5, "a beamed-in cell must keep its 0.5 flag"
    assert np.array_equal(out[2][~cov], valid[~cov]), \
        "untouched valid cells changed"

    # radar_empty: no hits at all -> nothing to spread, planes unchanged.
    empty = (np.full((H, W), BG, np.float32), np.full((H, W), BG, np.float32),
             np.zeros((H, W), np.float32))
    same = mp.TruckScenes._radar_dilated(Fake(), empty, valid_index=2)
    assert np.array_equal(same[2], empty[2]) and np.array_equal(same[0], empty[0]), \
        "an empty radar must stay empty"

    # Dilation off: the inherited tuple is returned untouched.
    class Off(Fake):
      radar_dilate_az_px = 0
      radar_dilate_row_px = 0

    ident = mp.TruckScenes._radar_dilated(Off(), planes, valid_index=2)
    assert ident is planes, "radar_dilate_az_px=0 must not rebuild the planes"

  for name, fn in (("resolve_dilate", check_resolve),
                   ("radius 0 is the identity", check_identity),
                   ("coverage grows + azimuth wraps", check_coverage_and_wrap),
                   ("background constant unchanged", check_background_constant),
                   ("fill == neighborhood mean", check_fill_is_neighborhood_mean),
                   ("order independent on dense hits", check_order_independent),
                   ("render_scan integration", check_render_scan),
                   ("parser stack wiring", check_parser_wiring)):
    check(name, fn)

  if FAILED:
    print("\n{} FAILED".format(len(FAILED)))
    for name, msg in FAILED:
      print("  - {}: {}".format(name, msg))
    return 1
  print("\nOK: radar hit dilation (8 checks)")
  return 0


if __name__ == "__main__":
  sys.exit(main())
