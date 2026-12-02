"""Radar range images for MAN TruckScenes: polar raster of the six radar units.

The grid is a polar *range image* rather than the camera-style spherical image
the LiDAR pipeline uses, because radar is angularly coarse and ranging
accurate: a bin per degree of azimuth and per 1.5 m of range matches what the
hardware actually resolves, and keeps the ~3k returns of a keyframe sparse
instead of smeared.

Grid (module constants, all overridable per call)
-------------------------------------------------
``N_AZIM = 360``    1 deg per column, full 360 deg.  The six TruckScenes
                    radars only cover +-60 deg each in their own frame, but
                    after the calibrated_sensor + ego_pose transform they tile
                    the whole circle, so the image must not be fov-limited.
``N_RANGE = 100``   1.5 m per row over ``MIN_RANGE = 0`` .. ``MAX_RANGE = 150`` m.
``IMG_SHAPE``       ``(N_RANGE, N_AZIM)`` = 100 x 360; row 0 is the nearest
                    range bin, column 180 is straight ahead (+x of the keyframe
                    ego frame).  Azimuth uses the same yaw->column convention
                    as :py:`dataset.nuscenes.radar.spherical_cells`
                    (``yaw = -atan2(y, x)``, ``col = floor(0.5*(yaw/pi+1)*N)``)
                    so radar and LiDAR images stay angle-aligned; the +-pi seam
                    wraps instead of clamping.

Points further than ``MAX_RANGE`` are dropped, not clamped, so a 190 m return
never pretends to be at the edge of the truck.

Brightness
----------
Two images per scan, black background (0), one value per pixel taken as the
**max** over every point that lands in that pixel, pooled across all six
channels:

``velocity``  ``|vrel| = sqrt(vrel_x^2 + vrel_y^2 + vrel_z^2)`` in m/s,
              normalized over ``[VEL_FLOOR, VEL_CAP] = [0, 30]``.  TruckScenes
              ``vrel_*`` is the *relative* velocity (target minus ego) in the
              radar frame and is not ego-compensated, so magnitude is the
              honest quantity; the nuScenes path instead projects a
              compensated velocity onto the line of sight
              (:py:`dataset.nuscenes.radar.radial_velocity`).
``rcs``       radar cross-section in dBsm, normalized over
              ``[RCS_MIN, RCS_MAX] = [-20, 40]``, the range the mini split
              actually spans (-20 .. 33 measured on a snowy scene).

Both are clipped to their window, scaled to 0..255 and cast to uint8.  Because
the RCS floor is negative, an empty cell (raw 0 dBsm) and a cell whose only
return sits at the floor would both map to black, so the mask is applied after
normalization and the raw float arrays plus the occupancy mask are returned
alongside the uint8 images — that triple is what the training pipeline should
consume.
"""
from __future__ import annotations

from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from dataset.mantruckscenes import pcd as ts_pcd
from dataset.nuscenes import radar as nusc_radar

__all__ = [
    "RADAR_FIELDS",
    "N_AZIM",
    "N_RANGE",
    "MIN_RANGE",
    "MAX_RANGE",
    "IMG_SHAPE",
    "VEL_FLOOR",
    "VEL_CAP",
    "RCS_MIN",
    "RCS_MAX",
    "RadarScan",
    "azimuth_columns",
    "range_rows",
    "polar_cells",
    "rasterize",
    "normalize",
    "normalize_unit",
    "scan_points",
    "render_scan",
    "render_records",
    "array_dict",
]

# Column order read out of the radar PCD, kept as one tuple so a wrong file
# fails loudly instead of silently rendering zeros.
RADAR_FIELDS = ("x", "y", "z", "vrel_x", "vrel_y", "vrel_z", "rcs")

N_AZIM = 360
N_RANGE = 100
MIN_RANGE = 0.0
MAX_RANGE = 150.0
IMG_SHAPE = (N_RANGE, N_AZIM)

VEL_FLOOR = 0.0
VEL_CAP = 30.0
RCS_MIN = -20.0
RCS_MAX = 40.0


class RadarScan(NamedTuple):
    """One keyframe's radar range images plus the arrays behind them."""

    velocity: np.ndarray      # uint8 (N_RANGE, N_AZIM), |vrel| brightness
    rcs: np.ndarray           # uint8 (N_RANGE, N_AZIM), RCS brightness
    velocity_unit: np.ndarray  # float32 0..1, same scaling before the uint8 cast
    rcs_unit: np.ndarray      # float32 0..1
    velocity_raw: np.ndarray  # float32 m/s per pixel (0 where empty)
    rcs_raw: np.ndarray       # float32 dBsm per pixel (0 where empty)
    mask: np.ndarray          # float32 1.0 where at least one return landed
    n_points: int             # returns rasterized
    n_pixels: int             # occupied pixels


def azimuth_columns(x: np.ndarray, y: np.ndarray, n_azim: int = N_AZIM) -> np.ndarray:
    """Column index for each point, using the repo's yaw -> column mapping."""
    yaw = -np.arctan2(y, x)
    frac = 0.5 * (yaw / np.pi + 1.0)
    return np.floor(frac * n_azim).astype(np.int64) % n_azim


def range_rows(depth: np.ndarray, n_range: int = N_RANGE,
               min_range: float = MIN_RANGE, max_range: float = MAX_RANGE
               ) -> Tuple[np.ndarray, np.ndarray]:
    """Row index per point plus a validity mask (``min_range <= depth < max_range``)."""
    span = float(max_range) - float(min_range)
    if span <= 0:
        raise ValueError("max_range must be greater than min_range")
    valid = (depth >= min_range) & (depth < max_range)
    row = np.floor((depth - min_range) / span * n_range).astype(np.int64)
    np.clip(row, 0, n_range - 1, out=row)
    return row, valid


def polar_cells(xyz: np.ndarray, n_azim: int = N_AZIM, n_range: int = N_RANGE,
                min_range: float = MIN_RANGE, max_range: float = MAX_RANGE
                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(row, col, depth, valid)`` for a ``(N, 3)`` cloud in the keyframe ego frame."""
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("xyz must be (N, 3)")
    depth = np.linalg.norm(xyz, axis=1)
    row, valid = range_rows(depth, n_range=n_range, min_range=min_range,
                            max_range=max_range)
    col = azimuth_columns(xyz[:, 0], xyz[:, 1], n_azim=n_azim)
    return row, col, depth, valid


def rasterize(xyz: np.ndarray, values: np.ndarray, n_azim: int = N_AZIM,
              n_range: int = N_RANGE, min_range: float = MIN_RANGE,
              max_range: float = MAX_RANGE) -> Tuple[np.ndarray, np.ndarray]:
    """Max-pool ``values`` into the polar grid; returns ``(raw, mask)`` float32.

    Empty pixels come back as 0 in ``raw`` and 0 in ``mask``; ``raw`` is
    internally seeded with ``-inf`` so a pixel whose only value is negative
    (e.g. ``-20`` dBsm) keeps that value instead of the seed.
    """
    values = np.asarray(values, dtype=np.float64)
    row, col, _, valid = polar_cells(xyz, n_azim=n_azim, n_range=n_range,
                                     min_range=min_range, max_range=max_range)
    raw = np.full((n_range, n_azim), -np.inf, dtype=np.float32)
    mask = np.zeros((n_range, n_azim), dtype=np.float32)
    if not bool(np.any(valid)):
        raw.fill(0.0)
        return raw, mask

    rows, cols = row[valid], col[valid]
    np.maximum.at(raw, (rows, cols), values[valid].astype(np.float32))
    mask[rows, cols] = 1.0
    raw[mask == 0.0] = 0.0
    return raw, mask


def normalize_unit(raw: np.ndarray, lo: float, hi: float,
                   mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Linear ``[lo, hi] -> [0, 1]`` clip, with empty pixels forced to 0."""
    if hi <= lo:
        raise ValueError("hi must be greater than lo")
    scaled = np.clip((np.asarray(raw, dtype=np.float32) - lo) / (hi - lo), 0.0, 1.0)
    if mask is not None:
        scaled *= mask.astype(np.float32)
    return scaled


def normalize(raw: np.ndarray, lo: float, hi: float,
              mask: Optional[np.ndarray] = None) -> np.ndarray:
    """``normalize_unit`` scaled to 0..255 and cast to uint8."""
    return np.rint(normalize_unit(raw, lo, hi, mask) * 255.0).astype(np.uint8)


def scan_points(records: Sequence[Dict], fields: Sequence[str] = RADAR_FIELDS,
                require: Optional[Sequence[str]] = None) -> Dict:
    """Load radar scans and put them in one shared keyframe ego frame.

    ``records`` are the dicts from :py:`dataset.mantruckscenes.metadata.
    TruckScenes.radar_records` (keys ``path`` and ``transform``).  Positions go
    through the full 4x4 transform; velocity vectors are rotated only, since
    translating a velocity would invent motion.  Non-finite points are dropped.
    """
    wanted = list(fields)
    if require is not None and tuple(wanted) != tuple(require):
        raise ValueError("radar rendering needs fields %s, got %s"
                         % (list(require), wanted))

    xyz: List[np.ndarray] = []
    speed: List[np.ndarray] = []
    rcs: List[np.ndarray] = []
    channels: List[str] = []
    for record in records:
        values, _ = ts_pcd.read_pcd(record["path"], fields=fields)
        if values.shape[0] == 0:
            continue
        T = np.asarray(record["transform"], dtype=np.float64)
        position = nusc_radar.apply_transform(values[:, 0:3], T)
        velocity = nusc_radar.rotate_vectors(values[:, 3:6], T)
        keep = np.isfinite(position).all(axis=1) & np.isfinite(velocity).all(axis=1)
        keep &= np.isfinite(values[:, 6])
        if not bool(np.any(keep)):
            continue
        xyz.append(position[keep])
        speed.append(np.linalg.norm(velocity[keep], axis=1))
        rcs.append(values[keep, 6])
        channels.append(record.get("channel", "?"))

    if not xyz:
        empty = np.zeros((0,), dtype=np.float64)
        return {"xyz": empty.reshape(0, 3), "speed": empty, "rcs": empty,
                "channels": channels, "n_points": 0}
    return {
        "xyz": np.concatenate(xyz).astype(np.float64),
        "speed": np.concatenate(speed).astype(np.float64),
        "rcs": np.concatenate(rcs).astype(np.float64),
        "channels": channels,
        "n_points": int(sum(len(row) for row in xyz)),
    }


def render_scan(xyz: np.ndarray, speed: np.ndarray, rcs: np.ndarray,
                n_azim: int = N_AZIM, n_range: int = N_RANGE,
                min_range: float = MIN_RANGE, max_range: float = MAX_RANGE,
                vel_floor: float = VEL_FLOOR, vel_cap: float = VEL_CAP,
                rcs_min: float = RCS_MIN, rcs_max: float = RCS_MAX) -> RadarScan:
    """Rasterize an ego-frame cloud into the velocity and RCS range images."""
    xyz = np.asarray(xyz, dtype=np.float64)
    speed = np.asarray(speed, dtype=np.float64)
    rcs = np.asarray(rcs, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("xyz must be (N, 3)")
    if speed.shape != rcs.shape or speed.shape[0] != xyz.shape[0]:
        raise ValueError("speed and rcs must have one value per point")

    velocity_raw, mask = rasterize(xyz, speed, n_azim=n_azim, n_range=n_range,
                                   min_range=min_range, max_range=max_range)
    rcs_raw, rcs_mask = rasterize(xyz, rcs, n_azim=n_azim, n_range=n_range,
                                  min_range=min_range, max_range=max_range)
    # One occupancy mask for the scan: the two rasters see the same points.
    assert np.array_equal(mask, rcs_mask)

    velocity_unit = normalize_unit(velocity_raw, vel_floor, vel_cap, mask)
    rcs_unit = normalize_unit(rcs_raw, rcs_min, rcs_max, mask)
    return RadarScan(
        velocity=np.rint(velocity_unit * 255.0).astype(np.uint8),
        rcs=np.rint(rcs_unit * 255.0).astype(np.uint8),
        velocity_unit=velocity_unit,
        rcs_unit=rcs_unit,
        velocity_raw=velocity_raw,
        rcs_raw=rcs_raw,
        mask=mask,
        n_points=int(xyz.shape[0]),
        n_pixels=int(np.count_nonzero(mask)),
    )


def render_records(records: Sequence[Dict], n_azim: int = N_AZIM,
                   n_range: int = N_RANGE, min_range: float = MIN_RANGE,
                   max_range: float = MAX_RANGE, vel_floor: float = VEL_FLOOR,
                   vel_cap: float = VEL_CAP, rcs_min: float = RCS_MIN,
                   rcs_max: float = RCS_MAX) -> RadarScan:
    """Load + transform + rasterize; the one-call entry point per keyframe."""
    points = scan_points(records, fields=RADAR_FIELDS, require=RADAR_FIELDS)
    return render_scan(points["xyz"], points["speed"], points["rcs"],
                       n_azim=n_azim, n_range=n_range, min_range=min_range,
                       max_range=max_range, vel_floor=vel_floor, vel_cap=vel_cap,
                       rcs_min=rcs_min, rcs_max=rcs_max)


def array_dict(scan: RadarScan) -> Dict[str, np.ndarray]:
    """The arrays to persist for pipeline reuse (``np.savez`` friendly)."""
    return {
        "velocity": scan.velocity,
        "rcs": scan.rcs,
        "velocity_unit": scan.velocity_unit,
        "rcs_unit": scan.rcs_unit,
        "velocity_raw": scan.velocity_raw,
        "rcs_raw": scan.rcs_raw,
        "mask": scan.mask,
    }
