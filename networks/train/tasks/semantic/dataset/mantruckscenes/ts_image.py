#!/usr/bin/env python3
# This file is covered by the LICENSE file in the root of this project.
"""Put every TruckScenes scan into the *training* range-image space.

Why this module exists
----------------------
The network sees a 360° spherical range image, and the only definition of that
image is :py:`common.laserscan.LaserScan` (``project=True``):

    yaw   = -atan2(y, x)                         -> col = 0.5*(yaw/pi + 1)*W
    pitch = arcsin(z / ||p||)                    -> row = (1 - (pitch + |fov_down|) / fov) * H
    fov   = |fov_up| + |fov_down|                (fov_up/fov_down in degrees)

with ``floor`` + clip into ``[0, W-1]`` / ``[0, H-1]`` and the *nearest* return
winning each pixel (``np.argsort(depth)[::-1]`` then assign).  This module does
not reimplement that: it drives the real :py:`LaserScan` for the LiDAR, and
:py:`dataset.nuscenes.radar.spherical_cells`, which is an
agreement-tested reimplementation of the same maths, for radar.  One source of
truth, so a radar dot lands on the LiDAR pixel its geometry implies.

Grid choice for TruckScenes (measured on ``v1.2-mini``, 12 clear-weather
keyframes, all six LiDAR units expressed in the ``LIDAR_TOP_FRONT`` frame)
--------------------------------------------------------------------------
* ``LIDAR_TOP_FRONT`` elevation spans **-43.0° … +44.1°** (0.1 % / 99.9 %
  percentiles -40.6° / +42.9°).  Its pitch histogram forms ~39-57 distinct
  elevation clusters, i.e. roughly 40 vertical lines.  ``FOV_UP=45``,
  ``FOV_DOWN=-45`` (90° total) covers the observed span with ~1-2° margin.
* ``IMAGE_H=64`` gives 1.41° per row, i.e. finer than the ~2.2° line spacing,
  so two neighbouring lines cannot collide in one row; 64 also matches the
  height the nuScenes-side pipeline uses in this repo.
* ``IMAGE_W=1920`` gives 0.1875° per column.  Only ~1280 distinct azimuth
  columns are ever occupied (the unit's azimuth step is coarser), so W=1920
  wastes some columns but never merges two azimuth lines — and it matches the
  resolution the task's training grid was scaled to.
* Depth range: median 5.5 m, 99 % 27.4 m, max 140 m for the reference unit.
  Radar reaches ~190 m, so 8 % of radar returns sit beyond any LiDAR return;
  that is a sensor-range difference, not a registration error (see
  :py:`registration_stats`).

Frames: everything is expressed in the *reference LiDAR sensor frame* via
:py:`metadata.sensor_to_reference_transform`, which is the nuScenes chain
``inv(sensor2ego_ref) @ inv(ego2global_ref) @ ego2global_src @ sensor2ego_src``.
Velocities are rotated only (``rotate_vectors``), never translated.
"""

import os
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np

# The training code lives two levels up (networks/train); import the real
# LaserScan so there is exactly one definition of the image space.
_TRAIN_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _TRAIN_ROOT not in sys.path:
    sys.path.insert(0, _TRAIN_ROOT)

from common.laserscan import LaserScan                    # noqa: E402
from dataset.nuscenes import radar as nusc_radar          # noqa: E402

from .metadata import LIDAR_CHANNELS, RADAR_CHANNELS      # noqa: E402
from .pcd import read_pcd                                 # noqa: E402

__all__ = [
    "IMAGE_H", "IMAGE_W", "FOV_UP", "FOV_DOWN", "DEFAULT_REFERENCE",
    "LIDAR_FIELDS", "RADAR_FIELDS", "STATIC_SPEED",
    "scan_grid", "cells", "pitch_deg",
    "read_scan", "lidar_image", "merge_lidar_images", "lidar_images",
    "radar_points", "radar_image", "registration_stats",
]

#: Sensor frame that defines the image space.  LIDAR_TOP_FRONT is the TruckScenes
#: unit with the widest elevation span (-43 deg .. +44 deg), so it is the frame
#: every other channel is expressed in.
DEFAULT_REFERENCE = LIDAR_CHANNELS[0]

#: Canonical image size, see the module docstring for the measurements.
IMAGE_H = 64
IMAGE_W = 1920
FOV_UP = 45.0
FOV_DOWN = -45.0

#: A radar return at rest relative to the truck, in m/s.  TruckScenes reports
#: ``vrel_*`` already relative to the sensor, so no ego compensation is needed.
STATIC_SPEED = 0.5

LIDAR_FIELDS = ("x", "y", "z", "intensity")
RADAR_FIELDS = ("x", "y", "z", "vrel_x", "vrel_y", "vrel_z", "rcs")


def scan_grid(H: int = IMAGE_H, W: int = IMAGE_W,
              fov_up: float = FOV_UP, fov_down: float = FOV_DOWN) -> LaserScan:
    """A :py:`LaserScan` in the canonical projection — the single source of truth."""
    return LaserScan(project=True, H=H, W=W, fov_up=fov_up, fov_down=fov_down)


def cells(xyz: np.ndarray, H: int = IMAGE_H, W: int = IMAGE_W,
          fov_up: float = FOV_UP, fov_down: float = FOV_DOWN):
    """``(row, col, depth)`` of every point — same bins as :py:`LaserScan`.

    Delegates to :py:`dataset.nuscenes.radar.spherical_cells`, whose agreement
    with ``LaserScan.do_range_projection`` is asserted by
    ``tools/tests/test_radar_pipeline.py``.
    """
    return nusc_radar.spherical_cells(xyz, H=H, W=W,
                                      fov_up=fov_up, fov_down=fov_down)


def pitch_deg(xyz: np.ndarray) -> np.ndarray:
    """Elevation of each point in degrees, using the LaserScan definition."""
    depth = np.linalg.norm(xyz, axis=1)
    safe = np.maximum(depth, 1e-9)
    return np.degrees(np.arcsin(np.clip(xyz[:, 2] / safe, -1.0, 1.0)))


def read_scan(record: Dict, fields: Sequence[str]) -> np.ndarray:
    """Fields of one record, with its xyz moved into the record's target frame.

    Extra columns (intensity, rcs, ...) are scalar measurements, so they travel
    untouched next to the transformed xyz.
    """
    values, _meta = read_pcd(record["path"], fields=fields)
    if values.shape[0] == 0:
        return values
    xyz = nusc_radar.apply_transform(values[:, :3], record["transform"])
    if values.shape[1] <= 3:
        return xyz
    return np.concatenate([xyz, values[:, 3:]], axis=1)


def lidar_image(record: Dict, H: int = IMAGE_H, W: int = IMAGE_W,
                fov_up: float = FOV_UP, fov_down: float = FOV_DOWN) -> Dict:
    """Full LiDAR range image of one record, built by the real :py:`LaserScan`.

    The record must already target the frame the image is defined in (a
    reference channel record has the identity transform).  Returns
    ``{"scan", "range", "xyz", "remission", "mask", "n_points", "n_pixels"}``
    with the ``proj_*`` arrays straight off the LaserScan (-1 means no return).
    """
    points = read_scan(record, LIDAR_FIELDS)
    scan = scan_grid(H=H, W=W, fov_up=fov_up, fov_down=fov_down)
    # set_points() projects in-memory too, so no .bin round-trip is needed;
    # remission is the TruckScenes `intensity` column (0.004 .. ~0.5).
    scan.set_points(points[:, :3], points[:, 3] if points.shape[1] > 3 else None)
    return {
        "scan": scan,
        "range": scan.proj_range,
        "xyz": scan.proj_xyz,
        "remission": scan.proj_remission,
        "mask": scan.proj_mask,
        "n_points": int(points.shape[0]),
        "n_pixels": int(np.count_nonzero(scan.proj_mask)),
    }


def merge_lidar_images(images: Sequence[Dict]) -> Dict:
    """Combine several LiDAR range images, nearest-range-wins per pixel.

    TruckScenes' six LiDAR units are sector sensors, so a single channel covers
    only part of the azimuth circle (``LIDAR_TOP_FRONT`` covers columns
    320..1599 of 1920).  Radar units look in every direction, so overlays and
    registration use the merged image — the same rule LaserScan applies inside
    one scan, extended across scans that share the reference frame.
    """
    if not images:
        raise ValueError("merge_lidar_images() needs at least one image")
    H, W = images[0]["range"].shape
    merged = {
        "range": np.full((H, W), -1.0, dtype=np.float64),
        "remission": np.zeros((H, W), dtype=np.float64),
        "xyz": np.zeros((H, W, 3), dtype=np.float64),
        "mask": np.zeros((H, W), dtype=np.int32),
        "n_points": 0,
        "channels": [],
    }
    for image in images:
        occupied = image["mask"] > 0
        better = occupied & ((merged["mask"] == 0)
                             | (image["range"] < merged["range"]))
        merged["range"][better] = image["range"][better]
        merged["remission"][better] = image["remission"][better]
        merged["xyz"][better] = image["xyz"][better]
        merged["mask"][better] = 1
        merged["n_points"] += int(image["n_points"])
        merged["channels"].append(image.get("channel", ""))
    merged["n_pixels"] = int(np.count_nonzero(merged["mask"]))
    return merged


def lidar_images(ds, sample_token: str, channels: Sequence[str],
                 reference: str, H: int = IMAGE_H, W: int = IMAGE_W,
                 fov_up: float = FOV_UP, fov_down: float = FOV_DOWN) -> Dict:
    """Merged LiDAR image of one keyframe over ``channels`` in ``reference``'s frame."""
    images = []
    for record in ds.lidar_records(sample_token, channels, reference=reference):
        image = lidar_image(record, H=H, W=W, fov_up=fov_up, fov_down=fov_down)
        image["channel"] = record["channel"]
        images.append(image)
    return merge_lidar_images(images)


def radar_points(records: Sequence[Dict],
                 fields: Sequence[str] = RADAR_FIELDS) -> Dict:
    """Merge radar records into one point set in the shared reference frame.

    Returns ``{"xyz", "velocity", "speed", "rcs", "channels"}`` where
    ``velocity`` is the per-point relative velocity rotated into the reference
    frame (rotation only — translating a velocity would be wrong) and
    ``speed`` is its magnitude.
    """
    xyz: List[np.ndarray] = []
    vel: List[np.ndarray] = []
    rcs: List[np.ndarray] = []
    channels: List[np.ndarray] = []
    for index, record in enumerate(records):
        points, _meta = read_pcd(record["path"], fields=fields)
        if points.shape[0] == 0:
            continue
        transform = record["transform"]
        xyz.append(nusc_radar.apply_transform(points[:, :3], transform))
        vel.append(nusc_radar.rotate_vectors(points[:, 3:6], transform))
        rcs.append(points[:, 6])
        channels.append(np.full(points.shape[0], index, dtype=np.int16))
    if not xyz:
        empty = np.zeros((0, 3), dtype=np.float64)
        return {"xyz": empty, "velocity": empty.copy(), "speed": np.zeros(0),
                "rcs": np.zeros(0), "channels": np.zeros(0, dtype=np.int16)}
    return {"xyz": np.concatenate(xyz), "velocity": np.concatenate(vel),
            "speed": np.linalg.norm(np.concatenate(vel), axis=1),
            "rcs": np.concatenate(rcs), "channels": np.concatenate(channels)}


def radar_image(points: Dict, H: int = IMAGE_H, W: int = IMAGE_W,
                fov_up: float = FOV_UP, fov_down: float = FOV_DOWN) -> Dict:
    """Rasterise radar into the LiDAR grid, nearest-range-wins like the lidar.

    ``velocity`` holds the velocity *magnitude* in m/s and ``rcs`` the raw RCS;
    both are 0.0 where no return landed.  Returns ``{"velocity", "rcs", "mask",
    "row", "col", "depth", "n_points", "n_pixels", "n_in_fov"}`` — the
    per-point ``row``/``col``/``depth`` are kept so registration can be checked
    without re-binning.
    """
    xyz = np.asarray(points["xyz"])
    out = {"velocity": np.zeros((H, W), dtype=np.float32),
           "rcs": np.zeros((H, W), dtype=np.float32),
           "mask": np.zeros((H, W), dtype=np.int32),
           "row": np.zeros(0, dtype=np.int32),
           "col": np.zeros(0, dtype=np.int32),
           "depth": np.zeros(0, dtype=np.float32),
           "n_points": int(xyz.shape[0]),
           "n_pixels": 0,
           "n_in_fov": 0}
    if xyz.shape[0] == 0:
        return out

    row, col, depth = cells(xyz, H=H, W=W, fov_up=fov_up, fov_down=fov_down)
    out["row"] = row.astype(np.int32)
    out["col"] = col.astype(np.int32)
    out["depth"] = depth
    out["n_in_fov"] = int(np.count_nonzero(
        np.abs(pitch_deg(xyz)) <= max(abs(fov_up), abs(fov_down))))

    # Nearest return wins each pixel: assign far -> near, exactly as
    # LaserScan.do_range_projection does.
    order = np.argsort(depth)[::-1]
    r, c = row[order], col[order]
    out["velocity"][r, c] = points["speed"][order]
    out["rcs"][r, c] = points["rcs"][order]
    out["mask"][r, c] = 1
    out["n_pixels"] = int(np.count_nonzero(out["mask"]))
    return out


def registration_stats(lidar_mask: np.ndarray, lidar_range: np.ndarray,
                       points: Dict, H: int = IMAGE_H, W: int = IMAGE_W,
                       fov_up: float = FOV_UP, fov_down: float = FOV_DOWN,
                       static_speed: float = STATIC_SPEED) -> Dict:
    """How well radar lands on the LiDAR image.

    ``occupied`` counts a radar point whose projected pixel has a LiDAR return.
    ``explained_static`` extends that with the honest escape clause: a static
    radar return further out than the farthest LiDAR return in the same azimuth
    column is a sensor-range difference, not a transform error.
    """
    xyz = np.asarray(points["xyz"])
    row, col, depth = cells(xyz, H=H, W=W, fov_up=fov_up, fov_down=fov_down)
    speed = np.asarray(points["speed"])
    occupied = lidar_mask[row, col] > 0

    # Farthest LiDAR return per azimuth column; columns without any return keep
    # -1, so every radar depth beats them and they read as "lidar saw nothing".
    far = np.full(W, -1.0, dtype=np.float64)
    rows, cols = np.nonzero(lidar_mask > 0)
    if rows.size:
        np.maximum.at(far, cols,
                      np.nan_to_num(lidar_range[rows, cols], nan=0.0))
    col_far = far[col]
    farther = (col_far >= 0) & (depth > col_far)

    static = speed < static_speed
    n_static = int(np.count_nonzero(static))
    return {
        "n_points": int(xyz.shape[0]),
        "n_static": n_static,
        "occupied_all": float(np.mean(occupied)) if xyz.shape[0] else 0.0,
        "occupied_static": float(np.mean(occupied[static])) if n_static else 0.0,
        "explained_static": float(
            np.mean(occupied[static] | farther[static])) if n_static else 0.0,
        "unexplained_static": float(
            np.mean(~(occupied[static] | farther[static]))) if n_static else 0.0,
    }
