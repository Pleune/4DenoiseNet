#!/usr/bin/env python3
# This file is covered by the LICENSE file in the root of this project.
"""Calibrated HDL-32E beam elevations, measured from real nuScenes scans.

``common.laserscan.LaserScan.do_range_projection()`` bins pitch UNIFORMLY
across ``[fov_down, fov_up]``: with the nuScenes sensor (H=32, fov
-30.67..+10.67 deg) it cuts the 41.34 deg field of view into 32 rows of
1.292 deg and puts a point in whichever band its elevation falls in.  The
HDL-32E does not fire 32 beams at those band centres -- it fires 32 beams
spaced ~1.333 deg apart, and the nuScenes ``.pcd.bin`` ring column (0..31)
says which beam produced each return.  A beam whose elevation sits near a band
edge therefore lands in the neighbouring row, and the same beam can drift
between rows as the range changes.

Fix: measure each ring's elevation from the data once, cache it, and project
by RING -> dedicated row.  Points that have no ring (radar echoes, the
snowfall sidecar's particle cloud) go to the row of the nearest calibrated
beam elevation.
"""
import glob
import json
import os
import time

import numpy as np

# HDL-32E: 32 beams, ring ids 0..31, and the whole ladder sits inside
# [-31, +11] deg (the sensor's nominal -30.67..+10.67 deg field of view).
NUM_RINGS = 32
ELEV_LIMITS_DEG = (-31.0, 11.0)

# Estimator tuning (see `_ring_elevation`).
MODE_BIN_DEG = 0.1     # histogram resolution for the on-beam peak
ON_BEAM_DEG = 0.5      # keep points this close to the peak; the adjacent
                       # beams are ~1.333 deg away, so 0.5 cannot steal them
# Returns closer than this are the ego shell / sensor housing: thousands of
# points sitting at one arbitrary elevation and spread over every ring, which
# can out-vote a ring's own beam in a histogram.  They carry no beam geometry
# worth calibrating, so the measurement ignores them.
MIN_MEASURE_RANGE_M = 1.0

DEFAULT_NUM_SCANS = 12
CACHE_FILENAME = "nuscenes_hdl32e_ring_elevations.json"
CACHE_VERSION = 1


def repo_root() -> str:
    """Repo root, derived from this module's location.

    ``dataset/nuscenes/beams.py`` -> ``tasks/semantic`` -> ``tasks`` ->
    ``networks/train`` -> ``networks`` -> repo root.  Cache files must live
    with the repository, not with wherever the training script happens to run.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(here, *([os.pardir] * 6)))


def cache_path(root: str = None) -> str:
    return os.path.join(root or repo_root(), "tools", ".cache", CACHE_FILENAME)


def elevation_deg(xyz) -> np.ndarray:
    """Elevation of each point in degrees: ``atan2(z, hypot(x, y))``.

    Measured from the coordinates rather than ``arcsin(z / depth)`` because the
    ring lookup compares elevations, and this form is exact for a point on the
    sensor's own ray without needing a depth that can be zero for the ego
    shell returns nuScenes keeps.
    """
    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    return np.degrees(np.arctan2(xyz[:, 2], np.hypot(xyz[:, 0], xyz[:, 1])))


def validate_elevations(elev, what: str = "elevation table") -> np.ndarray:
    """Return `elev` as a float64 (NUM_RINGS,) array, or raise.

    The table is indexed by RING ID, so monotonicity means ring 0 is the lowest
    beam and ring 31 the highest -- true for the HDL-32E, and the check that a
    misread ring column or a bad estimator would break.
    """
    elev = np.asarray(elev, dtype=np.float64).reshape(-1)
    if elev.shape[0] != NUM_RINGS:
        raise ValueError("{0} has {1} entries, expected {2}".format(
            what, elev.shape[0], NUM_RINGS))
    if not np.isfinite(elev).all():
        raise ValueError("{0} contains non-finite elevations".format(what))
    if np.any(np.diff(elev) <= 0.0):
        raise ValueError("{0} is not monotonically increasing in ring id: "
                         "{1}".format(what, np.round(elev, 3).tolist()))
    lo, hi = ELEV_LIMITS_DEG
    if elev.min() < lo or elev.max() > hi:
        raise ValueError("{0} leaves the HDL-32E range [{1}, {2}] deg: "
                         "min {3}, max {4}".format(what, lo, hi,
                                                   float(elev.min()),
                                                   float(elev.max())))
    return elev


def nominal_elevations(fov_down: float, fov_up: float,
                       num_rings: int = NUM_RINGS) -> np.ndarray:
    """Evenly spaced ladder across the nominal field of view.

    The HDL-32E's beams really are ~1.333 deg apart, so this is within ~0.02 deg
    of the measured table.  It is the fallback for a machine that has the
    annotations but not the ``samples/LIDAR_TOP`` clouds (inference-only
    datasets, CI), so the calibrated row mapping still runs -- it just gets no
    correction from the measured values.
    """
    return np.linspace(fov_down, fov_up, num_rings)


def _ring_elevation(elev: np.ndarray) -> float:
    """On-beam elevation of one ring's returns, robust to off-beam points.

    A plain median fails: some scans carry ~5000 ego-shell returns at range
    ~0.1 m that sit at one arbitrary elevation yet appear in every ring (a
    single scan's ring 0 was 200 on-beam points vs 146 of those), so a median
    can land on the artifact instead of the beam (observed: ring 9 medians of
    -2.046 deg instead of -18.67 deg).  Callers drop the near-range points
    first; what is left is one narrow on-beam cluster, so take the histogram
    MODE and then average the points inside +/-`ON_BEAM_DEG` of it.
    """
    if elev.size == 0:
        raise ValueError("ring has no points; cannot measure its elevation")
    edges = np.arange(-90.0, 90.0 + MODE_BIN_DEG, MODE_BIN_DEG)
    hist, edges = np.histogram(elev, bins=edges)
    peak = int(np.argmax(hist))
    centre = 0.5 * (edges[peak] + edges[peak + 1])
    on_beam = elev[np.abs(elev - centre) <= ON_BEAM_DEG]
    if on_beam.size == 0:
        return float(centre)
    return float(np.median(on_beam))


def scan_files(root: str, channel: str = "LIDAR_TOP",
               num_scans: int = DEFAULT_NUM_SCANS) -> list:
    """Deterministic, spread-out sample scans under `<root>/samples/<channel>`.

    Every k-th file of the sorted list rather than the first N, so the estimate
    is not taken from one continuous stretch of one scene.
    """
    patterns = (os.path.join(root, "samples", channel, "*.pcd.bin"),
                os.path.join(root, "samples", channel, "*.bin"))
    files = []
    for pattern in patterns:
        files.extend(sorted(glob.glob(pattern)))
        if files:
            break
    if not files:
        return []
    stride = max(1, len(files) // max(1, num_scans))
    return files[::stride][:max(1, num_scans)]


def measure_elevations(root: str, channel: str = "LIDAR_TOP",
                       num_scans: int = DEFAULT_NUM_SCANS):
    """Measure the per-ring elevation table from `num_scans` real scans.

    Returns ``(elev_deg_by_ring, info)`` with `info` holding the provenance the
    cache file records.  Raises when no scan is found or the table is not a
    sane HDL-32E ladder.
    """
    files = scan_files(root, channel=channel, num_scans=num_scans)
    if not files:
        raise FileNotFoundError(
            "no scan file under {0}".format(
                os.path.join(root, "samples", channel)))

    per_scan = np.full((len(files), NUM_RINGS), np.nan, dtype=np.float64)
    total_points = 0
    for i, path in enumerate(files):
        raw = np.fromfile(path, dtype=np.float32)
        if raw.size < 5:
            continue
        columns = raw.size // 5
        scan = raw.reshape(columns, 5)
        # Ring is stored as a float32 beam id (0..31); a scan without a ring
        # column stores garbage here and the sanity check below catches it.
        rings = np.rint(scan[:, 4]).astype(np.int64)
        if rings.min() < 0 or rings.max() >= NUM_RINGS:
            raise ValueError(
                "{0}: ring column holds {1}..{2}, not 0..{3} -- the fifth "
                "column is not a beam id".format(path, int(rings.min()),
                                                 int(rings.max()),
                                                 NUM_RINGS - 1))
        elev = elevation_deg(scan[:, :3])
        far = np.linalg.norm(scan[:, :3], axis=1) >= MIN_MEASURE_RANGE_M
        table = np.full(NUM_RINGS, np.nan)
        usable = True
        for r in range(NUM_RINGS):
            sel = far & (rings == r)
            if not sel.any():
                usable = False
                break
            table[r] = _ring_elevation(elev[sel])
        if usable:
            # A scan whose ladder is not monotone is measuring something other
            # than the beams; drop it rather than poison the average.
            try:
                validate_elevations(table, what=os.path.basename(path))
            except ValueError as exc:
                print("[nuscenes-beams] skipping {0}: {1}".format(path, exc))
                usable = False
        if usable:
            per_scan[i] = table
        total_points += int(scan.shape[0])

    used = np.isfinite(per_scan).all(axis=1)
    if not used.any():
        raise ValueError("none of the {0} sampled scans produced a usable "
                         "beam ladder".format(len(files)))

    # Per-scan estimates agree to ~0.005 deg, so the mean is the table.
    table = validate_elevations(per_scan[used].mean(axis=0))
    info = {
        "version": CACHE_VERSION,
        "sensor": "HDL-32E",
        "root": os.path.abspath(root),
        "lidar_channel": channel,
        "num_scans": int(used.sum()),
        "min_range_m": MIN_MEASURE_RANGE_M,
        "num_points": int(total_points),
        "sample_scans": [os.path.basename(p) for p, ok in zip(files, used)
                         if ok],
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elev_deg_by_ring": [float(v) for v in table],
    }
    return table, info


def read_cache(path: str) -> np.ndarray:
    """Cached table, or None when absent or unreadable."""
    try:
        with open(path, "r") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("version") != CACHE_VERSION:
        return None
    try:
        return validate_elevations(data.get("elev_deg_by_ring"),
                                   what="cached elevation table")
    except ValueError:
        return None


def write_cache(info: dict, path: str) -> bool:
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(info, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp, path)
        return True
    except OSError as exc:
        print("[nuscenes-beams] cannot write {0}: {1}".format(path, exc))
        return False


def beam_elevations(root: str = None, channel: str = "LIDAR_TOP",
                    num_scans: int = DEFAULT_NUM_SCANS, use_cache: bool = True,
                    force: bool = False, fov_down: float = None,
                    fov_up: float = None, cache_root: str = None) -> np.ndarray:
    """Per-ring elevation in degrees, measured once and then read from cache.

    Order of preference: cache -> measure from `root` -> the nominal ladder
    (only when `fov_down`/`fov_up` are given, i.e. the caller wants a
    projection rather than a measurement).
    """
    path = cache_path(cache_root)
    if use_cache and not force:
        cached = read_cache(path)
        if cached is not None:
            return cached

    if root is not None:
        table, info = measure_elevations(root, channel=channel,
                                         num_scans=num_scans)
        if use_cache:
            write_cache(info, path)
        return table

    if fov_down is None or fov_up is None:
        raise FileNotFoundError(
            "no cached beam table at {0} and no nuScenes root to measure "
            "one from".format(path))
    print("[nuscenes-beams] no scans to measure; using the nominal HDL-32E "
          "ladder over [{0}, {1}] deg".format(fov_down, fov_up))
    return nominal_elevations(fov_down, fov_up)


class CalibratedBeams:
    """Ring id -> range-image row, for a lidar whose beams are calibrated.

    Row 0 stays the TOP row, exactly as the uniform mapping's
    ``proj_y = 1 - (pitch + |fov_down|) / fov`` puts the highest elevation at
    row 0, so beams are ranked by DESCENDING elevation.  Each beam owns an
    equal-height band of rows; with H == the beam count a band is one row, and
    when H is larger the beam takes the centre row of its band.
    """

    def __init__(self, elev_deg_by_ring, H: int):
        self.elev_deg = validate_elevations(elev_deg_by_ring)
        self.n_beams = int(self.elev_deg.shape[0])
        self.H = int(H)
        if self.H < 1:
            raise ValueError("projection height must be >= 1")

        # ring id of descending-elevation rank k, and the row of that rank
        desc_rank = np.argsort(-self.elev_deg, kind="stable")
        row_of_desc_rank = np.array([self._band_row(k)
                                     for k in range(self.n_beams)],
                                    dtype=np.int64)
        self.row_of_ring = np.empty(self.n_beams, dtype=np.int64)
        self.row_of_ring[desc_rank] = row_of_desc_rank

        # Nearest-beam lookup for points with no ring: walk the ladder from the
        # bottom up, so ascending rank k maps to descending rank n-1-k.
        asc_rank = np.argsort(self.elev_deg, kind="stable")
        self._asc_elev = self.elev_deg[asc_rank]
        self._asc_row = row_of_desc_rank[::-1].copy()

    def _band_row(self, rank_desc: int) -> int:
        lo = rank_desc * self.H // self.n_beams
        hi = (rank_desc + 1) * self.H // self.n_beams
        row = lo if hi <= lo else lo + (hi - lo - 1) // 2
        return int(min(max(row, 0), self.H - 1))

    def nearest_row(self, elev: np.ndarray) -> np.ndarray:
        """Row of the beam whose elevation is closest to each point's."""
        elev = np.asarray(elev, dtype=np.float64).reshape(-1)
        i = np.searchsorted(self._asc_elev, elev)
        lo = np.clip(i - 1, 0, self.n_beams - 1)
        hi = np.clip(i, 0, self.n_beams - 1)
        take_lo = np.abs(elev - self._asc_elev[lo]) <= np.abs(
            elev - self._asc_elev[hi])
        return self._asc_row[np.where(take_lo, lo, hi)]

    def rows(self, xyz, rings=None) -> np.ndarray:
        """Range-image row of every point: by ring where known, else nearest."""
        xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        row = self.nearest_row(elevation_deg(xyz))
        if rings is None:
            return row
        rings = np.rint(np.asarray(rings, dtype=np.float64)).astype(np.int64)
        if rings.shape[0] != xyz.shape[0]:
            raise ValueError("ring column has {0} entries for {1} points".format(
                rings.shape[0], xyz.shape[0]))
        known = (rings >= 0) & (rings < self.n_beams)
        if known.any():
            row[known] = self.row_of_ring[rings[known]]
        return row
