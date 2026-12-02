#!/usr/bin/env python3
"""Run the snowfall simulator over MAN TruckScenes LiDAR keyframes.

Sibling of ``tools/make_snowfall_nuscenes.py`` for the MAN dataset
(``/mnt/TruckScenes/man-truckscenes``).  Nothing about the physics is
duplicated: the vendored simulator, the particle cache builder
(:func:`tools.snowfall_particles.ensure_all`), the lossless sidecar writer
(:func:`tools.snowfall_sidecar.write`) and the augment/index/label pipeline
(:func:`tools.make_snowfall_nuscenes.augment_keyframe`) are imported from the
nuScenes tool, because a second copy of those would drift from the first the
moment either is fixed -- which is precisely how the ring-order index bug was
found in the nuScenes path.  What IS TruckScenes-specific, and therefore lives
here:

Scan format.  TruckScenes stores LiDAR as PCL PCD (``DATA
binary_compressed``, liblzf, field-major) with fields
``x y z intensity timestamp``; :func:`dataset.mantruckscenes.pcd.read_pcd`
decodes it with numpy only.  The simulator and ``common.laserscan.LaserScan``
want ``(N, 4)`` float32 ``(x, y, z, remission)``, so ``timestamp`` is dropped
and ``intensity`` is mapped into the remission slot.  Measured over 480
``LIDAR_TOP_FRONT`` keyframes: raw intensity spans 0.004..0.500 and
``intensity * 255`` spans 1.000..255.000 with 255 distinct levels and a
max deviation from the nearest integer of 7.6e-6 -- so scaling by 255 puts the
data in the 0..255 domain the simulator's ``np.round`` / ``clip`` / 255-based
intensity model already assumes, and the sidecar's uint8 requirement holds.

Channel axis.  The simulator partitions a scan by the channel column
(``orig_pc[:, 4] == channel`` for ``channel`` in ``range(num_lasers)``).
nuScenes uses the HDL-32E's mechanical ring index.  TruckScenes PCDs carry no
ring: a scan is ~700 azimuth firings x ~26 returns, sampled at sub-degree
elevation resolution, and clustering the pooled elevations with a 0.75 deg gap
split recovers ~41 beam lines spaced ~1.43 deg (LIDAR_TOP_FRONT), ~38-42
(LIDAR_TOP_LEFT/RIGHT), ~46-48 (LIDAR_REAR), ~15-16 (LIDAR_LEFT/RIGHT, spaced
1.58 deg over only +-25 deg elevation).  We therefore use **elevation rank
within the scan** as the channel, measured from the data rather than from a
datasheet, and generate a matching calibration YAML whose ``num_lasers`` is the
measured line count.  That is an approximation of a lidar that is not
mechanically line-quantized: a point's channel is its nearest beam, and the
per-beam particle sets are still drawn from the same global density, so the
aggregate snowfall statistics match nuScenes treatment even though the per-line
geometry is not a true rotating head.

Primary channel.  Requirement was "the full 360 deg roof lidar".  Measured
answer: **there is no 360 deg channel**.  Every TruckScenes lidar covers a
sector -- the three roof units (``LIDAR_TOP_FRONT``, ``LIDAR_TOP_LEFT``,
``LIDAR_TOP_RIGHT``) each see 240 deg of azimuth with a ~120 deg gap and the
full +-45 deg elevation span, while ``LIDAR_LEFT``/``LIDAR_REAR_RIGHT`` see
~270 deg over only +-25 deg elevation and ``LIDAR_REAR`` ~195 deg.
``select_primary_channel()`` ranks channels by measured azimuth coverage and
point count and reports the choice; the repo's range-image pipeline already
uses ``LIDAR_TOP_FRONT`` as its reference frame
(:data:`dataset.mantruckscenes.ts_image.DEFAULT_REFERENCE`), which is why the
converter defaults to that name and only overrides it if the measurement says
another channel genuinely sees more.

Labels.  TruckScenes ships no lidarseg table, and the clean/noise task needs
"every real point is clean".  Untouched points therefore get raw class
``CLEAN_RAW_ID = 1`` -- ``config/labels/nuscenes-lidarseg.yaml``'s
``learning_map`` maps 1 -> 1 (CLEAN) and its ``learning_map_inv`` maps the clean
slot back to raw 1, so 1 round-trips exactly through the training LUT and the
inference inverse (1 -> 1 -> 1); raw 24 is also clean but the inverse of the
clean slot is 1, so predictions would come back as 1 anyway, and raw 1 is what
``learning_map_inv`` actually declares.  Points the simulator REPLACED (channel
2, i.e. the return became a snowflake) get raw ``SNOW_RAW_ID = 32`` exactly as
the nuScenes tool does: ``learning_map`` folds 32 into the noise slot (32 -> 2)
and ``learning_map_inv`` gives 2 -> 32, so it round-trips too, and it keeps
``sidecar.summary().raw_id_counts[32]`` comparable across datasets.  ATTENUATED
points (channel 1) keep ``CLEAN_RAW_ID``: they are real returns with an intensity
edit, and the training path reads no intensity on this task, so labeling them
snow would mark real geometry as removable (same rule as
``tools/make_snowfall_nuscenes.py``).  Raw 33 was rejected because it would need
new entries in the shared labels YAML (and would change ``lut``/``inv`` sizing
that ``tools/tests/test_run_configs.py`` asserts against).

Ego returns.  TruckScenes LiDAR DOES see the truck: the fraction of points
within 1 m of the sensor is ~7.5 % on each roof unit (a tight shell at
0.25-0.6 m) and ~31 % for ``LIDAR_REAR``, which looks straight down the
trailer.  Those points are marked ``channel = -1`` instead of being dropped:
the simulator's channel loop only ever visits ``range(num_lasers)``, so a
negative channel is never touched, and keeping them means ``n_input`` still
equals the raw scan's point count -- dropping them would make
``dataset.nuscenes.sidecar.reconstruct()`` renumber every other point.  The
radius is ``--ego-radius`` (default 1.0 m) and is reported per keyframe.

Mirror layout.  Identical to nuScenes on purpose:
``<out-root>/snowfall/<scene-name>/<sample_token>.snow.npz`` plus
``<sample_token>.snow.labels.bin``, keyed by sample token, keyframes only.
``dataset.nuscenes.parser`` resolves sidecars through
``snowfall_sidecar.mirror_paths(snowfall_dir, scene, sample_token)`` and only
replaces KEYFRAMES, so sweeps stay plain nuScenes-style clouds; a TruckScenes
training run needs the same layout and no loader change beyond pointing
``files.snowfall_dir`` at this mirror.

Known loader gap (documented, not closed here): ``reconstruct()`` overlays the
sidecar's uint8 remission onto whatever scan the loader read, so a TruckScenes
reader must scale its raw PCD intensity by 255 before reconstruction -- plain
and augmented scans have to share one intensity domain or the two differ by
255x.  That scaling belongs to the (not yet written) TruckScenes training
parser, not to this converter.
"""

import argparse
import hashlib
import json
import multiprocessing
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
TRAIN = os.path.join(REPO, "networks", "train")
SEMANTIC = os.path.join(TRAIN, "tasks", "semantic")
for path in (HERE, SEMANTIC):
    if path not in sys.path:
        sys.path.insert(0, path)

import make_snowfall_nuscenes as nsc               # noqa: E402
import snowfall_particles                          # noqa: E402
import snowfall_sidecar                            # noqa: E402
from dataset.mantruckscenes import metadata as ts_metadata   # noqa: E402
from dataset.mantruckscenes import pcd as ts_pcd             # noqa: E402

DEFAULT_ROOT = "/mnt/TruckScenes/man-truckscenes"
DEFAULT_VERSION = "v1.2-trainval"
DEFAULT_CALIB = os.path.join(REPO, "config", "snowfall",
                             "sensor_calib_truckscenes.yaml")
# Separate cache on purpose: particle combo names carry the snowfall rate and
# velocity but NOT the beam count, so a ~41-line cache would collide with the
# 32-laser nuScenes cache and silently serve HDL-32-shaped disk sets.
DEFAULT_CACHE = os.path.join(REPO, "tools", ".cache",
                             "snowfall_particles_truckscenes")

# Raw class ids; see the module docstring for why these two.
CLEAN_RAW_ID = 1
SNOW_RAW_ID = nsc.SNOW_RAW_ID          # 32

# TruckScenes intensity is a 0..0.5 float; 255x lands it in the simulator's
# 0..255 remission domain (measured integral to within 7.6e-6).
INTENSITY_SCALE = 255.0

# Beam clustering tolerance in degrees.  Measured on TruckScenes roof lidars:
# within a beam the returns are < 0.2 deg apart, between beams ~1.43 deg, so
# 0.75 deg sits in the gap.  Halving it splits beams, doubling it merges them.
DEFAULT_LINE_TOLERANCE = 0.75
# A cluster holding fewer points than this is a stray multi-path return, not a
# beam; keeping it would allocate particle sets for a beam that barely exists.
DEFAULT_MIN_LINE_POINTS = 50
DEFAULT_EGO_RADIUS = 1.0
DEFAULT_NOISE_FLOOR = 0.7

__all__ = ["read_scan", "to_remission", "elevation_deg", "measure_lines",
           "beam_lines", "beam_of", "sim_scan", "azimuth_coverage",
           "select_primary_channel", "write_calibration", "setup_simulator",
           "iter_keyframes", "process_one", "main"]


# ---------------------------------------------------------------- scan reading

def read_scan(scan_path: str) -> Tuple[np.ndarray, Dict]:
    """TruckScenes PCD -> ``(N, 4)`` float32 ``(x, y, z, remission)``.

    ``timestamp`` is dropped (it is a firing-time stamp, not a measurement the
    simulator or ``LaserScan`` uses) and ``intensity`` becomes the remission
    slot via :func:`to_remission`.
    """
    values, meta = ts_pcd.read_pcd(scan_path,
                                   fields=("x", "y", "z", "intensity"))
    if values.shape[0] == 0:
        raise ValueError(f"{scan_path}: empty point cloud")
    scan = np.empty((values.shape[0], 4), dtype=np.float32)
    scan[:, :3] = values[:, :3]
    scan[:, 3] = to_remission(values[:, 3])
    return scan, meta


def to_remission(intensity: np.ndarray) -> np.ndarray:
    """Map raw TruckScenes intensity into the 0..255 remission domain."""
    remission = np.rint(np.asarray(intensity, dtype=np.float64) * INTENSITY_SCALE)
    if remission.size and (remission.min() < 0.0 or remission.max() > 255.0):
        raise ValueError(
            f"intensity * {INTENSITY_SCALE:g} leaves the 0..255 remission "
            f"domain: [{remission.min():.3f}, {remission.max():.3f}]")
    return remission.astype(np.float32)


def elevation_deg(xyz: np.ndarray) -> np.ndarray:
    """Elevation of each point in degrees, matching the simulator's ``theta_orig``."""
    depth = np.maximum(np.linalg.norm(xyz, axis=1), 1e-6)
    return np.degrees(np.arcsin(np.clip(xyz[:, 2] / depth, -1.0, 1.0)))


# ------------------------------------------------------------------ beam lines

def measure_lines(elevations: Sequence[float], tolerance_deg: float) -> List[float]:
    """Cluster elevations into beam-line centres (sorted + gap split).

    TruckScenes samples a beam cone at sub-degree resolution, so a gap split
    recovers the lines while a hard quantisation would smear them.  Returns the
    mean elevation of each run, ascending.
    """
    values = np.sort(np.asarray(elevations, dtype=np.float64))
    if values.size == 0:
        raise ValueError("measure_lines: no elevations given")
    gaps = np.diff(values)
    starts = np.concatenate(([0], np.nonzero(gaps > tolerance_deg)[0] + 1))
    ends = np.concatenate((starts[1:], [values.size]))
    return [float(values[a:b].mean()) for a, b in zip(starts, ends)]


def beam_lines(elevations: Sequence[float], tolerance_deg: float,
               min_points: int) -> List[float]:
    """Beam lines kept after dropping clusters with too few points.

    A cluster holding ``min_points`` returns is a stray (or a partially
    occluded) beam, not one of the sensor's lines; dropping it keeps the
    channel axis the same length as the real beam count.
    """
    values = np.sort(np.asarray(elevations, dtype=np.float64))
    if values.size == 0:
        raise ValueError("beam_lines: no elevations to cluster")
    gaps = np.diff(values)
    breaks = np.nonzero(gaps > float(tolerance_deg))[0]
    starts = np.concatenate(([0], breaks + 1))
    ends = np.concatenate((breaks + 1, [values.size]))
    kept = [float(values[s:e].mean())
            for s, e in zip(starts, ends) if (e - s) >= int(min_points)]
    if not kept:
        raise ValueError("beam_lines: no elevation cluster reaches {} points"
                         " ({} clusters found; lower --min-line-points)"
                         .format(min_points, starts.size))
    return kept


def beam_of(elevations: np.ndarray, lines: Sequence[float]) -> np.ndarray:
    """Nearest beam-line index per point; midpoints are the cell boundaries."""
    edges = (np.asarray(lines, dtype=np.float64)[1:] +
             np.asarray(lines, dtype=np.float64)[:-1]) / 2.0
    return np.searchsorted(edges, np.asarray(elevations, dtype=np.float64))


def sim_scan(scan: np.ndarray, lines: Sequence[float],
             ego_radius: float) -> Tuple[np.ndarray, int, int]:
    """Attach a simulator channel id, giving unmodelled returns an unusable one.

    ``channel = -1`` is never visited by ``augment()``'s
    ``for channel in range(num_channels)`` loop, so those points pass through
    untouched and stay in the cloud (keeping ``n_input`` equal to the file's
    point count).  Two kinds of points get it:

    * ego returns inside ``ego_radius`` (measured 7.5% of a LIDAR_TOP_FRONT
      keyframe); and
    * returns beyond ``SIM_MAX_RANGE``.  ``process_single_channel`` builds a
      range profile of length ``ceil(120 * 10 + c * tau_h * 10) = 1230`` and
      indexes it at ``ceil(r_j * 10)`` where ``r_j`` is the original range, so a
      187 m return walks off the end (observed as
      ``IndexError: index 1874 is out of bounds for axis 0 with size 1230``).
      nuScenes never exceeds 120 m; TruckScenes roof lidars do (up to ~200 m),
      and the simulator's own ``lidar_range = 120`` cannot model them anyway.

    Returns ``(scan5, n_ego, n_far)``.
    """
    channels = beam_of(elevation_deg(scan[:, :3]), lines).astype(np.float32)
    distance = np.linalg.norm(scan[:, :3], axis=1)
    ego = distance < ego_radius
    far = distance >= SIM_MAX_RANGE
    channels[ego | far] = -1.0
    out = np.empty((scan.shape[0], 5), dtype=np.float32)
    out[:, :4] = scan
    out[:, 4] = channels
    return out, int(ego.sum()), int(far.sum())


# ---------------------------------------------------------------- measurement

def azimuth_coverage(xyz: np.ndarray, bins: int = 360) -> Tuple[float, int]:
    """``(span_deg, occupied_bins)`` of one cloud's azimuth footprint."""
    azimuth = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
    counts = np.bincount(
        np.minimum((np.floor(azimuth).astype(np.int64) + bins) % bins, bins - 1),
        minlength=bins)
    occupied = int((counts > 0).sum())
    return float(azimuth.max() - azimuth.min()), occupied


# A roof-mounted unit sees the full vertical field; a side pod does not.
# TruckScenes has no 360 deg channel at all (measured on v1.2-trainval:
# LIDAR_LEFT/LIDAR_RIGHT cover 272 deg of azimuth but only -25..+15 deg of
# elevation, while the three roof lidars cover 240 deg of azimuth and the full
# -45..+45 deg field).  Snowfall augmentation wants the roof unit: its beams
# sweep the whole sky, which is where the particle field lives, and it is the
# frame the rest of the repo treats as canonical (ts_image.DEFAULT_REFERENCE).
ROOF_MIN_ELEVATION_SPAN_DEG = 60.0
CANONICAL_CHANNEL = "LIDAR_TOP_FRONT"


def select_scenes(db, patterns: Sequence[str]) -> List[str]:
    """Resolve ``--scene`` values into scene names.

    TruckScenes scene names are ``scene-<log uuid>-<index>`` and its weather /
    day / area attributes live in the scene ``description``
    (``'weather.clear;area.parking;daytime.noon;...'``), so a value matches
    either an exact name/token or a substring of the description -- the same
    convention ``tools/render_truckscenes_radar.py`` uses.  Results are sorted
    by name so a run is reproducible.
    """
    records = db.scene_records()
    if not patterns:
        return sorted(row["name"] for row in records)
    matched: List[str] = []
    for pattern in patterns:
        hits = [row["name"] for row in records
                if row["name"] == pattern or row["token"] == pattern
                or pattern in row.get("description", "")]
        if not hits:
            raise SystemExit(
                "no TruckScenes scene matches {!r}; names look like {!r} and "
                "descriptions look like {!r}".format(
                    pattern, records[0]["name"], records[0]["description"]))
        matched.extend(hits)
    return sorted(set(matched))


def select_primary_channel(db, scenes: Sequence[str], *,
                           scans_per_scene: int = 1,
                           channel: Optional[str] = None) -> Dict:
    """Rank the LiDAR channels by measured coverage and pick the primary one.

    Returns a dict with ``channel`` (the winner), ``coverage`` (per-channel
    measurements) and ``reason`` (why that channel won).
    """
    measurements = {}
    for name in ts_metadata.LIDAR_CHANNELS:
        if channel is not None and name != channel:
            continue
        spans, bins, points, elevations = [], [], [], []
        for scene_name in scenes[:4]:
            for sample in db.samples_of_scene(db.scene(scene_name)["token"])[:scans_per_scene]:
                record = db.keyframes.get(sample["token"], {}).get(name)
                if record is None:
                    continue
                path = db.data_path(record["filename"])
                if not os.path.isfile(path):
                    continue
                values, _meta = ts_pcd.read_pcd(path,
                                                fields=("x", "y", "z", "intensity"))
                span, occupied = azimuth_coverage(values[:, :3])
                spans.append(span)
                bins.append(occupied)
                points.append(int(values.shape[0]))
                elevations.append(elevation_deg(values[:, :3]))
        if not bins:
            continue
        measurements[name] = {
            "azimuth_span_deg": round(float(np.median(spans)), 1),
            "azimuth_bins": int(np.median(bins)),
            "points_per_scan": int(np.median(points)),
            "elevation_min_deg": round(float(np.concatenate(elevations).min()), 2),
            "elevation_max_deg": round(float(np.concatenate(elevations).max()), 2),
        }
    if not measurements:
        raise SystemExit("no LiDAR scans found to measure; check --root/--version "
                         "and --scene")
    for entry in measurements.values():
        entry["elevation_span_deg"] = round(
            entry["elevation_max_deg"] - entry["elevation_min_deg"], 2)
    roof = {name: entry for name, entry in measurements.items()
            if entry["elevation_span_deg"] >= ROOF_MIN_ELEVATION_SPAN_DEG}
    pool = roof or measurements
    reason = "roof lidar (elevation span >= %.0f deg)" % ROOF_MIN_ELEVATION_SPAN_DEG
    if not roof:
        reason = "no channel covers the full vertical field; widest azimuth"
    widest = max(entry["azimuth_bins"] for entry in pool.values())
    # All three roof units see ~240 deg of azimuth, and the occupied-bin count
    # wobbles by a couple of bins between sampled scans (measured: TOP_FRONT 237
    # vs TOP_LEFT 240 vs TOP_RIGHT 239).  A narrow tie window therefore makes the
    # winner depend on which scenes were sampled, so the canonical frame wins
    # outright whenever it is a roof channel: the mirror must key the channel a
    # TruckScenes loader reads (ts_image.DEFAULT_REFERENCE), and the other two
    # roof units buy nothing for the cost of re-keying the mirror.
    if CANONICAL_CHANNEL in pool:
        winner = CANONICAL_CHANNEL
        reason += ("; %s is a roof channel, so it wins by canonical-frame rule "
                   "(azimuth %s of %s bins)" % (
                       winner, pool[winner]["azimuth_bins"], widest))
    else:
        tied = [name for name, entry in pool.items()
                if entry["azimuth_bins"] >= widest - 1]
        winner = max(tied, key=lambda name: pool[name]["points_per_scan"])
        reason += "; widest azimuth, then most points per scan"
    return {"channel": winner, "coverage": measurements, "reason": reason}


def write_calibration(path: str, lines: Sequence[float], *,
                      num_lasers: Optional[int] = None,
                      channel: str = "",
                      beam_pitch_deg: Optional[float] = None) -> str:
    """Write the simulator calibration YAML for a measured beam set."""
    import yaml

    lines = list(lines)
    if num_lasers is not None and num_lasers != len(lines):
        raise ValueError(f"write_calibration: num_lasers={num_lasers} but "
                         f"{len(lines)} lines")
    lasers = [{
        "laser_id": index,
        "vert_correction": float(np.radians(centre)),
        "rot_correction": 0.0,
        "dist_correction": 1.0,
        "dist_correction_x": 1.0,
        "dist_correction_y": 1.0,
        "horiz_offset_correction": 0.0,
        "vert_offset_correction": 0.0,
        # Same optical constants as the HDL-32 calibration the simulator
        # ships with (tools/make_sensor_calib.py).
        "focal_distance": 16.0,
        "focal_slope": 0.7,
        "min_intensity": 0,
    } for index, centre in enumerate(lines)]

    pitch = beam_pitch_deg
    if pitch is None and len(lines) > 1:
        pitch = float(np.median(np.diff(sorted(lines))))
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as handle:
        handle.write(
            "# TruckScenes beam calibration for the vendored snowfall simulator.\n"
            "# GENERATED by tools/make_snowfall_truckscenes.py -- re-run it, do not edit.\n"
            "#\n"
            "# num_lasers / vert_correction are MEASURED from real scans: the pooled\n"
            "#   elevation histogram of the channel is split at gaps > tolerance, so each\n"
            "#   entry is the mean elevation of one beam.  TruckScenes has no ring index,\n"
            "#   so the simulator's channel axis here is the elevation rank within the\n"
            "#   scan (see tools/make_snowfall_truckscenes.py's docstring).\n"
            "# focal_distance / focal_slope / min_intensity: copied from the HDL-32E\n"
            "#   approximation in config/snowfall/sensor_calib_hdl32.yaml; TruckScenes\n"
            "#   publishes no intensity-model table, and only the intensity re-mapping\n"
            "#   curve depends on them.\n"
            "# dist_correction and the offset corrections are unused by augment().\n"
            "# channel: {}\n"
            "# beam pitch: {:.3f} deg\n".format(channel or "auto",
                                                pitch if pitch is not None else float("nan"))
        )
        yaml.safe_dump({"num_lasers": len(lines), "lasers": lasers},
                       handle, default_flow_style=False, sort_keys=False)
    return path


def setup_simulator(calib: str):
    """Point the vendored simulator at the TruckScenes calibration."""
    sim = nsc._setup_simulator()
    sim.set_sensor_calibration(sensor_yaml=calib)
    return sim


def estimate_ground_height(xyz: np.ndarray) -> float:
    """Sensor height above the road, derived from a plane fit (not a median).

    ``wet_ground.planes.calculate_plane`` picks ground candidates from a band
    around a *known* sensor height (see :func:`apply_ground_band`), so the band
    has to be measured, not assumed.  A slab median is biased here: TruckScenes
    roof lidars see walls and cargo between the road and the sensor (measured:
    median z of the 3..40 m slab is -1.06 m while the road plane sits at
    -1.98 m), and a wrong band yields a garbage near-vertical plane.

    Instead sweep candidate heights and keep the one whose fitted plane is both
    near-horizontal and carries the most returns, then re-read the road height
    from that plane at the sensor origin.
    """
    from wet_ground import planes as snow_planes

    candidates = np.round(np.arange(-0.5, -3.25, -0.25), 2)
    best = None
    for height in candidates:
        snow_planes.set_ground_band(sensor_height=float(height),
                                   dz=GROUND_BAND_DZ, x_range=GROUND_BAND_XY)
        w, h = snow_planes.calculate_plane(np.asarray(xyz, dtype=np.float32))
        if w[2] >= -0.9:                     # near-vertical plane: not the road
            continue
        side = np.abs(np.asarray(xyz, dtype=np.float32) @ w + h)
        n = int((side < 0.5).sum())
        if best is None or n > best[0]:
            best = (n, float(-h / w[2]))
    if best is None or best[0] < 100:
        raise ValueError(
            "estimate_ground_height: no near-horizontal ground plane found "
            f"({0 if best is None else best[0]} candidate returns); pass "
            "--ground-height explicitly")
    return best[1]


# TruckScenes reflectance is a normalized 0..1 value, not HDL-32E 8-bit
# reflectivity, so the simulator's ground-reflectance noise model (calibrated on
# nuScenes) sits above most of our cloud and would delete ~98% of the points
# (measured: 18114 -> 170 with noise_floor 0.7).  Keep every point instead, the
# same way a degenerate ground set is handled, unless --ground-threshold says
# otherwise.  The removal fraction is scale-invariant, so rescaling remission
# cannot fix this; the knob has to disable the filter.
GROUND_THRESHOLD_ENV = "SNOWFALL_GROUND_THRESHOLD"
SIM_MAX_RANGE = 120.0        # the simulator's hardcoded lidar_range

# The band is module state in the vendored simulator, so every worker process
# sets it before augmenting.  x_range spans both directions because TruckScenes
# roof lidars look backwards too (nuScenes' forward-only 3..50 m band would drop
# most of a 240 deg sector); the z window is what actually isolates the road.
GROUND_BAND_DZ = (-0.6, 0.2)
GROUND_BAND_XY = (-50.0, 50.0)


def apply_ground_band(height: float) -> None:
    """Retarget the simulator's ground-candidate band for this sensor."""
    from wet_ground import planes as snow_planes
    snow_planes.set_ground_band(sensor_height=float(height),
                               dz=GROUND_BAND_DZ, x_range=GROUND_BAND_XY)


# ------------------------------------------------------------------ keyframes

def iter_keyframes(db, scenes: Sequence[str], channel: str,
                   limit: Optional[int] = None) -> List[Tuple[str, str, str]]:
    """``[(scene_name, sample_token, scan_path)]`` for one LiDAR channel.

    TruckScenes marks every sample's LiDAR record as a key frame, so this is
    "one scan per sample"; ``limit`` caps the count across scenes in scene-name
    order, matching the nuScenes tool's behaviour.
    """
    jobs = []
    for scene_name in scenes:
        scene = db.scene(scene_name)
        for sample in db.samples_of_scene(scene["token"]):
            record = db.keyframes.get(sample["token"], {}).get(channel)
            if record is None:
                continue
            path = db.data_path(record["filename"])
            if not os.path.isfile(path):
                continue
            jobs.append((scene_name, sample["token"], path))
            if limit is not None and len(jobs) >= limit:
                return jobs
    return jobs


# ------------------------------------------------------------------ processing

def _process_one_impl(args: Dict) -> Dict:
    scan_path = args["scan_path"]
    out_root = args["out_root"]
    scene_name = args["scene"]
    sample_token = args["sample_token"]
    sidecar_path, labels_path = nsc.output_paths(out_root, scene_name, sample_token)
    if not args["force"] and nsc.complete_pair(out_root, scene_name, sample_token,
                                               scan_points=None):
        return {"scene": scene_name, "sample_token": sample_token, "skipped": True}

    os.environ.setdefault("SNOWFALL_THREADS", "1")
    # Ground-noise filter off by default for this dataset (see the constant).
    os.environ[GROUND_THRESHOLD_ENV] = "1" if args.get("ground_threshold") else "0"
    sim = args.get("sim")
    if sim is None:
        sim = setup_simulator(args["calib"])
        args["sim"] = sim
    # calculate_plane()'s ground band is module state, and each worker is its own
    # process, so retarget it here rather than trusting main()'s value.
    apply_ground_band(args["ground_height"])

    scan, _meta = read_scan(scan_path)
    lines = args["lines"]
    sim_input, n_ego, n_far = sim_scan(scan, lines, args["ego_radius"])

    digest = hashlib.sha256(sample_token.encode()).digest()
    rng = np.random.default_rng(args["seed"] + int.from_bytes(digest[:8], "little"))
    # Every real TruckScenes point is clean; only the simulator's REPLACED
    # (channel 2) marks become raw 32 inside augment_keyframe.  ATTENUATED
    # (channel 1) rows are real returns with an intensity edit and stay
    # CLEAN_RAW_ID.
    labels = np.full(scan.shape[0], CLEAN_RAW_ID, dtype=np.uint8)

    result = nsc.augment_keyframe(sim_input, labels, args["combos"], rng,
                                  sim=sim, noise_floor=args["noise_floor"])

    # The masked rows carry channel -1 so the simulator never touches them.
    # `snowfall_sidecar.write` requires the channel column to be 0/1/2
    # (NotLosslessError otherwise), and -1 would cast to 255, so collapse the
    # masked rows to LABEL_UNAFFECTED (0) -- which is exactly what they are.
    augmented = result["augmented"]
    augmented[augmented[:, 4] < 0, 4] = 0.0
    result["augmented"] = augmented

    # The sidecar's `original` must have the SAME column count as the augmented
    # cloud the simulator returned (5, channel column included), and it must be in
    # file order -- `sim_input` is only channel-ranked, never reordered.  The
    # loader-side reader hashes only xyz and indexes rows positionally, so its
    # 4-column ×255 scan still matches this 5-column one row for row.
    original = sim_input
    tmp_sidecar = nsc._tmp_sidecar_path(sidecar_path)
    snowfall_sidecar.write(tmp_sidecar, original, result["augmented"],
                           index=result["index"])
    os.replace(tmp_sidecar, sidecar_path)
    tmp_labels = nsc._tmp_labels_path(labels_path)
    result["labels"].tofile(tmp_labels)
    os.replace(tmp_labels, labels_path)

    touched = result["augmented"][:, 4] != 0
    counts = np.bincount(result["labels"], minlength=SNOW_RAW_ID + 1)
    record = {
        "scene": scene_name,
        "sample_token": sample_token,
        "channel": args["channel"],
        "n_input": int(scan.shape[0]),
        "n_output": int(result["augmented"].shape[0]),
        "n_ego_masked": n_ego,
        "n_far_masked": n_far,
        "snowfall_rate": result["combo"]["snowfall_rate"],
        "terminal_velocity": result["combo"]["terminal_velocity"],
        "bucket": result["combo"]["bucket"],
        "attenuated": int((result["augmented"][:, 4] == nsc.ATTENUATED).sum()),
        "replaced": int((result["augmented"][:, 4] == nsc.REPLACED).sum()),
        "snow_labels": int(counts[SNOW_RAW_ID]),
        "clean_labels": int(counts[CLEAN_RAW_ID]),
        "skipped": False,
    }
    if not touched.any():
        # A degenerate ground set makes the simulator return the cloud
        # unchanged; the pair is valid but it is not an augmented keyframe, so
        # flag it exactly as the nuScenes tool does.
        record["error"] = ("no snow applied: the simulator returned an "
                           "unmodified cloud (degenerate ground set)")
    return record


def process_one(args: Dict) -> Dict:
    """Worker entry point: augment one keyframe; never raises.

    Same contract as ``make_snowfall_nuscenes.process_one``: a long unattended
    pass must not lose the finished keyframes because one scan is unusual, and a
    half-written pair is worse than none (the reader requires both files), so
    both outputs and both temporary siblings are removed on failure.
    """
    sidecar_path, labels_path = nsc.output_paths(args["out_root"], args["scene"],
                                                 args["sample_token"])
    if not args["force"] and nsc.complete_pair(args["out_root"], args["scene"],
                                               args["sample_token"]):
        return {"scene": args["scene"], "sample_token": args["sample_token"],
                "skipped": True}
    try:
        return _process_one_impl(args)
    except Exception as error:  # noqa: BLE001 - see the docstring
        import traceback
        for path in (sidecar_path, labels_path,
                     nsc._tmp_sidecar_path(sidecar_path),
                     nsc._tmp_labels_path(labels_path)):
            try:
                if os.path.isfile(path):
                    os.remove(path)
            except OSError:
                pass
        return {"scene": args["scene"], "sample_token": args["sample_token"],
                "error": "%s: %s" % (type(error).__name__, error),
                "traceback": traceback.format_exc(limit=8), "skipped": False}


def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog="Requires the vendored simulator; run inside nix develop.")
    parser.add_argument("--root", default=DEFAULT_ROOT,
                        help="TruckScenes dataset root (default: {})".format(DEFAULT_ROOT))
    parser.add_argument("--out-root", required=True,
                        help="mirror root; sidecars go under <out-root>/snowfall/<scene>/")
    parser.add_argument("--version", default=DEFAULT_VERSION,
                        help="metadata version (default: {})".format(DEFAULT_VERSION))
    parser.add_argument("--scene", action="append", default=None,
                        help="scene name, repeatable (default: every scene)")
    parser.add_argument("--limit", type=int, default=None,
                        help="max keyframes across the selected scenes")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise-floor", type=float, default=DEFAULT_NOISE_FLOOR,
                        help="ground/noise threshold quantile (default: {})".format(
                            DEFAULT_NOISE_FLOOR))
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE,
                        help="particle cache; keep it SEPARATE from the nuScenes "
                             "cache because combo names do not carry the beam count")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--force", action="store_true",
                        help="re-convert keyframes that already have a valid pair")
    parser.add_argument("--report", default=None, help="write a JSON report here")
    parser.add_argument("--progress", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--lidar-channel", default=None,
                        help="force a LiDAR channel instead of the measured winner")
    parser.add_argument("--calib", default=DEFAULT_CALIB,
                        help="calibration YAML to write/use (default: {})".format(
                            DEFAULT_CALIB))
    parser.add_argument("--ego-radius", type=float, default=DEFAULT_EGO_RADIUS,
                        help="mask points closer than this as ego returns (default: {})".format(
                            DEFAULT_EGO_RADIUS))
    parser.add_argument("--ground-height", type=float, default=None,
                        help="sensor height above the road used to centre the "
                             "simulator's ground-candidate band (default: measured "
                             "from the pooled scans)")
    parser.add_argument("--ground-threshold", action="store_true",
                        help="keep the simulator's nuScenes-calibrated ground "
                             "noise filter, which removes ~98% of a TruckScenes "
                             "scan because its reflectance is normalized 0..1 "
                             "(default: filter disabled, so no real point is "
                             "dropped on intensity)")
    parser.add_argument("--line-tolerance", type=float, default=DEFAULT_LINE_TOLERANCE,
                        help="elevation gap that separates beam lines (default: {} deg)".format(
                            DEFAULT_LINE_TOLERANCE))
    parser.add_argument("--min-line-points", type=int, default=DEFAULT_MIN_LINE_POINTS,
                        help="drop beam lines holding fewer points than this")
    parser.add_argument("--measure-scans", type=int, default=6,
                        help="scans pooled to measure the beam lines (default: 6)")
    parser.add_argument("--calib-only", action="store_true",
                        help="measure + write the calibration, convert nothing")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    # Read by the vendored simulator in every worker process.
    os.environ[GROUND_THRESHOLD_ENV] = "1" if args.ground_threshold else "0"
    db = ts_metadata.TruckScenes(args.root, version=args.version)
    scenes = select_scenes(db, args.scene)
    if not scenes:
        raise SystemExit(f"no scenes in {args.root}/{args.version}")
    print("TruckScenes {} ({} scene(s) selected)".format(args.version, len(scenes)))

    choice = select_primary_channel(db, scenes, channel=args.lidar_channel)
    channel = choice["channel"]
    print("primary LiDAR channel: {}".format(channel))
    for name, measurement in sorted(choice["coverage"].items()):
        print("  {:16s} azimuth {} deg / {} of 360 bins, {:>6d} pts/scan, "
              "elev {:+.1f}..{:+.1f} deg".format(
                  name, measurement["azimuth_span_deg"],
                  measurement["azimuth_bins"], measurement["points_per_scan"],
                  measurement["elevation_min_deg"], measurement["elevation_max_deg"]))

    # Measure the beam lines on the chosen channel.
    measure = iter_keyframes(db, scenes, channel, limit=args.measure_scans)
    if not measure:
        raise SystemExit(f"no {channel} keyframes available")
    elevations = []
    heights = []
    for _scene, _token, path in measure:
        scan, _meta = read_scan(path)
        elevations.append(elevation_deg(scan[:, :3]))
        heights.append(estimate_ground_height(scan[:, :3]))
    ground_height = args.ground_height
    if ground_height is None:
        ground_height = float(np.median(heights))
    apply_ground_band(ground_height)
    print("ground band: sensor at z {:.2f} m (median of {} scan(s)), window {} m, "
          "x {:.0f}..{:.0f} m".format(ground_height, len(heights), GROUND_BAND_DZ,
                                      GROUND_BAND_XY[0], GROUND_BAND_XY[1]))
    lines = beam_lines(np.concatenate(elevations), args.line_tolerance,
                       args.min_line_points)
    pitch = float(np.median(np.diff(lines))) if len(lines) > 1 else float("nan")
    print("beam lines: {} (pitch {:.3f} deg, elev {:.2f}..{:.2f} deg, "
          "{} scan(s) pooled)".format(len(lines), pitch, min(lines), max(lines),
                                      len(measure)))
    write_calibration(args.calib, lines, channel=channel, beam_pitch_deg=pitch)
    print("calibration: {}".format(args.calib))
    if args.calib_only:
        return 0

    combos = snowfall_particles.ensure_all(cache_dir=args.cache_dir, seed=args.seed,
                                           force=False, verbose=True,
                                           num_lasers=len(lines))
    print("particle sets: {}".format(", ".join(
        "{} ({} mm/h, {} m/s)".format(c["prefix"], c["snowfall_rate"],
                                      c["terminal_velocity"]) for c in combos)))

    keyframes = iter_keyframes(db, scenes, channel, limit=args.limit)
    if not keyframes:
        raise SystemExit("no keyframes to convert")
    print("{} keyframe(s) to convert (channel {}, ego radius {} m, "
          "ground filter {})".format(
              len(keyframes), channel, args.ego_radius,
              "on" if args.ground_threshold else "off"))

    jobs = [{
        "scan_path": path, "out_root": args.out_root, "scene": scene,
        "sample_token": token, "combos": combos, "seed": args.seed,
        "noise_floor": args.noise_floor, "force": args.force,
        "calib": args.calib, "lines": lines, "channel": channel,
        "ego_radius": args.ego_radius, "ground_height": ground_height,
        "ground_threshold": args.ground_threshold,
        "sim": None,
    } for scene, token, path in keyframes]

    started = time.time()
    records = []
    progress = nsc._make_progress(len(jobs), args.progress)
    if args.jobs > 1:
        # Workers each hold their own simulator handle; `sim` is left None so
        # nothing unpicklable crosses the process boundary.
        with multiprocessing.Pool(args.jobs) as pool:
            for record in pool.imap_unordered(process_one, jobs):
                records.append(record)
                progress(record)
    else:
        sim = setup_simulator(args.calib)
        for job in jobs:
            job["sim"] = sim
            record = process_one(job)
            records.append(record)
            progress(record)
    progress.close()

    elapsed = time.time() - started
    converted = [r for r in records if not r.get("skipped") and not r.get("error")]
    failed = [r for r in records if r.get("error")]
    n_in = sum(int(r.get("n_input", 0)) for r in converted)
    n_out = sum(int(r.get("n_output", 0)) for r in converted)
    n_snow = sum(int(r.get("snow_labels", 0)) for r in converted)
    print("processed {} keyframe(s) in {:.1f} min ({:.1f} s/scan)".format(
        len(converted), elapsed / 60.0,
        elapsed / max(1, len(converted) + len(failed))))
    if n_out:
        print("points: {} -> {} ({} dropped), {} snow-labelled raw {} "
              "({:.2f}% of the augmented cloud)".format(
                  n_in, n_out, n_in - n_out, n_snow, SNOW_RAW_ID,
                  100.0 * n_snow / n_out))
    for record in failed:
        print("FAILED {} {}: {}".format(record.get("scene"),
                                        str(record.get("sample_token"))[:8],
                                        record["error"]))
    if args.report:
        payload = {
            "root": args.root, "version": args.version, "channel": channel,
            "coverage": choice["coverage"], "num_lasers": len(lines),
            "beam_pitch_deg": pitch, "calib": args.calib,
            "ego_radius": args.ego_radius, "clean_label_id": CLEAN_RAW_ID,
            "snow_label_id": SNOW_RAW_ID,
            "elapsed_s": elapsed, "converted": len(converted),
            "failed": len(failed), "n_input": n_in, "n_output": n_out,
            "snow_points": n_snow, "records": records,
            "config": vars(args),
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.report)) or ".",
                    exist_ok=True)
        with open(args.report, "w") as handle:
            json.dump(payload, handle, indent=2)
        print("report: {}".format(args.report))
    return 2 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
