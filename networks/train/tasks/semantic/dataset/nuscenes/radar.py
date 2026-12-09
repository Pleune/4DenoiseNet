# This file is covered by the LICENSE file in the root of this project.
"""nuScenes radar: decode, transform into the lidar frame, rasterise.

Why this module exists
----------------------
nuScenes ships five radar sensors alongside the lidar.  A radar return is not a
point on a surface: it is a cluster with a reflectivity (RCS) and a Doppler
velocity, which is exactly the evidence a weather-denoising network is missing.
Lidar scattering off snowfall loses the return entirely; the radar return from
the same direction is untouched by optical scattering but does report a much
lower RCS for a snow cloud than for a solid object, and a snowflake returns a
radial velocity of its own.

Two channels are produced, both as (H, W) images in the SAME spherical
projection as the lidar:

    rcs       RCS in dBsm-ish units (raw `rcs` field)
    velocity  radial velocity in m/s, from the ego-compensated `vx_comp`,
              `vy_comp` fields, projected onto the line of sight

`project_radar()` is deliberately written to agree with
`LaserScan.do_range_projection()`: if the two disagreed the radar image would
not line up with the lidar image and the fusion would learn from
mis-registered data.  `tools/tests/test_radar_pipeline.py` asserts the two agree
on a grid of points, so the duplicate formula cannot silently drift.

Format
------
Radar files are ``samples/RADAR_<CHANNEL>/<log>__RADAR_<CHANNEL>__<ts>.pcd`` and
are NOT the row-major float32 layout of the lidar ``.pcd.bin``.  They are an
ASCII PCD header followed by a binary payload of 18 fields with MIXED types::

    FIELDS x y z dyn_prop id rcs vx vy vx_comp vy_comp is_quality_valid \\
           ambig_state x_rms y_rms invalid_state pdh0 vx_rms vy_rms
    SIZE   4 4 4 1 2 4 4 4 4 4 1 1 1 1 1 1 1 1
    TYPE   F F F I I F F F F F I I I I I I I I

so the decoder has to walk the header and build a struct format string -- a
plain ``fromfile`` would mis-align every field after the first int8.
"""

import os
import struct

import numpy as np

# The five radar channels, and the reference channel their points are merged
# into.  The reference is the one that is already the lidar/reference sensor in
# the devkit's own visualisations.
RADAR_CHANNELS = ["RADAR_FRONT", "RADAR_FRONT_LEFT", "RADAR_FRONT_RIGHT",
                  "RADAR_BACK_LEFT", "RADAR_BACK_RIGHT"]
RADAR_REF_CHANNEL = "RADAR_FRONT"

# Devkit-compatible default filters (see nuscenes/utils/data_classes.py):
#   invalid_state 0            -> drop invalid
#   dyn_prop 0..6              -> keep everything except 7 ("stopped")
#   ambig_state 3              -> keep ONLY unambiguous Doppler
# The ambig filter matters for the velocity channel: in any other state the
# Doppler solution is not unique and vx_comp/vy_comp cannot be believed.
RADAR_INVALID_STATES = [0]
RADAR_DYNPROP_STATES = list(range(7))
RADAR_AMBIG_STATES = [3]

# Field order of the binary payload, used when a header is missing or to verify
# one against the expected schema.
RADAR_FIELDS = ["x", "y", "z", "dyn_prop", "id", "rcs", "vx", "vy", "vx_comp",
                "vy_comp", "is_quality_valid", "ambig_state", "x_rms", "y_rms",
                "invalid_state", "pdh0", "vx_rms", "vy_rms"]

# struct codes for (TYPE, SIZE) pairs the devkit supports.
_UNPACK_LUT = {
    "F": {2: "e", 4: "f", 8: "d"},
    "I": {1: "b", 2: "h", 4: "i", 8: "q"},
    "U": {1: "B", 2: "H", 4: "I", 8: "Q"},
}

# Column indices into the decoded (18, N) array.
_COL = {name: i for i, name in enumerate(RADAR_FIELDS)}
COL_X = _COL["x"]
COL_Y = _COL["y"]
COL_Z = _COL["z"]
COL_DYNPROP = _COL["dyn_prop"]
COL_RCS = _COL["rcs"]
COL_VX_COMP = _COL["vx_comp"]
COL_VY_COMP = _COL["vy_comp"]
COL_AMBIG = _COL["ambig_state"]
COL_INVALID = _COL["invalid_state"]


class RadarFormatError(ValueError):
    """A radar file could not be decoded (bad/missing header, wrong schema)."""


# ---------------------------------------------------------------- decoding
def parse_header(lines):
    """Parse the ASCII PCD header into a dict of field lists / scalars."""
    if not lines:
        raise RadarFormatError("empty radar file")
    if not lines[0].startswith("#"):
        raise RadarFormatError(
            "expected a PCD comment as line 1, got {!r}".format(lines[0][:60]))
    meta = {}
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        key = parts[0].upper()
        if key in ("FIELDS", "SIZE", "TYPE", "COUNT"):
            meta[key] = parts[1:]
        elif key in ("WIDTH", "HEIGHT", "POINTS", "VERSION", "VIEWPOINT"):
            meta[key] = parts[1] if len(parts) > 1 else ""
        elif key == "DATA":
            meta["DATA"] = parts[1] if len(parts) > 1 else ""
            break
    for req in ("FIELDS", "SIZE", "TYPE", "WIDTH"):
        if req not in meta:
            raise RadarFormatError(
                "radar PCD header is missing {!r}; got keys {}".format(
                    req, sorted(meta)))
    if meta.get("DATA", "").lower() != "binary":
        raise RadarFormatError(
            "radar PCD must be DATA binary, got {!r}".format(meta.get("DATA")))
    counts = meta.get("COUNT", ["1"] * len(meta["FIELDS"]))
    if any(int(c) != 1 for c in counts):
        raise RadarFormatError(
            "radar PCD with COUNT != 1 is not supported: {}".format(counts))
    return meta


def struct_format(meta):
    """Build the little-endian struct format string from SIZE/TYPE lists."""
    try:
        codes = [_UNPACK_LUT[t][int(s)]
                 for t, s in zip(meta["TYPE"], meta["SIZE"])]
    except KeyError as exc:
        raise RadarFormatError(
            "unsupported radar field type/size {} (types={} sizes={})".format(
                exc, meta["TYPE"], meta["SIZE"]))
    return "<" + "".join(codes)


# struct code -> numpy dtype, for the named-record dtype the decoder reads with.
_NUMPY_LUT = {"e": "<f2", "f": "<f4", "d": "<f8", "b": "i1", "h": "<i2",
              "i": "<i4", "q": "<i8", "B": "u1", "H": "<u2", "I": "<u4",
              "Q": "<u8"}


def record_dtype(meta, n_fields):
    """A NAMED numpy dtype for the payload.

    numpy cannot build an anonymous multi-field dtype from a struct format
    string (``np.dtype('<f4f4f4')`` raises), so the fields are named here and
    read back by index in :func:`_to_matrix`.  Names are synthetic (``f0``,
    ``f1``, ...) so a file whose header lists fields in an unexpected order
    still decodes positionally, which is what upstream's struct loop does.
    """
    codes = struct_format(meta)[1:]
    if len(codes) != n_fields:
        raise RadarFormatError(
            "radar PCD header lists {} fields but {} types".format(
                n_fields, len(codes)))
    return np.dtype([("f{}".format(i), _NUMPY_LUT[c])
                     for i, c in enumerate(codes)])


def decode_radar(data, meta):
    """Binary payload + header -> (18, N) float array (raw, unfiltered)."""
    n_fields = len(meta["FIELDS"])
    if n_fields != len(RADAR_FIELDS):
        raise RadarFormatError(
            "radar PCD has {} fields, expected {} ({})".format(
                n_fields, len(RADAR_FIELDS), RADAR_FIELDS))
    dtype = record_dtype(meta, n_fields)
    point_size = dtype.itemsize
    n_points = int(meta.get("POINTS") or int(meta["WIDTH"]) * int(
        meta.get("HEIGHT", "1") or 1))
    if n_points == 0:
        return np.zeros((n_fields, 0), dtype=np.float64)
    if len(data) < n_points * point_size:
        raise RadarFormatError(
            "radar payload is {} bytes but {} points x {} bytes were declared"
            .format(len(data), n_points, point_size))
    # frombuffer over a NAMED structured dtype: one vectorised pass instead of
    # a per-point struct.unpack loop (a keyframe has ~100 returns but a sweep
    # file can have thousands, and this is on the training data path).
    records = np.frombuffer(data, dtype=dtype, count=n_points)
    return _to_matrix(records, n_fields)


def _to_matrix(records, n_fields):
    """Uniform record array -> (n_fields, N) float64 matrix."""
    out = np.zeros((n_fields, records.size), dtype=np.float64)
    for i in range(n_fields):
        out[i] = records["f{}".format(i)]
    return out


def read_radar_file(path, filters=True):
    """Decode one ``.pcd`` radar file into an (18, N) matrix.

    With ``filters=True`` the devkit's default state filters are applied, which
    is what the training pipeline wants: invalid returns removed, stopped
    objects removed, only unambiguous Doppler kept.
    """
    with open(path, "rb") as f:
        header_lines = []
        for raw in f:
            line = raw.decode("utf-8", errors="replace").strip()
            header_lines.append(line)
            if line.startswith("DATA"):
                break
        payload = f.read()
    meta = parse_header(header_lines)
    points = decode_radar(payload, meta)
    if filters:
        points = filter_points(points)
    return points


def filter_points(points, invalid_states=None, dynprop_states=None,
                  ambig_states=None):
    """Apply the devkit-compatible validity filters (mask-based, vectorised)."""
    invalid_states = (RADAR_INVALID_STATES if invalid_states is None
                      else invalid_states)
    dynprop_states = (RADAR_DYNPROP_STATES if dynprop_states is None
                      else dynprop_states)
    ambig_states = (RADAR_AMBIG_STATES if ambig_states is None
                    else ambig_states)
    if points.shape[1] == 0:
        return points
    keep = np.isin(points[COL_INVALID, :], invalid_states)
    keep &= np.isin(points[COL_DYNPROP, :], list(dynprop_states))
    keep &= np.isin(points[COL_AMBIG, :], list(ambig_states))
    return points[:, keep]


# --------------------------------------------------------------- transforms
def quaternion_to_rotation(q):
    """(w, x, y, z) -> 3x3 rotation matrix (same convention as the devkit)."""
    w, x, y, z = [float(v) for v in q]
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def transform_matrix(translation, rotation_quaternion):
    """Devkit ``transform_matrix``: 4x4 from a translation + (w,x,y,z) quat."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quaternion_to_rotation(rotation_quaternion)
    T[:3, 3] = np.asarray(translation, dtype=np.float64)
    return T


def radar_to_lidar_matrix(radar_calib, radar_pose, lidar_calib, lidar_pose):
    """4x4 mapping radar-sensor coordinates into the lidar-sensor frame.

    ``T = inv(calib_lidar) . pose_lidar^-1 . pose_radar . calib_radar``

    Both sensors ride the same vehicle and nuScenes records ONE ego pose per
    keyframe, so the two pose terms normally cancel and the chain reduces to
    ``inv(calib_lidar) . calib_radar``.  The full form is used anyway: an
    implementation that relies on the cancellation breaks silently if a dataset
    version ever decouples the sensor poses.

    ``*_calib`` are ``calibrated_sensor`` records (``translation`` +
    ``rotation``); ``*_pose`` are ``ego_pose`` records (same keys).
    """
    to_radar = transform_matrix(radar_calib["translation"], radar_calib["rotation"])
    to_lidar = transform_matrix(lidar_calib["translation"], lidar_calib["rotation"])
    radar_ego = transform_matrix(radar_pose["translation"], radar_pose["rotation"])
    lidar_ego = transform_matrix(lidar_pose["translation"], lidar_pose["rotation"])
    return (np.linalg.inv(to_lidar) @ np.linalg.inv(lidar_ego) @ radar_ego
            @ to_radar)


def apply_transform(points_xyz, T):
    """Apply a 4x4 to an (N, 3) array of positions."""
    if points_xyz.shape[0] == 0:
        return points_xyz.copy()
    homogeneous = np.hstack([points_xyz, np.ones((points_xyz.shape[0], 1))])
    return (T @ homogeneous.T).T[:, :3]


def rotate_vectors(vectors_xyz, T):
    """Rotate (N, 3) direction vectors by the ROTATION part of a 4x4.

    The translation must NOT be applied: a velocity is a direction, not a
    position.  Applying the full matrix would add the sensor offset to every
    velocity and corrupt the channel.
    """
    return vectors_xyz @ T[:3, :3].T


# -------------------------------------------------------------- projection
def spherical_cells(xyz, H, W, fov_up, fov_down, beam_elevations=None):
    """Lidar-frame points -> (row, col) range-image cells.

    This is the SAME mapping as ``LaserScan.do_range_projection()``, expressed
    in the same PRECISION: that function works on float32 point arrays, so its
    ``yaw``/``pitch``/``proj_x`` are float32 and a value sitting exactly on a
    cell boundary can floor to the other side of a float64 computation.  Doing
    the arithmetic in float64 here produced a 1-cell disagreement at a
    boundary (``raw_col == 828.0`` exactly), which is precisely the kind of
    off-by-one that silently de-registers radar from lidar.

    ``tools/tests/test_radar_pipeline.py`` asserts this agrees with
    ``LaserScan.do_range_projection()`` on every cell, so the duplicate formula
    cannot drift.

    ``beam_elevations`` (a :class:`dataset.nuscenes.beams.CalibratedBeams`) puts
    every return on the row band of the NEAREST calibrated beam.  Radar has no
    beam id of its own, and the lidar it is fused with is projected by beam, so
    passing the ladder is what keeps the two modalities in the same rows; left
    None, the uniform-angle row is used exactly as before.
    """
    xyz = np.asarray(xyz, dtype=np.float32).reshape((-1, 3))
    if xyz.shape[0] == 0:
        empty = np.zeros((0,), dtype=np.int64)
        return empty, empty, np.zeros((0,), dtype=np.float32)
    fov_up_rad = np.float32(fov_up / 180.0 * np.pi)
    fov_down_rad = np.float32(fov_down / 180.0 * np.pi)
    fov = np.float32(abs(fov_down_rad) + abs(fov_up_rad))

    depth = np.linalg.norm(xyz, 2, axis=1).astype(np.float32)
    safe_depth = np.where(depth > 0.0, depth, np.float32(1.0)).astype(np.float32)
    yaw = -np.arctan2(xyz[:, 1], xyz[:, 0])
    pitch = np.arcsin(np.clip(xyz[:, 2] / safe_depth, -1.0, 1.0))

    proj_x = 0.5 * (yaw / np.pi + 1.0)
    proj_y = 1.0 - (pitch + abs(fov_down_rad)) / fov
    proj_x = proj_x * np.float32(W)
    proj_y = proj_y * np.float32(H)
    proj_x = np.floor(proj_x)
    proj_x = np.minimum(np.float32(W - 1), proj_x)
    proj_x = np.maximum(np.float32(0), proj_x)
    proj_y = np.floor(proj_y)
    proj_y = np.minimum(np.float32(H - 1), proj_y)
    proj_y = np.maximum(np.float32(0), proj_y)
    # NaN (from a zero-length return) would make astype() undefined; it can only
    # arise from depth == 0, which safe_depth already prevents.
    col = np.nan_to_num(proj_x, nan=0.0).astype(np.int64)
    if beam_elevations is not None:
        row = beam_elevations.rows(xyz).astype(np.int64)
    else:
        row = np.nan_to_num(proj_y, nan=0.0).astype(np.int64)
    return row, col, depth


def radial_velocity(xyz, vx, vy, depth):
    """Radial velocity: project the ego-compensated velocity onto the line of
    sight (the unit vector from the sensor to the return).

    Sign convention: positive = receding, which is the usual radar convention
    and is what the Doppler of a snowflake falling away from the sensor looks
    like.  Shared by :func:`project_radar` and :func:`aggregate_radar_points`
    so the two radar paths cannot drift apart.
    """
    safe_depth = np.where(depth > 0.0, depth, 1.0)
    return (vx * xyz[:, 0] + vy * xyz[:, 1]) / safe_depth


def project_radar(points, H, W, fov_up, fov_down, rcs_col=None, vx_col=None,
                  vy_col=None, beam_elevations=None, with_depth=False):
    """Rasterise radar returns into (rcs, velocity, occupancy) images.

    ``points`` is the (18, N) matrix from :func:`read_radar_file`, already
    transformed into the lidar frame (positions) and with its velocity columns
    rotated into the lidar frame as well.

    Returns ``(rcs, velocity, mask)``, each ``(H, W)`` float32:

    * ``rcs``      highest RCS per cell (``-inf`` where empty, then 0)
    * ``velocity`` radial velocity of the same return (m/s)
    * ``mask``     1.0 where a return landed, else 0.0

    Collapsing several returns per cell by MAX RCS keeps the most confident
    return (the devkit's own convention) and, unlike "last one wins", does not
    depend on the order the sensor happened to report them in.

    ``with_depth=True`` appends a fourth array: the NEAREST return depth per
    cell (0 where the cell is empty).  It is the per-cell measurement depth
    used as the gate of :func:`beam_fill`; the nearest return is the gate that
    stops velocity bleeding onto surfaces BEHIND the scattering object.
    """
    rcs_col = COL_RCS if rcs_col is None else rcs_col
    vx_col = COL_VX_COMP if vx_col is None else vx_col
    vy_col = COL_VY_COMP if vy_col is None else vy_col

    if points.shape[1] == 0:
        out = (np.zeros((H, W), dtype=np.float32),
               np.zeros((H, W), dtype=np.float32),
               np.zeros((H, W), dtype=np.float32))
        if with_depth:
            out = out + (np.zeros((H, W), dtype=np.float32),)
        return out

    xyz = points[[COL_X, COL_Y, COL_Z], :].T
    row, col, depth = spherical_cells(xyz, H, W, fov_up, fov_down,
                                      beam_elevations=beam_elevations)

    rcs = points[rcs_col, :].astype(np.float64)
    vx = points[vx_col, :].astype(np.float64)
    vy = points[vy_col, :].astype(np.float64)
    radial = radial_velocity(xyz, vx, vy, depth)

    flat = row * W + col
    size = H * W
    # Per-cell argmax of RCS.  np.maximum.at is a ufunc method (no Python loop)
    # and is order independent, so this is the collapse-to-best-return step.
    best = np.full(size, -np.inf, dtype=np.float64)
    np.maximum.at(best, flat, rcs)

    rcs_img = best.reshape(H, W)
    mask = np.isfinite(rcs_img)
    rcs_img = np.where(mask, rcs_img, 0.0).astype(np.float32)

    vel_sum = np.zeros(size, dtype=np.float64)
    vel_cnt = np.zeros(size, dtype=np.float64)
    np.add.at(vel_sum, flat, radial)
    np.add.at(vel_cnt, flat, 1.0)
    vel_img = np.divide(vel_sum, np.maximum(vel_cnt, 1.0)).reshape(H, W)
    vel_img = np.where(mask, vel_img, 0.0).astype(np.float32)

    out = (rcs_img, vel_img, mask.astype(np.float32))
    if with_depth:
        # Nearest return per cell.  np.minimum.at is order independent, like
        # the RCS max above; `inf` initialisation marks empty cells.
        nearest = np.full(size, np.inf, dtype=np.float64)
        np.minimum.at(nearest, flat, depth.astype(np.float64))
        depth_img = np.where(mask, nearest.reshape(H, W), 0.0).astype(np.float32)
        out = out + (depth_img,)
    return out


def beam_fill(value_img, mask_img, lidar_depth, return_depth_img=None,
              radius=2, depth_tol=2.5):
    """Spread each radar return's value over its beam footprint in angular space.

    A radar beam is several degrees wide, but :func:`project_radar` lands each
    return in exactly ONE angular cell, so the velocity channel is sparse: a
    lidar pixel adjacent to a moving car sees nothing, and Doppler is only
    reachable where a return happened to quantise.  `beam_fill` gives every
    cell inside the footprint of a return that cell's velocity -- but ONLY
    where the lidar depth agrees with the return's depth:

    * ``value_img``/``mask_img``: (H, W) float32 raster of one keyframe's
      radar (velocity values; mask 1.0 where a return landed).
    * ``lidar_depth``: (H, W) float32 projected lidar range image of the SAME
      scan the grid is registered to (0 where the lidar saw nothing).
    * ``return_depth_img``: optional (H, W) per-cell radar measurement depth
      (see :func:`project_radar` ``with_depth``).  When None the source cell's
      LIDAR depth is used as the reference depth instead.
    * ``radius``: angular neighbourhood, in rows AND columns (Chebyshev).
    * ``depth_tol``: metres of allowed disagreement between the propagating
      return's depth and the target cell's lidar depth.

    Returns ``(filled_value, filled_mask)`` float32 (H, W): filled_mask is
    1.0 where a return landed directly, 0.5 where the value was BEAMED IN
    (inference), 0.0 where there is nothing -- so the network can tell
    measurement from inference.  A cell is only filled when it has lidar
    (``lidar_depth > 0``) within ``depth_tol`` of the return depth: the gate
    is what stops a car's velocity bleeding onto the wall behind the car.
    Cells with no return in range stay value 0 / mask 0.

    Deterministic and vectorised: the neighbourhood is one pair of padded
    slices per offset (no per-pixel Python loop), rows are ZERO-PADDED because
    elevation is not periodic, and columns WRAP because azimuth is periodic
    (a beam straddling the +/-180 deg seam is the same physical direction).
    The accumulated fill is the MEAN of the eligible source cells, so the
    result does not depend on channel or offset iteration order.
    """
    H, W = value_img.shape
    measured = mask_img > 0.0
    out_value = np.where(measured, value_img, 0.0).astype(np.float32)
    out_mask = np.where(measured, 1.0, 0.0).astype(np.float32)
    if radius <= 0 or W == 0 or H == 0 or not measured.any():
        return out_value, out_mask

    # Reference depth of a SOURCE cell: its radar measurement when known,
    # else its lidar depth (the caller has no radar-depth raster).
    src_depth = lidar_depth if return_depth_img is None else return_depth_img

    val_sum = np.zeros((H, W), dtype=np.float64)
    count = np.zeros((H, W), dtype=np.float64)

    def shift(img, dr, dc, dtype=None):
      """Cell (i, j) receives source cell (i + dr, j + dc), wrapped in azimuth."""
      padded = np.pad(img, ((radius, radius), (0, 0)), mode="constant",
                      constant_values=0)
      out = padded[radius + dr:radius + dr + H, :]
      if dc:
        out = np.roll(out, -dc, axis=1)
      return out if dtype is None else out.astype(dtype)

    for dr in range(-radius, radius + 1):
      for dc in range(-radius, radius + 1):
        if dr == 0 and dc == 0:
          continue
        source = shift(measured, dr, dc)
        sd = shift(src_depth, dr, dc)
        eligible = source & (sd > 0.0) & (lidar_depth > 0.0) \
            & (np.abs(lidar_depth - sd) <= depth_tol)
        if not eligible.any():
          continue
        val_sum += shift(value_img, dr, dc, np.float64) * eligible
        count += eligible

    filled = (count > 0.0) & (~measured)
    if filled.any():
        avg = np.divide(val_sum, np.maximum(count, 1.0))
        out_value = np.where(filled, avg, out_value).astype(np.float32)
        out_mask = np.where(filled, 0.5, out_mask).astype(np.float32)
    return out_value, out_mask


# ------------------------------------------------- end-fusion aggregation
#
# `radar_mode: end` feeds the network an AGGREGATED per-scan radar vector
# instead of a rasterised radar image.  A scan has a variable number of returns
# (nuScenes: a few hundred to a couple of thousand on RADAR_FRONT), so the
# vector has to be order-independent and fixed-size.  Max/min/mean per feature
# is the standard permutation-invariant pooling over a point set (the same
# idea as PointNet's max-pool, applied to the features rather than to learned
# embeddings), plus one explicit density term so "no returns" and "a few very
# weak returns" stay distinguishable.
#
# The scales are fixed physical constants, not dataset-dependent statistics:
# they keep every element O(1), which is the same regime the normalised lidar
# channels live in, so the head sees radar features of comparable magnitude.
# RCS is nuScenes' dBsm-ish value and radial velocity is m/s; the largest
# sensible values are ~50 m / ~20 dBsm / ~10 m/s, hence these denominators.
RADAR_END_FEATURES = ("x", "y", "z", "rcs", "v_radial")
RADAR_END_STATS = ("max", "min", "mean")
RADAR_END_SCALES = {"x": 50.0, "y": 50.0, "z": 20.0,
                    "rcs": 20.0, "v_radial": 10.0}
# log1p(count) / RADAR_END_COUNT_SCALE: ~0 for an empty scan, ~0.75 for 1000
# returns, ~1.0 for ~22000.  Never blows up however dense a scan is.
RADAR_END_COUNT_SCALE = 10.0
RADAR_END_DIM = len(RADAR_END_FEATURES) * len(RADAR_END_STATS) + 1


def radar_end_layout():
    """Element names of the aggregated vector, in the order they are written.

    ``RADAR_END_DIM`` is derived from ``RADAR_END_FEATURES``/``RADAR_END_STATS``,
    so a config written before a feature was added can be detected: the parser
    compares the configured width against this layout.
    """
    names = ["{}_{}".format(feat, stat)
             for feat in RADAR_END_FEATURES for stat in RADAR_END_STATS]
    names.append("log_count")
    return names


def aggregate_radar_points(points):
    """Collapse a scan's raw returns into the fixed :data:`RADAR_END_DIM` vector.

    ``points`` is the ``(18, N)`` matrix from :func:`read_radar_file` with its
    position and velocity columns already rotated into the LIDAR frame (the
    same ``merged`` matrix :func:`project_radar` consumes).  Positions are used
    as-is, so the vector is expressed in the lidar/ego frame.

    Returns a ``(RADAR_END_DIM,)`` float32 vector: for each feature the max,
    min and mean over the returns, scaled by :data:`RADAR_END_SCALES`, then
    ``log1p(N) / RADAR_END_COUNT_SCALE``.  Order independent by construction.

    A scan with NO returns (a keyframe with no radar record, a channel that is
    missing, a file whose every return is filtered out) returns EXACT zeros
    rather than raising or producing NaN -- the model must be able to run on
    data where radar is simply absent.
    """
    if points.ndim != 2 or points.shape[0] < len(RADAR_FIELDS):
        raise RadarFormatError(
            "aggregate_radar_points expects an (18, N) radar matrix, got shape "
            "{}".format(points.shape))
    n = points.shape[1]
    if n == 0:
        return np.zeros(RADAR_END_DIM, dtype=np.float32)

    xyz = points[[COL_X, COL_Y, COL_Z], :].T.astype(np.float64)
    depth = np.linalg.norm(xyz, axis=1)
    values = {
        "x": xyz[:, 0],
        "y": xyz[:, 1],
        "z": xyz[:, 2],
        "rcs": points[COL_RCS, :].astype(np.float64),
        "v_radial": radial_velocity(xyz,
                                    points[COL_VX_COMP, :].astype(np.float64),
                                    points[COL_VY_COMP, :].astype(np.float64),
                                    depth),
    }
    out = np.empty(RADAR_END_DIM, dtype=np.float32)
    k = 0
    for feat in RADAR_END_FEATURES:
        v = values[feat]
        # A non-finite return (only reachable from a corrupt file) must not
        # poison the whole vector, so the statistics ignore them.
        finite = np.isfinite(v)
        scale = RADAR_END_SCALES[feat]
        if not finite.any():
            out[k:k + 3] = 0.0
        else:
            good = v[finite]
            out[k] = good.max() / scale
            out[k + 1] = good.min() / scale
            out[k + 2] = good.mean() / scale
        k += 3
    out[k] = float(np.log1p(n)) / RADAR_END_COUNT_SCALE
    return out


# ------------------------------------------------------------- path helpers
def radar_dir_for_channel(channel):
    """``RADAR_FRONT`` -> its directory name under ``samples/``."""
    return channel


def channel_of_record(sample_data_rec, calib_by_token, channel_by_calib):
    """The sensor channel of a ``sample_data`` record.

    A REAL nuScenes ``sample_data.json`` record has NO ``channel`` field: the
    channel lives on ``sensor.json`` and is reached through the record's
    ``calibrated_sensor_token``.  Reading ``sd["channel"]`` therefore works on
    a hand-written fixture and SILENTLY finds nothing on the real download --
    which is exactly how "no radar channel resolved" shipped once already.

    The record-level ``channel`` is still honoured when present (older exports
    and the synthetic fixture carry it), but it is a fallback, never the
    primary source.
    """
    channel = sample_data_rec.get("channel")
    if channel:
        return channel
    calib_token = sample_data_rec.get("calibrated_sensor_token")
    if channel_by_calib and calib_token in channel_by_calib:
        return channel_by_calib[calib_token]
    calib = (calib_by_token or {}).get(calib_token)
    if calib is not None:
        return calib.get("channel")
    return None


def channel_by_calibrated_sensor(calib_tbl, sensor_tbl):
    """``{calibrated_sensor_token: channel}`` from the two metadata tables.

    This is the metadata path the devkit itself uses, and it is the only one
    that works on the real download.
    """
    channel_by_sensor = {s["token"]: s.get("channel") for s in sensor_tbl}
    return {c["token"]: channel_by_sensor.get(c.get("sensor_token"))
            for c in calib_tbl}


def find_radar_files(sample_data_tbl, sample_token, channel=RADAR_REF_CHANNEL,
                     channel_by_calib=None):
    """All radar ``sample_data`` records for a sample, for one channel.

    A sample has one record per channel per sweep, so this returns the
    keyframe record (``is_key_frame``) when present and the sweeps otherwise.

    ``channel_by_calib`` is REQUIRED for the real download, where the record
    carries no ``channel`` field; see :func:`channel_of_record`.
    """
    hits = [sd for sd in sample_data_tbl
            if sd.get("sample_token") == sample_token
            and channel_of_record(sd, None, channel_by_calib) == channel]
    if not hits:
        return []
    keyframes = [sd for sd in hits if sd.get("is_key_frame")]
    return keyframes or hits

# --------------------------------------------------------------------------
# radar-velocity motion plane (the `sensor.radar_motion` dataset output)
# --------------------------------------------------------------------------
# The model no longer takes radar as an input channel.  It takes a (3, H, W)
# plane that says WHERE the previous keyframe's return sat relative to the
# current one, so the temporal branch can compare a moving object against its
# own t-1 position instead of against whatever happened to occupy the bin.
#
# Channels, in the CURRENT lidar range-image grid:
#     0  dcol = (col_prev - col_cur) / W, azimuth wrapped to the shortest path
#     1  drow = (row_prev - row_cur) / H
#     2  valid: 1.0 measured return, 0.5 beamed-in cell, 0.0 nothing
#
# Sanity check that pins the sign convention: a target moving AWAY has grown in
# range, so its t-1 position was in a NEARER (smaller-index) row -> drow < 0.
# Sampling the pre-frame feature at `cur_pixel + g * (dcol, drow)` therefore
# reaches up-grid, toward where the object actually was.
# Keyframe spacing to assume when the tables carry no usable timestamps.  Both
# datasets keyframe at ~2 Hz, so 0.5 s is the honest default; a wrong dt scales
# the offsets rather than inventing them.
RADAR_MOTION_DT = 0.5


def azimuth_delta(col_prev, col_cur, n_cols):
    """Azimuth column difference wrapped to the shortest path around the ring.

    Column 0 and column ``W - 1`` are the same bearing, so a target that crossed
    the +-pi seam is 1 column away, not ``W - 1`` away.  The result lives in
    ``[-W/2, W/2)``: ``((col_prev - col_cur + W/2) % W) - W/2``.
    """
    n = float(n_cols)
    if n <= 0:
        raise ValueError("n_cols must be positive, got {}".format(n_cols))
    d = (np.asarray(col_prev, dtype=np.float64)
         - np.asarray(col_cur, dtype=np.float64))
    return np.remainder(d + n / 2.0, n) - n / 2.0


def pre_frame_positions(pos_cur, vrel, dt, ego_align=None):
    """Where each current return sat ``dt`` seconds earlier.

    ``pos_cur`` is ``(N, 3)`` in the lidar reference frame the CURRENT range
    image is built in, and ``vrel`` is the target's velocity RELATIVE to the ego
    vehicle in that same frame (nuScenes' ``vx_comp``/``vy_comp`` columns are
    already ego-compensated, and the radar merge rotates them into the lidar
    frame; the z component is absent and treated as 0).

    Two conventions, keyed off ``ego_compensate_pre_frame``:

    * ``ego_align is None`` -- the compensation the loader applies to the
      pre-frame CLOUD puts the pre grid in the CURRENT reference frame, so the
      previous position is the plain kinematic backwards step
      ``pos_prev = pos_cur - vrel * dt`` in that frame.
    * ``ego_align`` given -- the pre grid is RAW, i.e. the PRE keyframe's own
      lidar frame.  ``ego_align`` is :func:`ego_align_matrix`, which maps
      pre-frame sensor coordinates into current-frame ones, so the previous
      position in the PRE frame is the inverse rigid map of the backwards step:
      ``pos_prev = ego_align^{-1} (pos_cur - vrel * dt)``.  This is the
      ``pos_prev_global = pos_cur_global - vrel * dt`` projection expressed
      without ever leaving the sensor frames.
    """
    pos = np.asarray(pos_cur, dtype=np.float64).reshape((-1, 3))
    vel = np.asarray(vrel, dtype=np.float64)
    if vel.ndim != 2 or vel.shape[0] != pos.shape[0]:
        raise ValueError("vrel must be (N, 2) or (N, 3) with N == len(pos_cur), "
                         "got {}".format(vel.shape))
    if vel.shape[1] == 2:
        # Radar reports no vertical velocity component in either dataset; a
        # target's z never moves relative to the sensor in the keyframe step.
        vel = np.concatenate([vel, np.zeros((vel.shape[0], 1))], axis=1)
    elif vel.shape[1] != 3:
        raise ValueError("vrel must be (N, 2) or (N, 3), got {}".format(vel.shape))
    step = vel * float(dt)
    out = pos - step
    if ego_align is not None:
        A = np.asarray(ego_align, dtype=np.float64)
        R, t = A[:3, :3], A[:3, 3]
        # A^{-1} p = R^T (p - t); row-vector form is (p - t) @ R.
        out = (out - t) @ R
    return out


def radar_motion_plane(pos_cur, pos_prev, rcs, H, W, fov_up, fov_down,
                       beam_elevations=None, lidar_depth=None,
                       with_beam_fill=False):
    """The (3, H, W) radar-velocity plane, in the current lidar grid.

    ``pos_cur``/``pos_prev`` are matched ``(N, 3)`` clouds in the frame the PRE
    grid uses (see :func:`pre_frame_positions`), and ``rcs`` is one value per
    return.  Both clouds are binned with :func:`spherical_cells`, i.e. the exact
    ``LaserScan.do_range_projection()`` cells the current radar raster uses, so
    the offsets are row/column differences on the same lattice the network sees.

    Cell collapse follows :func:`project_radar`: the MAX-RCS return owns a cell
    (order independent, the devkit's convention).  Ties -- two returns of equal
    reflectivity in one cell -- go to the NEAREST one, the same tie-break the
    per-cell depth used by :func:`beam_fill` applies, and its (row, col) is then
    used for both the current and the previous pixel of that cell.

    Offsets exist ONLY at measured pixels; everything else stays exactly 0, and
    nothing is dilated or renormalized -- the values are raw grid fractions in
    ``[-0.5, 0.5]``.  With ``with_beam_fill`` the validity channel additionally
    marks 0.5 the cells :func:`beam_fill` would beam a value into (lidar depth
    must agree), while their offsets stay 0: beaming a *velocity* is a
    measurement inference, beaming an *offset* would invent motion, so the gate
    covers those gaps instead.

    Returns ``(plane, n_measured)`` with ``plane`` a ``(3, H, W)`` float32.
    """
    pos_cur = np.asarray(pos_cur, dtype=np.float64).reshape((-1, 3))
    pos_prev = np.asarray(pos_prev, dtype=np.float64).reshape((-1, 3))
    rcs = np.asarray(rcs, dtype=np.float64).reshape((-1))
    if pos_prev.shape != pos_cur.shape or rcs.shape[0] != pos_cur.shape[0]:
        raise ValueError("pos_cur, pos_prev and rcs must be matched per-return "
                         "arrays; got {} / {} / {}".format(
                             pos_cur.shape, pos_prev.shape, rcs.shape))

    plane = np.zeros((3, H, W), dtype=np.float32)
    if pos_cur.shape[0] == 0:
        return plane, 0

    row_cur, col_cur, depth_cur = spherical_cells(pos_cur, H, W, fov_up, fov_down,
                                                  beam_elevations=beam_elevations)
    row_prev, col_prev, _ = spherical_cells(pos_prev, H, W, fov_up, fov_down,
                                           beam_elevations=beam_elevations)

    size = H * W
    flat = row_cur * W + col_cur
    best = np.full(size, -np.inf, dtype=np.float64)
    np.maximum.at(best, flat, rcs)
    mask = np.isfinite(best).reshape(H, W)
    if not bool(np.any(mask)):
        return plane, 0

    # Winner per cell: max RCS, ties to the nearest return.  `lexsort` sorts by
    # the LAST key first, so primary = -rcs (descending RCS) and secondary =
    # depth (ascending).  Reversing makes the nearest of a tie the LAST writer,
    # and fancy assignment is last-write-wins.
    order = np.lexsort((depth_cur, -rcs))[::-1]
    flat_o = flat[order]
    dcol_o = azimuth_delta(col_prev[order], col_cur[order], W)
    drow_o = (row_prev[order] - row_cur[order]).astype(np.float64)

    dcol_flat = np.zeros(size, dtype=np.float64)
    drow_flat = np.zeros(size, dtype=np.float64)
    dcol_flat[flat_o] = dcol_o
    drow_flat[flat_o] = drow_o
    plane[0] = (dcol_flat.reshape(H, W) / float(W)).astype(np.float32)
    plane[1] = (drow_flat.reshape(H, W) / float(H)).astype(np.float32)

    valid = mask.astype(np.float32)
    if with_beam_fill and lidar_depth is not None:
        # Feed beam_fill a zero-valued channel so it only reports WHO would be
        # filled: the returned values stay 0, so beamed cells keep offset 0.
        _value, valid = beam_fill(np.zeros((H, W), dtype=np.float32), valid,
                                  np.asarray(lidar_depth, dtype=np.float32),
                                  return_depth_img=None)
    plane[2] = valid.astype(np.float32)
    return plane, int(np.count_nonzero(mask))
