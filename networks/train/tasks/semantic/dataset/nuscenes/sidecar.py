#!/usr/bin/env python3
# This file is covered by the LICENSE file in the root of this project.
"""Reader for the synthetic-snowfall sidecar produced by
``tools/make_snowfall_nuscenes.py``.

Why a sidecar and not an augmented copy
---------------------------------------
The snowfall simulator rewrites BOTH the positions/intensities and the labels of
a scan, and it DROPS points (intensities below a fitted threshold are removed).
Storing a full second copy of the lidar data costs ~26 GB for nuScenes
(+~1 GB of labels), which is affordable -- but the simulator takes ~12 s per
scan, so the cost that actually matters is *regeneration*, and the sidecar is
what makes an augmented dataset cheap to rebuild and cheap to toggle.

The format is lossless
----------------------
Everything the simulator changes is recoverable exactly:

* the output is a SUBSEQUENCE of the (ring-sorted) input, in input order -- so
  one ``int32`` index per output point recovers the geometry, and the dropped
  points simply have no index;
* output intensities are integers in [0, 255] (``augment`` computes
  ``new_i = int(i_max)`` and real nuScenes intensities are integral), so one
  ``uint8`` recovers them exactly;
* the channel column is OVERWRITTEN with the simulator's own 0/1/2 annotation
  (0 unaffected, 1 attenuated, 2 replaced by a snowflake), so one ``uint8``
  recovers it -- and it is what the augmented label files are derived from
  (``tools/make_snowfall_nuscenes.py``: only ``label == 2`` becomes raw 32
  snow; ``label == 1`` keeps the point's original lidarseg class, because an
  attenuated return is a REAL target with an intensity edit only);
* only the ``label == 2`` points move, and their new xyz is NOT recoverable from
  the narrowed float32 output, so those coordinates are stored verbatim.

Measured on a real 34 720-point keyframe: 76 653 bytes vs 601 240 bytes for a
float32 copy (12.7 %, ~2.5 bytes/point), and the round trip is bit-exact.

This module deliberately re-implements the read path instead of importing
``tools/snowfall_sidecar.py``: the training tree is loaded by the nix shell
from ``networks/train`` and must not depend on ``tools/`` being importable.
``tools/tests/test_snowfall_sidecar.py`` asserts the two readers agree, so the
duplication cannot drift unnoticed.
"""
import os

import numpy as np

# The simulator's channel column, which the label files are derived from.
LABEL_UNAFFECTED = 0   # point was left alone           -> original lidarseg id
LABEL_ATTENUATED = 1   # intensity lowered, xyz kept    -> original lidarseg id
LABEL_REPLACED = 2     # moved to a snowflake position   -> raw 32 (snow)

SIDECAR_SUFFIX = ".snow.npz"


class SidecarError(ValueError):
    """The sidecar does not describe the scan it is paired with."""


def _strip_ext(path):
    for ext in (".pcd.bin", ".bin"):
        if path.endswith(ext):
            return path[: -len(ext)]
    return path


def sidecar_path(scan_path):
    """``<...>/<stem>.pcd.bin`` -> ``<...>/<stem>.snow.npz``.

    This is the *scan-relative* form.  ``tools/make_snowfall_nuscenes.py``
    writes to a MIRROR tree keyed by sample token instead (see
    ``mirror_paths`` below), because real nuScenes scan stems are
    ``<log>__LIDAR_TOP__<timestamp>`` and are not derivable from a token -- so
    this form is only useful for a layout where the two happen to coincide.
    """
    return _strip_ext(scan_path) + SIDECAR_SUFFIX


def labels_path(scan_path):
    """``<...>/<stem>.pcd.bin`` -> ``<...>/<stem>.snow.labels.bin``."""
    return _strip_ext(scan_path) + ".snow.labels.bin"


def mirror_paths(snowfall_dir, scene, sample_token):
    """The paths ``make_snowfall_nuscenes.py`` actually writes.

    Output is a mirror tree under the sidecar root::

        <snowfall_dir>/snowfall/<scene>/<sample_token>.snow.npz
        <snowfall_dir>/snowfall/<scene>/<sample_token>.snow.labels.bin

    Keying on the SAMPLE TOKEN (not the scan file name) is what lets the
    augmented tree live entirely outside the dataset: nothing is written into
    the nuScenes download, and the same sidecar set can be attached to any
    scan whose token matches.
    """
    base = os.path.join(snowfall_dir, "snowfall", str(scene), str(sample_token))
    return base + SIDECAR_SUFFIX, base + ".snow.labels.bin"


def load(scan_path, sidecar_file=None):
    """Read a sidecar and return ``(index, label, intensity, xyz, n_input)``.

    ``index`` has one entry per OUTPUT point and indexes the ORIGINAL scan;
    ``xyz`` has one entry per ``label == LABEL_REPLACED`` point.
    """
    path = sidecar_file or sidecar_path(scan_path)
    with np.load(path) as data:
        index = data["idx"]
        label = data["label"]
        intensity = data["intensity"]
        xyz = data["xyz"]
        n_input = int(data["n_input"])
        # Read INSIDE the with block: closing an NpzFile sets its `zip` to None,
        # so any later item access fails with
        # "'NoneType' object has no attribute 'open'".
        # Optional key: absent in sidecars written before it was added.
        checksum = (int(data["source_checksum"])
                    if "source_checksum" in data.files else None)

    if not (index.ndim == label.ndim == intensity.ndim == 1
            and index.size == label.size == intensity.size):
        raise SidecarError(
            "sidecar {} is malformed: idx/{}, label/{}, intensity/{} must all be "
            "1-D and the same length".format(path, index.shape, label.shape,
                                             intensity.shape))
    if not np.all(np.diff(index.astype(np.int64)) > 0):
        raise SidecarError(
            "sidecar {} does not hold a strictly increasing index sequence; "
            "the augmented cloud is not a subsequence of the input and cannot "
            "be reconstructed".format(path))
    if index.size and int(index[-1]) >= n_input:
        raise SidecarError(
            "sidecar {} indexes point {} but the input has only {} points"
            .format(path, int(index[-1]), n_input))
    if int((label == LABEL_REPLACED).sum()) != xyz.shape[0]:
        raise SidecarError(
            "sidecar {} holds {} replaced coordinates but {} rows are labelled "
            "replaced".format(path, xyz.shape[0],
                              int((label == LABEL_REPLACED).sum())))
    return index, label, intensity, xyz, n_input, checksum


def _scan_checksum(scan):
    """Digest of a scan's xyz, byte-compatible with tools/snowfall_sidecar.py.

    A deliberate copy of that function: this module is loaded from
    ``networks/train`` and must not depend on ``tools/`` being importable (see
    the module docstring).  ``tools/tests/test_snowfall_dataset.py`` asserts the
    two implementations agree, so they cannot drift.
    """
    xyz = np.asarray(scan)[:, :3].astype(np.float64)
    q = np.rint(xyz * 1000.0).astype(np.int64) + (1 << 40)
    return int((q.sum(axis=0).sum()) ^ (len(xyz) * 2654435761))


def reconstruct(original_scan, sidecar_file=None, scan_path=None, strict=True):
    """Return ``(augmented (M, 5), labels (M,))`` from the ORIGINAL scan.

    ``original_scan`` is the raw ``(N, 5)`` array as read from the ``.pcd.bin``
    file (x, y, z, intensity, ring) -- NOT the cloud-plus-sidecar output.  The
    fifth column of the result is the simulator's 0/1/2 annotation, exactly as
    ``augment()`` returns it.

    ``strict`` (the default) applies two checks against the WRONG-scan failure
    mode, in order of strength:

    1. if the sidecar carries a ``source_checksum`` (written by every current
       converter) it must match the digest of `original_scan` -- this is
       complete, and catches a same-length scan from another keyframe or scene;
    2. otherwise, each REPLACED point was scaled by a single scalar, so its
       stored xyz must be parallel to the original at the recorded index.

    (2) is a heuristic: it is blind when a scan has no replaced points, and it
    can only catch a mismatch probabilistically.  It remains as a fallback for
    sidecars written before the checksum existed.
    """
    path = sidecar_file
    if path is None:
        if scan_path is None:
            raise SidecarError("need either sidecar_file or scan_path")
        path = sidecar_path(scan_path)
    original = np.asarray(original_scan, dtype=np.float32)
    if original.ndim != 2 or original.shape[1] < 4:
        raise SidecarError(
            "original scan must be (N, >=4); got {}".format(original.shape))

    index, label, intensity, xyz, n_input, checksum = load(scan_path or "", path)
    if n_input != original.shape[0]:
        raise SidecarError(
            "sidecar {} was built from a {}-point scan but the original scan "
            "has {} points; the file pair is stale".format(path, n_input,
                                                           original.shape[0]))
    if strict and checksum is not None:
        actual = _scan_checksum(original)
        if actual != checksum:
            raise SidecarError(
                "sidecar {} does not belong to this scan: its source checksum "
                "is {} but the scan hashes to {}.  The sidecar and the cloud "
                "are a mismatched pair (same point count, different scan)."
                .format(path, checksum, actual))

    augmented = original[index].copy()
    augmented[:, 3] = intensity.astype(np.float32)
    augmented[:, 4] = label.astype(np.float32)
    replaced = label == LABEL_REPLACED
    if replaced.any():
        if augmented.shape[1] < 3:
            raise SidecarError("original scan has fewer than 3 columns")
        augmented[replaced, :3] = xyz

    if strict and replaced.any():
        # A stale-pair guard that is NOT tautological: for a replaced point the
        # simulator multiplied its xyz by a SINGLE scalar (`d_scaling_factor`),
        # so the stored coordinates must be parallel to the original point at
        # the recorded index.  That is a genuine property of the pair, not of
        # this function, so a sidecar belonging to a different scan of the same
        # length (where the indices happen to be valid) is caught here.
        base = original[index[replaced], :3].astype(np.float64)
        moved = augmented[replaced, :3].astype(np.float64)
        base_norm = np.linalg.norm(base, axis=1)
        moved_norm = np.linalg.norm(moved, axis=1)
        live = base_norm > 0
        if live.any():
            cos = np.ones(base.shape[0])
            cos[live] = np.einsum(
                "ij,ij->i", base[live] / base_norm[live, None],
                moved[live] / np.maximum(moved_norm[live], 1e-12)[:, None])
            off = np.abs(np.abs(cos) - 1.0) > 1e-3
            if off.any():
                raise SidecarError(
                    "sidecar {} does not describe this scan: {} of {} replaced "
                    "points are not on the ray of the original point the "
                    "sidecar records (the simulator only scales xyz by a "
                    "scalar).  The sidecar and the cloud are a mismatched "
                    "pair.".format(path, int(off.sum()), int(replaced.sum())))
    return augmented, label


def snow_mask(label):
    """True where the simulator touched the point (attenuated or replaced).

    This is a property of the SIMULATOR MARKS in the sidecar, not of the
    training labels: only ``LABEL_REPLACED`` rows are labelled raw 32 snow by
    ``tools/make_snowfall_nuscenes.py``, because an attenuated row is a real
    return with an intensity edit.  Use it for diagnostics ("did the weather
    hit this cloud?"); never use it to build supervision.
    """
    return (label == LABEL_ATTENUATED) | (label == LABEL_REPLACED)


def snow_points(sidecar_file):
    """The sidecar's snowflake rows as ``(M, 4)`` ``[x, y, z, intensity]``.

    ``reconstruct()`` is scan-specific -- its indices, point count and source
    checksum all describe the keyframe it was built from, so it raises on any
    other scan.  The REPLACED rows are the one part of the augmentation that
    describes the WEATHER rather than the scan: they are the simulator's own
    snowflake coordinates, stored verbatim because the narrowed float32 output
    cannot recover them.  Re-projecting those coordinates onto another scan of
    the same instant is therefore meaningful, which is what the sweep pre-frame
    of ``files.temporal_source: sweep`` needs (a sweep is raw: only keyframes
    are augmented).

    The ATTENUATED rows are deliberately excluded -- they are intensity edits of
    *this* scan's points and carry no transferable geometry.
    """
    _index, label, intensity, xyz, _n_input, _checksum = load("", sidecar_file)
    field = np.zeros((xyz.shape[0], 4), dtype=np.float32)
    field[:, :3] = xyz
    field[:, 3] = intensity[label == LABEL_REPLACED].astype(np.float32)
    return field
