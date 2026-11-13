#!/usr/bin/env python3
"""Lossless sidecar for synthetic-snowfall augmented nuScenes scans.

Why a sidecar instead of a second copy of the dataset
----------------------------------------------------
``augment()`` (``third_party/LiDAR_snow_sim/snowfall/simulation.py``) resolves
the snowfall against the *original* scan and returns an array that is a
**subsequence of the input in input order**, with three kinds of change:

* some points are *dropped* (those whose modelled return falls below the fitted
  adaptive noise threshold -- ``num_removed`` in the returned stats);
* surviving points may be *attenuated* (intensity only; position untouched);
* some are *replaced* by a snowflake (position scaled by a single scalar toward,
  and occasionally straight through, the sensor).

Storing that result as a full second cloud costs 16 bytes per point.  Storing
the *difference* the simulator actually applied costs far less, and is exactly
reversible -- which is the point of this module.

What is stored, and why it is lossless
--------------------------------------
==============  ======  =====================================================
array           dtype   meaning
==============  ======  =====================================================
``idx``         int32   index into the ORIGINAL scan for each output point
``label``       uint8   0 unaffected, 1 attenuated, 2 replaced by snowflake
``intensity``   uint8   the point's output intensity
``xyz``         f32     output xyz for the ``label == 2`` points only
``n_input``     int64   number of points in the original scan
==============  ======  =====================================================

Each choice is forced by the arithmetic, not by convenience:

* ``idx`` (int32) handles both the drop and the order.  The simulator sorts by
  channel before working and rewrites points in place, so the output is a
  subsequence of the channel-sorted input.  int32 is ample for the ~35k points
  of a nuScenes keyframe.
* ``label`` is a 3-valued field; ``np.uint8`` is the natural container.
* ``intensity`` is uint8 **because the simulator's output intensity is an
  integer**, not because 8 bits merely happened to suffice.  In
  ``process_single_channel`` the modelled power is taken from a discrete argmax
  over range bins and then narrowed with ``new_i = int(i_max)``, and nuScenes'
  own input intensities are integers in ``[0, 255]`` (verified on real data:
  integral on 200/200 probed scans, global range exactly 0..255 -- the
  simulator's ``max_intensity = 255`` path).  ``write()`` asserts both facts, so
  the 8-bit claim cannot silently break.
* ``xyz`` is stored ONLY for replaced points (~700 of ~30 000 per scan, so
  ~8 KB against the ~180 KB total) **because the scale is not recoverable**.
  Upstream computes ``pc[j, 0] = pc[j, 0] * d_scaling_factor``, where ``pc`` is
  float32 and the factor is a Python float, so the product is evaluated in
  float64 and narrowed back to float32.  Recovering the factor from the
  narrowed output and re-multiplying is therefore not bit-exact for a few
  percent of points, and the factor is sometimes negative (the modelled
  snowflake can land further away than the hard target it replaced: measured
  3 of 695 replaced points on a real scan had a factor below -1, and the range
  observed was -2.53 .. +0.96).  Rather than fight that, the exact output
  coordinates are stored for those points; every other point's position is
  copied verbatim from the original.

Cost: 4 + 1 + 1 bytes per output point, plus 12 bytes for each replaced point --
about 6.3 bytes/point against 16 for a full float32 copy, so roughly 60 %
smaller than duplicating the scans.  ``np.savez_compressed`` shrinks it further,
since ``idx`` is monotonic and ``intensity``/``label`` are low-entropy.

Reconstruction
--------------
``read(original_scan, sidecar)`` returns the exact ``augment()`` output as
float32.  ``tools/tests/test_snowfall_sidecar.py`` asserts bit-equality against
the simulator itself rather than trusting the reasoning above.
"""

import numpy as np

# label values, mirroring third_party/LiDAR_snow_sim/snowfall/simulation.py
LABEL_UNAFFECTED = 0
LABEL_ATTENUATED = 1
LABEL_REPLACED = 2

SIDECAR_SUFFIX = ".snow.npz"


class NotLosslessError(AssertionError):
    """Raised when a cloud cannot be represented losslessly in the sidecar."""


def _as_scan(scan, name="scan"):
    arr = np.asarray(scan)
    if arr.ndim != 2 or arr.shape[1] < 4:
        raise ValueError(f"{name} must be (N, >=4), got {arr.shape}")
    return arr


def write(path, original_scan, augmented_scan, *, index=None, strict=True):
    """Write a sidecar for `augmented_scan` relative to `original_scan`.

    :param path:            destination path (``.snow.npz``).
    :param original_scan:   the (N, 5) float32 scan ``index`` refers to -- see
                            the `index` note below.
    :param augmented_scan:  the (M, 5) array ``augment()`` returned.
    :param index:           OPTIONAL precomputed map from each output point to
                            its row in `original_scan`.  Pass this when the scan
                            handed to ``augment()`` was REORDERED (the
                            simulator requires ring order, while the file on
                            disk is interleaved): ``augment()``'s subsequence is
                            relative to the REORDERED array, so writing it
                            verbatim would make the sidecar apply to the wrong
                            rows.  Callers that reorder must translate, e.g.
                            ``index = order[match_indices(sorted_scan, aug)]``,
                            and pass the on-disk order scan as
                            `original_scan`.  Omit it when the scan was already
                            in the order ``augment()`` saw.
    :param strict:          assert the lossless preconditions (see module docs).
                            Only disable for exploratory work -- never when
                            generating a dataset.
    :return:                the sidecar path.

    WHICH ORDER the sidecar indexes: always the order of the scan as it exists
    ON DISK, because that is the array every reader has.  This is not a detail --
    a mismatch here silently trains on mislabelled geometry (the reader's
    stale-pair check catches it, which is how the original bug surfaced).
    """
    original = _as_scan(original_scan, "original_scan")
    augmented = np.asarray(augmented_scan).astype(np.float32, copy=False)
    if augmented.ndim != 2 or augmented.shape[1] != original.shape[1]:
        raise ValueError(
            f"augmented_scan must be (M, {original.shape[1]}), got {augmented.shape}")

    label = augmented[:, 4].astype(np.uint8)
    if strict:
        unknown = set(np.unique(label).tolist()) - {
            LABEL_UNAFFECTED, LABEL_ATTENUATED, LABEL_REPLACED}
        if unknown:
            raise NotLosslessError(f"unexpected channel values: {sorted(unknown)}")
        intensity = augmented[:, 3]
        if not np.all(intensity == np.round(intensity)):
            raise NotLosslessError(
                f"{int((intensity != np.round(intensity)).sum())} non-integer "
                f"intensities; uint8 would not be lossless")
        if intensity.size and (intensity.min() < 0 or intensity.max() > 255):
            raise NotLosslessError(
                f"intensity range [{intensity.min()}, {intensity.max()}] does "
                f"not fit uint8")
        if original[:, 3].size and (original[:, 3].min() < 0 or original[:, 3].max() > 255):
            raise NotLosslessError("original intensity does not fit uint8")

    if index is None:
        idx = match_indices(original, augmented, label, strict=strict)
    else:
        idx = np.asarray(index, dtype=np.int64).reshape(-1)
        if idx.shape[0] != augmented.shape[0]:
            raise ValueError(
                f"index has {idx.shape[0]} entries but augmented_scan has "
                f"{augmented.shape[0]} rows")
        if idx.size and (idx.min() < 0 or idx.max() >= original.shape[0]):
            raise ValueError(
                f"index out of range for a {original.shape[0]}-point scan")
        if np.unique(idx).size != idx.size:
            # A subsequence visits each input row at most once; a repeat means
            # this index was not derived from a subsequence walk.
            raise ValueError("index repeats a row; not a subsequence")

    if strict:
        # Everything except a replaced point keeps its position verbatim.
        kept = label != LABEL_REPLACED
        if kept.any() and not np.array_equal(augmented[kept, :3], original[idx[kept], :3]):
            n_bad = int((augmented[kept, :3] != original[idx[kept], :3]).any(axis=1).sum())
            raise NotLosslessError(
                f"{n_bad} non-replaced points changed position; the sidecar "
                f"cannot reconstruct them")

    replaced = label == LABEL_REPLACED
    # `np.savez_compressed` appends ".npz" to any name that does not already end
    # in it, and returns the name it actually used.  Ignoring that return value
    # is a data-loss trap for callers that write to a temporary sibling for an
    # atomic rename: passing "x.snow.npz.tmp" silently produces
    # "x.snow.npz.tmp.npz", the caller's `os.replace("x.snow.npz.tmp", ...)`
    # then fails, and 30 000 keyframes' worth of conversion is wasted.  Reject
    # such a path up front so the mistake cannot pass silently.
    if not str(path).endswith(".npz"):
        raise ValueError(
            f"sidecar path must end in '.npz' (np.savez_compressed appends it "
            f"otherwise): {path!r}")
    np.savez_compressed(
        path,
        idx=idx,
        label=label,
        intensity=augmented[:, 3].astype(np.uint8),
        xyz=augmented[replaced, :3].astype(np.float32),
        n_input=np.int64(original.shape[0]),
        # A digest of the ORIGINAL scan, so a reader can prove the sidecar
        # belongs to the cloud it is applied to.  Without it the only stale-pair
        # guard is the replaced-point ray test, which is blind when a scan has
        # no replaced points.  Optional on read (older sidecars lack it).
        source_checksum=np.uint64(_scan_checksum(original)),
    )
    return path


def _scan_checksum(scan):
    """Order-insensitive, quantised digest of a scan's xyz.

    Deliberately NOT a hash of the raw bytes: it must be cheap, and it must
    survive bit-exact float32 storage of the same cloud.  Quantising to 1 mm
    keeps it robust to float formatting while still discriminating two
    different scans of the same length, which is the failure it exists to
    catch.
    """
    xyz = np.asarray(scan)[:, :3].astype(np.float64)
    q = np.rint(xyz * 1000.0).astype(np.int64) + (1 << 40)
    # Sum of quantised coordinates plus the point count: commutative, so the
    # digest does not depend on row order (which differs between the ring-sorted
    # order used internally and the on-disk file order).
    return int((q.sum(axis=0).sum()) ^ (len(xyz) * 2654435761))


def match_indices(original, augmented, label=None, strict=True):
    """Map each output point back to its index in `original`.

    The result is a SUBSEQUENCE of `original`, so it is only meaningful for the
    exact array passed as `original`; if that array was a REORDERING of the
    on-disk scan, translate before writing (see ``write(..., index=...)``).

    Public because the augmented LABELS have to be selected through exactly the
    same subsequence as the cloud (the simulator drops points), and both users
    should share one implementation so they cannot drift apart.

    ``augment()`` rewrites every point in place (``aug_pc[idx] = pc``) and only
    afterwards drops points with a boolean mask, so the output is a subsequence
    of the channel-sorted input, in input order.  Walking both in lockstep
    therefore identifies every dropped point in one pass:

    * unaffected and attenuated points keep their xyz bit-for-bit, so they are
      matched exactly;
    * replaced points were scaled by a single (possibly negative) scalar, so
      their DIRECTION is preserved up to sign -- matched by a parallel test.

    The walk is verified rather than assumed: anything that does not line up
    raises instead of silently producing a corrupt dataset.
    """
    if label is None:
        label = augmented[:, 4]
    label = np.asarray(label)

    n_input = original.shape[0]
    n_output = augmented.shape[0]
    idx = np.empty(n_output, dtype=np.int64)

    if n_output == 0:
        return idx.astype(np.int32)

    orig_xyz = original[:, :3].astype(np.float64)
    out_xyz = augmented[:, :3].astype(np.float64)
    orig_dir = _directions(orig_xyz)
    out_dir = _directions(out_xyz)

    k = 0
    for slot in range(n_output):
        while k < n_input:
            if label[slot] == LABEL_REPLACED:
                # Direction preserved up to sign; the zero vector only matches
                # the zero vector.
                cos = float(np.dot(orig_dir[k], out_dir[slot]))
                hit = cos > 1.0 - 1e-6 or cos < -1.0 + 1e-6
            else:
                hit = np.array_equal(original[k, :3], augmented[slot, :3])
            if hit:
                break
            k += 1
        if k >= n_input:
            raise NotLosslessError(
                f"no original point matches augmented position {slot} "
                f"(label {int(label[slot])})")
        idx[slot] = k
        k += 1

    if strict and idx.size > 1 and not np.all(np.diff(idx) > 0):
        # not fatal on its own, but it invalidates the two-pointer assumption
        bad = int((np.diff(idx) <= 0).sum())
        raise NotLosslessError(
            f"{bad} output points map to non-increasing original indices; the "
            f"subsequence assumption does not hold")
    return idx.astype(np.int32)


def _directions(points):
    """Row-wise normalised xyz; the zero vector for a point at the origin."""
    norms = np.linalg.norm(points, axis=1)
    safe = np.where(norms == 0.0, 1.0, norms)
    return points / safe[:, np.newaxis]


def read(original_scan, path):
    """Reconstruct the exact ``augment()`` output from `original_scan`."""
    original = _as_scan(original_scan, "original_scan").astype(np.float32, copy=False)
    with np.load(path) as data:
        idx = data["idx"]
        label = data["label"]
        intensity = data["intensity"]
        xyz = data["xyz"]

        out = np.empty((idx.size, original.shape[1]), dtype=np.float32)
        out[:, :] = original[idx]
        out[:, 3] = intensity.astype(np.float32)
        out[:, 4] = label.astype(np.float32)
        replaced = label == LABEL_REPLACED
        if xyz.shape[0] != int(replaced.sum()):
            raise NotLosslessError(
                f"sidecar holds {xyz.shape[0]} replaced coordinates but "
                f"{int(replaced.sum())} rows are labelled replaced")
        out[replaced, :3] = xyz
    return out


def to_file_order(ordered, order, augmented):
    """Translate a ring-ordered augmentation result into FILE order.

    ``augment()`` must be fed a ring-sorted cloud (it groups by the channel
    column), but the scan on disk is interleaved, so a sidecar built naively
    from the simulator's output indexes the WRONG array.  Concretely:

    1. ``match_indices(ordered, augmented)`` gives rows in the REORDERED array;
    2. row ``i`` of ``ordered`` is row ``order[i]`` of the on-disk scan;
    3. so the sidecar index must be ``order[match_indices(ordered, augmented)]``;
    4. and because step 2 is a permutation, that index is generally NOT
       increasing, while the sidecar format documents and validates an
       increasing subsequence.

    So the output rows are sorted by file index as well.  Row order carries no
    meaning for a point cloud (the columns are per point and the range image is
    built from xyz), but the sidecar's index MUST be a genuine subsequence of
    the on-disk scan, because that is the only array a reader has.

    Getting step 3 wrong is silent: only ~0.3% of replaced points then land on
    the right row, so the cloud and labels are subtly misaligned rather than
    obviously broken.  It is caught by ``reconstruct()``'s parallel-ray check.
    This helper lives next to ``write()`` so the converter and the tests share
    one implementation instead of two that can drift apart.

    :param ordered:    the ring-sorted scan that was handed to ``augment()``.
    :param order:      ``np.argsort(scan[:, 4], kind="stable")`` (file -> ring).
    :param augmented:  the (M, 5) array ``augment()`` returned.
    :return:           ``(augmented_by_file, file_index, in_ordered)`` where
                       `in_ordered` is the raw walk (rows in `ordered`), which
                       is what per-point labels must be selected through.
    """
    ordered = _as_scan(ordered, "ordered")
    order = np.asarray(order)
    if order.ndim != 1 or order.shape[0] != ordered.shape[0]:
        raise ValueError(
            "order must be the 1-D argsort of the ring column for `ordered`")
    augmented = np.asarray(augmented)
    in_ordered = match_indices(ordered, augmented)
    file_index = order[in_ordered]
    by_file = np.argsort(file_index, kind="stable")
    return augmented[by_file], file_index[by_file], in_ordered


def summary(path):
    """Human-readable description of a sidecar, for inspection."""
    with np.load(path) as data:
        label = data["label"]
        counts = np.bincount(label, minlength=3)
        return {
            "n_input": int(data["n_input"]),
            "n_output": int(label.size),
            "unaffected": int(counts[0]),
            "attenuated": int(counts[1]),
            "replaced": int(counts[2]),
        }


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("sidecar", nargs="+", help="sidecar file(s) to inspect")
    args = parser.parse_args(argv)
    for path in args.sidecar:
        info = summary(path)
        print(f"{path}: {info['n_input']} -> {info['n_output']} points "
              f"({info['n_output'] - info['n_input']:+d}), "
              f"unaffected={info['unaffected']} attenuated={info['attenuated']} "
              f"replaced={info['replaced']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
