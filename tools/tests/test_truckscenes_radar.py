#!/usr/bin/env python3
# This file is covered by the LICENSE file in the root of this project.
"""MAN TruckScenes support, checked on synthetic data only.

What this test defends
----------------------
Three brand-new pieces sit between the raw TruckScenes download and whatever
range-image dataset will eventually feed the network:

* ``dataset/mantruckscenes/pcd.py``  — the binary PCD decoder.  TruckScenes
  writes a generic PCL header (``FIELDS``/``SIZE``/``TYPE``/``COUNT``/
  ``WIDTH``/``HEIGHT``/``POINTS``), which the nuScenes radar parser cannot
  read.  A wrong dtype here silently corrupts every point, so the loader is
  round-tripped against files we generate ourselves, including integer fields
  and the header shapes we refuse to decode.
* ``dataset/mantruckscenes/metadata.py`` — the nuScenes-style table joins.
  The channel is *not* on ``sample_data``; it comes from ``sensor.json`` via
  ``calibrated_sensor.sensor_token``.  A fixture mirrors that indirection, and
  one hand-computed transform pins the sensor -> keyframe-ego matrix.
* ``dataset/mantruckscenes/radar_image.py`` — the polar raster.  Cell
  placement, max-merge, clipping, the negative-RCS floor and the empty-scan
  case are all pinned by hand.

Everything runs on the baseline interpreter (numpy only); the real mini split
is covered by ``test_truckscenes_real.py``.
"""
import contextlib
import os
import struct
import sys
import tempfile

import numpy as np

import _common as C

for _path in (C.TRAIN, C.SEMANTIC):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from dataset.mantruckscenes import metadata as ts_meta      # noqa: E402
from dataset.mantruckscenes import pcd as ts_pcd            # noqa: E402
from dataset.mantruckscenes import radar_image as ts_radar  # noqa: E402

FAILED = []


@contextlib.contextmanager
def work_file(name):
    """A throw-away path for one generated ``.pcd`` file."""
    with tempfile.TemporaryDirectory(prefix="ts_pcd_") as tmp:
        yield os.path.join(tmp, name)


@contextlib.contextmanager
def work_dir(name):
    """A throw-away directory holding a miniature TruckScenes tree."""
    with tempfile.TemporaryDirectory(prefix="ts_meta_") as tmp:
        yield os.path.join(tmp, name)


def check(fn):
    try:
        fn()
    except Exception as exc:  # noqa: BLE001 - a failing check is the report
        FAILED.append("%s: %s" % (fn.__name__, exc))


# ----------------------------------------------------------------- PCD loader

def pcd_roundtrip_binary():
    """Mixed-type binary PCD survives write -> read unchanged."""
    fields = ["x", "y", "z", "intensity", "timestamp"]
    types = ["F", "F", "F", "I", "U"]
    sizes = [4, 4, 4, 4, 8]
    values = np.array([
        [1.5, -2.25, 0.75, 12, 1600000000000000],
        [0.0, 0.0, 0.0, 0, 1600000000000001],
        [100.25, -100.25, 3.5, 255, 1700000000000000],
    ], dtype=np.float64)
    with work_file("mixed.pcd") as path:
        ts_pcd.write_pcd(path, values, fields, types=types, sizes=sizes)
        back, meta = ts_pcd.read_pcd(path)
        assert back.shape == values.shape, back.shape
        np.testing.assert_allclose(back, values, rtol=0, atol=0)
        assert meta["fields"] == fields, meta["fields"]
        assert meta["sizes"] == sizes and meta["types"] == types, meta
        assert meta["count"] == [1, 1, 1, 1, 1], meta["count"]
        assert meta["n_points"] == 3 and meta["points"] == 3, meta
        assert meta["width"] == 3 and meta["height"] == 1, meta
        assert meta["data"] == "binary" and meta["version"] == "0.7", meta
        assert meta["viewpoint"] == "0 0 0 1 0 0 0", meta["viewpoint"]
        assert meta["header_bytes"] > 0
        assert ts_pcd.column_map(meta) == {name: i for i, name in enumerate(fields)}
        # The payload must be exactly itemsize * points, no padding.
        itemsize = sum(sizes)
        with open(path, "rb") as fh:
            fh.seek(meta["header_bytes"])
            payload = fh.read()
        assert len(payload) == itemsize * 3, len(payload)


def pcd_roundtrip_ascii():
    """``DATA ascii`` decodes too (some exports use it)."""
    fields = ["x", "y", "z"]
    values = np.array([[1.0, 2.0, 3.0], [-4.5, 0.5, 7.25]])
    with work_file("ascii.pcd") as path:
        ts_pcd.write_pcd(path, values, fields, data="ascii")
        back, meta = ts_pcd.read_pcd(path)
        assert meta["data"] == "ascii", meta["data"]
        np.testing.assert_allclose(back, values, rtol=1e-9)


def pcd_empty_cloud():
    """Zero-point clouds decode to an empty matrix instead of dividing by zero."""
    fields = ["x", "y", "z"]
    with work_file("empty.pcd") as path:
        ts_pcd.write_pcd(path, np.zeros((0, 3)), fields)
        back, meta = ts_pcd.read_pcd(path)
        assert back.shape == (0, 3), back.shape
        assert meta["n_points"] == 0, meta
        assert back.dtype == np.float64, back.dtype


def pcd_field_selection():
    """Subsetting/reordering columns works, and a missing field is an error."""
    fields = ["x", "y", "z", "vrel_x", "vrel_y", "vrel_z", "rcs"]
    values = np.arange(21, dtype=np.float64).reshape(3, 7)
    with work_file("radar_like.pcd") as path:
        ts_pcd.write_pcd(path, values, fields)
        back, _ = ts_pcd.read_pcd(path, fields=["rcs", "x", "z"])
        np.testing.assert_allclose(back, values[:, [6, 0, 2]])
        try:
            ts_pcd.read_pcd(path, fields=["x", "vx_comp"])
        except ts_pcd.PcdFormatError as exc:
            assert "vx_comp" in str(exc), str(exc)
        else:
            raise AssertionError("missing field did not raise PcdFormatError")


def pcd_header_errors():
    """Malformed headers raise PcdFormatError with a usable message."""
    full = (b"VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\n"
            b"WIDTH 1\nHEIGHT 1\nPOINTS 1\nDATA binary\n"
            b"\x00\x00\x80\x3f\x00\x00\x80\x3f\x00\x00\x80\x3f")
    cases = [
        ("missing_fields.pcd", full.replace(b"FIELDS x y z\n", b""), "FIELDS"),
        ("missing_data.pcd", full.split(b"DATA")[0], "DATA"),
        ("bad_size.pcd", full.replace(b"SIZE 4 4 4", b"SIZE 4 4"), "SIZE"),
        ("bad_shape.pcd", full.replace(b"WIDTH 1", b"WIDTH 2"), "WIDTH*HEIGHT"),
    ]
    for name, blob, needle in cases:
        with work_file(name) as path:
            with open(path, "wb") as fh:
                fh.write(blob)
            try:
                ts_pcd.read_pcd(path)
            except ts_pcd.PcdFormatError as exc:
                assert needle in str(exc), "%s -> %s" % (name, exc)
            else:
                raise AssertionError("%s did not raise" % name)


def _lzf_literals(data: bytes) -> bytes:
    """A valid liblzf stream of literal runs only (``ctrl < 32`` -> ``ctrl + 1``
    bytes copied verbatim).  PCL's encoder uses exactly this branch for data it
    cannot compress, so the decoder can be tested without an lz4 dependency.
    """
    out = bytearray()
    for start in range(0, len(data), 32):
        chunk = data[start:start + 32]
        out.append(len(chunk) - 1)
        out.extend(chunk)
    return bytes(out)


def _lzf_copy(literals: bytes, length: int, distance: int) -> bytes:
    """Literal runs followed by one back-reference of ``length`` bytes.

    Mirrors liblzf's encoding: ``ctrl = (length - 2) << 5 | (distance - 1) >> 8``
    plus a trailing ``(distance - 1) & 0xFF`` byte, with an extra length byte
    when ``length - 2`` reaches 7.
    """
    assert 3 <= length <= 34 and 1 <= distance <= 8194
    stream = bytearray(_lzf_literals(literals))
    encoded_length = length - 2
    if encoded_length < 7:
        stream.append((encoded_length << 5) | ((distance - 1) >> 8))
    else:
        stream.append((7 << 5) | ((distance - 1) >> 8))
        stream.append(encoded_length - 7)
    stream.append((distance - 1) & 0xFF)
    return bytes(stream)


#: PCL header type chars are NOT numpy dtype names ('U' is unsigned int in PCL
#: and unicode in numpy), so fixtures map them explicitly.
_NP_TYPE = {"F": np.float32, "f": np.float64, "U": np.uint64, "I": np.int32,
            "u": np.uint32}


def _planar_payload(points: np.ndarray, types) -> bytes:
    """Field-major payload: one contiguous column per field."""
    return b"".join(points[:, i].astype(_NP_TYPE[t]).tobytes()
                    for i, t in enumerate(types))


def _write_compressed_pcd(path, fields, sizes, types, points, blob):
    """Header plus PCL's ``<compressed, original>`` size pair plus the blob."""
    header = ("VERSION 0.7\nFIELDS %s\nSIZE %s\nTYPE %s\nCOUNT %s\n"
              "WIDTH %d\nHEIGHT 1\nPOINTS %d\nDATA binary_compressed\n"
              % (" ".join(fields), " ".join(str(s) for s in sizes),
                 " ".join(types), " ".join(["1"] * len(fields)),
                 points.shape[0], points.shape[0]))
    payload = _planar_payload(points, types)
    with open(path, "wb") as fh:
        fh.write(header.encode("utf-8"))
        fh.write(struct.pack("<II", len(blob), len(payload)))
        fh.write(blob)
    return payload


def pcd_binary_compressed_roundtrip():
    """``DATA binary_compressed`` is PCL's liblzf stream, and it decodes."""
    n = 5
    points = np.column_stack([
        np.arange(n, dtype=np.float64),
        np.arange(n, dtype=np.float64) + 10.0,
        np.arange(n, dtype=np.float64) + 20.0,
        np.full(n, 0.25),
        1500000000000000.0 + np.arange(n),
    ])
    fields = ["x", "y", "z", "intensity", "timestamp"]
    types = ["F", "F", "F", "F", "U"]
    with work_file("compressed.pcd") as path:
        payload = _planar_payload(points, types)
        blob = _lzf_literals(payload)
        _write_compressed_pcd(path, fields, [4, 4, 4, 4, 8], types, points, blob)
        meta = ts_pcd.parse_header(path)
        assert meta["data"] == "binary_compressed", meta["data"]
        # PCL writes ``<compressed size, original size>``; literal-only streams
        # are a few bytes LARGER than the payload, which is exactly what the
        # header pair must distinguish.
        assert meta["compressed_size"] == len(blob), meta["compressed_size"]
        assert meta["original_size"] == len(payload), meta["original_size"]
        values, _meta = ts_pcd.read_pcd(path)
        assert values.shape == (n, len(fields)), values.shape
        np.testing.assert_allclose(values[:, 0], points[:, 0], rtol=1e-6)
        np.testing.assert_allclose(values[:, 1], points[:, 1], rtol=1e-6)
        np.testing.assert_allclose(values[:, 4], points[:, 4])
        # The payload is field-major, so the loader must not read it as
        # PCL-interleaved records: both layouts have the same total size.
        assert ts_pcd.detect_layout(meta, payload) == "planar"
        subset, _m = ts_pcd.read_pcd(path, fields=["x", "z"])
        np.testing.assert_allclose(subset[:, 1], points[:, 2], rtol=1e-6)


def lzf_copy_operations_and_errors():
    """Back-references decode, overlaps included, and garbage is refused.

    ``length`` is the total number of bytes the match produces (liblzf folds a
    run of ``length`` into ``ctrl >> 5`` plus 2), so a 9-byte match at distance 8
    overwrites its own output byte-by-byte and yields ``ABCDEFGHA``, not
    ``ABCDEFG``.
    """
    assert ts_pcd.lzf_decompress(_lzf_copy(b"ABCDEFGH", 4, 8), 12) == b"ABCDEFGHABCD"
    assert (ts_pcd.lzf_decompress(_lzf_copy(b"ABCDEFGH", 9, 8), 17)
            == b"ABCDEFGHABCDEFGHA")
    assert (ts_pcd.lzf_decompress(_lzf_copy(b"ABCDEFGH", 34, 8), 42)
            == b"ABCDEFGH" * 5 + b"AB")
    assert (ts_pcd.lzf_decompress(_lzf_copy(b"ABCDEFGHIJKLMNOP", 4, 16), 20)
            == b"ABCDEFGHIJKLMNOPABCD")

    with work_file("bad_ref.pcd") as path:
        # Two literal bytes plus a back-reference claiming to reach 64 bytes
        # behind, so the copy starts before the output buffer exists.
        blob = _lzf_copy(b"AB", 3, 64)
        header = ("VERSION 0.7\nFIELDS x\nSIZE 4\nTYPE F\nCOUNT 1\nWIDTH 1\n"
                  "HEIGHT 1\nPOINTS 1\nDATA binary_compressed\n")
        with open(path, "wb") as fh:
            fh.write(header.encode("utf-8") + struct.pack("<II", len(blob), 4) + blob)
        try:
            ts_pcd.read_pcd(path)
        except ts_pcd.PcdFormatError as exc:
            assert "lzf" in str(exc), str(exc)
        else:
            raise AssertionError("invalid back-reference decoded")

    with work_file("no_sizes.pcd") as path:
        with open(path, "wb") as fh:
            fh.write(b"VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\n"
                     b"COUNT 1 1 1\nWIDTH 1\nHEIGHT 1\nPOINTS 1\n"
                     b"DATA binary_compressed\n\x01\x02\x03\x04")
        try:
            ts_pcd.read_pcd(path)
        except ts_pcd.PcdFormatError as exc:
            assert "binary_compressed" in str(exc), str(exc)
        else:
            raise AssertionError("size-less binary_compressed payload decoded")


def pcd_unsupported_count_and_truncated_payload():
    """COUNT > 1 is refused, and a short payload is reported as a size mismatch."""
    with work_file("count.pcd") as path:
        with open(path, "wb") as fh:
            fh.write(b"VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\n"
                     b"COUNT 3 1 1\nWIDTH 1\nHEIGHT 1\nPOINTS 1\nDATA binary\n")
            fh.write(b"\x00" * 12)
        try:
            ts_pcd.read_pcd(path)
        except ts_pcd.PcdFormatError as exc:
            assert "COUNT" in str(exc), str(exc)
        else:
            raise AssertionError("COUNT > 1 did not raise")

    with work_file("short.pcd") as path:
        ts_pcd.write_pcd(path, np.zeros((4, 3)), ["x", "y", "z"])
        with open(path, "rb") as fh:
            header = fh.read()
        # Cut the payload in half while keeping the header honest.
        meta = ts_pcd.parse_header(path)
        with open(path, "wb") as fh:
            fh.write(header[:meta["header_bytes"]])
            fh.write(b"\x00" * 12)
        try:
            ts_pcd.read_pcd(path)
        except ts_pcd.PcdFormatError as exc:
            assert "records" in str(exc), str(exc)
        else:
            raise AssertionError("truncated payload did not raise")


def pcd_real_lidar_header_is_decoded_not_misread():
    """A TruckScenes-sized LiDAR header decodes, or fails loudly -- never half."""
    n = 40
    points = np.column_stack([
        np.linspace(-3.0, 12.0, n),
        np.linspace(-20.0, 60.0, n),
        np.linspace(-4.9, 18.6, n),
        np.linspace(0.004, 0.44, n),
        1692252620066244.0 + np.arange(n),
    ])
    fields = ["x", "y", "z", "intensity", "timestamp"]
    types = ["F", "F", "F", "F", "U"]
    payload = _planar_payload(points, types)
    with work_file("lidar_like.pcd") as path:
        _write_compressed_pcd(path, fields, [4, 4, 4, 4, 8], types, points,
                              _lzf_literals(payload))
        values, meta = ts_pcd.read_pcd(path)
        assert values.shape == (n, len(fields)), values.shape
        np.testing.assert_allclose(values[:, :3], points[:, :3], rtol=1e-6)
        # An interleaved read would put the 8-byte timestamp at record offset 16
        # and return a float, not a microsecond epoch.
        assert (values[:, 4] > 1e14).all() and (values[:, 4] < 1e18).all()


def pcd_real_lidar_payload_is_not_fabricated():
    """A truncated liblzf blob raises instead of inventing points."""
    n = 30
    points = np.column_stack([np.arange(n), np.arange(n), np.arange(n),
                              np.zeros(n), 1692252620000000.0 + np.arange(n)])
    payload = _planar_payload(points, ["F", "F", "F", "F", "U"])
    with work_file("lidar_short.pcd") as path:
        _write_compressed_pcd(path, ["x", "y", "z", "intensity", "timestamp"],
                              [4, 4, 4, 4, 8], ["F", "F", "F", "F", "U"], points,
                              _lzf_literals(payload)[:len(payload) // 2])
        try:
            ts_pcd.read_pcd(path)
        except ts_pcd.PcdFormatError as exc:
            assert "lzf" in str(exc) or "original_size" in str(exc), str(exc)
        else:
            raise AssertionError("truncated binary_compressed payload decoded")


# ------------------------------------------------------------------- renderer

def renderer_cell_placement():
    """Azimuth and range map to the documented cells; col 180 is straight ahead."""
    points = np.array([
        [75.0, 0.0, 0.0],     # 75 m straight ahead -> row 50, col 180
        [0.0, 60.0, 0.0],     # +y (left) 90 deg     -> col 90
        [0.0, -60.0, 0.0],    # -y (right) 270 deg   -> col 270
        [-45.0, 0.0, 0.0],    # behind, on the seam  -> col 0
        [1.5, 0.0, 0.0],      # 1.5 m                -> row 1
    ])
    row, col, depth, valid = ts_radar.polar_cells(points)
    assert valid.all(), valid
    np.testing.assert_array_equal(row, [50, 40, 40, 30, 1])
    # Straight ahead is col 180 for every range, so the 1.5 m point shares it.
    np.testing.assert_array_equal(col, [180, 90, 270, 0, 180])
    np.testing.assert_allclose(depth, [75, 60, 60, 45, 1.5])

    scan = ts_radar.render_scan(points, [10.0] * 5, [10.0] * 5)
    assert scan.mask.shape == ts_radar.IMG_SHAPE, scan.mask.shape
    assert scan.n_pixels == 5, scan.n_pixels
    for r, c in zip(row, col):
        assert scan.mask[r, c] == 1.0, (r, c)


def renderer_max_merge():
    """Two returns in one pixel keep the larger value in both images."""
    # Both returns sit at 60 m, azimuth 0 (row 40, col 180).
    points = np.array([[60.0, 0.0, 0.0], [60.0, 0.0, 0.0]])
    scan = ts_radar.render_scan(points, [5.0, 12.0], [-5.0, 8.0])
    assert scan.n_pixels == 1, scan.n_pixels
    assert scan.velocity_raw[40, 180] == 12.0, scan.velocity_raw[40, 180]
    assert scan.rcs_raw[40, 180] == 8.0, scan.rcs_raw[40, 180]
    assert scan.velocity.dtype == np.uint8 and scan.rcs.dtype == np.uint8
    assert int(scan.velocity[40, 180]) == int(round(12.0 / 30.0 * 255.0))
    assert int(scan.rcs[40, 180]) == int(round((8.0 + 20.0) / 60.0 * 255.0))


def renderer_negative_rcs_floor_is_not_empty():
    """A pixel whose only return is at the RCS floor keeps its value and mask."""
    scan = ts_radar.render_scan(np.array([[30.0, 0.0, 0.0]]), [1.0], [-20.0])
    assert scan.rcs_raw[20, 180] == -20.0, scan.rcs_raw[20, 180]
    assert scan.mask[20, 180] == 1.0
    assert int(scan.rcs[20, 180]) == 0, "floor maps to black by design"
    # The mask is what separates that pixel from background.
    assert scan.mask[20, 181] == 0.0 and scan.rcs_raw[20, 181] == 0.0


def renderer_clipping():
    """Values outside the normalization window saturate instead of overflowing."""
    points = np.array([[10.0, 0.0, 0.0], [20.0, 0.0, 0.0], [30.0, 0.0, 0.0]])
    scan = ts_radar.render_scan(points, [40.0, 0.0, 30.0], [60.0, -30.0, 40.0])
    assert int(scan.velocity[6, 180]) == 255, scan.velocity[6, 180]
    assert int(scan.rcs[6, 180]) == 255, scan.rcs[6, 180]
    assert int(scan.velocity[13, 180]) == 0
    assert int(scan.rcs[13, 180]) == 0
    assert int(scan.velocity[20, 180]) == 255
    # Raw arrays keep the physical values untouched by the clipping.
    assert scan.velocity_raw[6, 180] == 40.0
    assert scan.rcs_raw[6, 180] == 60.0
    assert scan.rcs_unit.max() <= 1.0 and scan.velocity_unit.max() <= 1.0


def renderer_range_window_drops_far_points():
    """Points beyond max_range vanish rather than piling into the last row."""
    near = np.array([[120.0, 0.0, 0.0]])
    far = np.array([[200.0, 0.0, 0.0]])
    scan = ts_radar.render_scan(np.vstack([near, far]), [5.0, 5.0], [5.0, 5.0])
    assert scan.mask[80, 180] == 1.0
    assert scan.n_pixels == 1, scan.n_pixels
    # The dropped point must not saturate the last row either.
    assert scan.mask[99, :].sum() == 0.0, scan.mask[99, :].sum()

    row, _, _, valid = ts_radar.polar_cells(far, min_range=0.0, max_range=150.0)
    assert not valid.any(), valid
    # A near-range gate is honoured too.
    _, _, _, valid = ts_radar.polar_cells(np.array([[0.5, 0.0, 0.0]]),
                                          min_range=1.0, max_range=150.0)
    assert not valid.any(), valid


def renderer_empty_scan():
    """No returns -> black images, no exception, sane metadata."""
    empty = np.zeros((0, 3))
    scan = ts_radar.render_scan(empty, np.zeros(0), np.zeros(0))
    assert scan.velocity.shape == ts_radar.IMG_SHAPE
    assert scan.velocity.dtype == np.uint8
    assert scan.rcs.dtype == np.uint8
    assert scan.velocity_unit.dtype == np.float32
    assert scan.velocity_raw.dtype == np.float32
    assert scan.mask.dtype == np.float32
    assert scan.velocity.max() == 0 and scan.rcs.max() == 0
    assert scan.n_points == 0 and scan.n_pixels == 0
    # Also through the record-driven path with nothing to load.
    nothing = ts_radar.render_records([])
    assert nothing.n_points == 0 and nothing.n_pixels == 0
    assert set(ts_radar.array_dict(nothing)) == {
        "velocity", "rcs", "velocity_unit", "rcs_unit",
        "velocity_raw", "rcs_raw", "mask"}


def renderer_rejects_bad_inputs():
    """Mismatched/ malformed arrays fail loudly."""
    for bad in (np.zeros((2, 2)), np.zeros((2,)), np.zeros(3)):
        try:
            ts_radar.render_scan(bad, np.zeros(2), np.zeros(2))
        except ValueError:
            pass
        else:
            raise AssertionError("bad xyz shape %r accepted" % (bad.shape,))
    try:
        ts_radar.render_scan(np.zeros((2, 3)), np.zeros(2), np.zeros(3))
    except ValueError:
        pass
    else:
        raise AssertionError("per-point length mismatch accepted")
    try:
        ts_radar.range_rows(np.array([10.0]), min_range=50.0, max_range=10.0)
    except ValueError:
        pass
    else:
        raise AssertionError("inverted range window accepted")


# ------------------------------------------------------ metadata (fake mini)

_RADAR = ("RADAR_LEFT_FRONT", "RADAR_LEFT_BACK", "RADAR_RIGHT_SIDE")


def _write_fixture(root, version="v1.2-mini"):
    """A miniature TruckScenes table set with the same indirection as the real one.

    Geometry: the keyframe ego pose is the identity; the scan ego pose is a
    10 m translation along x; the sensor extrinsics rotate +90 deg about z and
    translate (1, 2, 3).  So a sensor-frame point (1, 0, 0) lands at
    ``(10, 0, 0) + R90 @ (1, 0, 0) + (1, 2, 3) = (11, 3, 3)`` in the keyframe
    ego frame, and a sensor-frame vector (1, 0, 0) becomes ``(0, 1, 0)``.
    """
    meta_dir = os.path.join(root, version)
    os.makedirs(meta_dir, exist_ok=True)
    os.makedirs(os.path.join(root, "samples"), exist_ok=True)

    import json

    def dump(name, rows):
        with open(os.path.join(meta_dir, name + ".json"), "w") as fh:
            json.dump(rows, fh)

    dump("sensor", [{"token": "sen_%s" % ch, "channel": ch, "modality": "radar"}
                    for ch in _RADAR] +
         [{"token": "sen_cam", "channel": "CAMERA_LEFT_FRONT", "modality": "camera"}])
    rot_z90 = [np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)]
    dump("calibrated_sensor", [
        {"token": "cal_%s" % ch, "sensor_token": "sen_%s" % ch,
         "translation": [1.0, 2.0, 3.0], "rotation": rot_z90,
         "camera_intrinsic": []} for ch in _RADAR] +
        [{"token": "cal_cam", "sensor_token": "sen_cam",
          "translation": [0.0, 0.0, 0.0], "rotation": [1.0, 0.0, 0.0, 0.0],
          "camera_intrinsic": [[1, 0, 0], [0, 1, 0]]}])
    dump("ego_pose", [
        {"token": "pose_kf", "timestamp": 1500000000000000,
         "translation": [0.0, 0.0, 0.0], "rotation": [1.0, 0.0, 0.0, 0.0]},
        {"token": "pose_scan", "timestamp": 1500000000000000,
         "translation": [10.0, 0.0, 0.0], "rotation": [1.0, 0.0, 0.0, 0.0]},
    ])
    dump("scene", [{"token": "scene_a", "name": "scene-a-1",
                    "description": "weather.snow;area.city;daytime.noon",
                    "log_token": "", "nbr_samples": 2,
                    "first_sample_token": "s0", "last_sample_token": "s1",
                    "weather_annotation_token": "wa0"}])
    dump("sample", [
        {"token": "s0", "scene_token": "scene_a", "timestamp": 1500000000000000,
         "prev": "", "next": "s1", "ego_pose_token": "pose_kf"},
        {"token": "s1", "scene_token": "scene_a", "timestamp": 1500000001000000,
         "prev": "s0", "next": "", "ego_pose_token": "pose_kf"},
    ])
    dump("weather_annotation", [{"token": "wa0", "wind_speed": 4.2,
                                 "wind_direction": 12.0, "precipitation": 1.0,
                                 "temperature": -3.0}])

    # One scan per radar per sample, plus a sweep and a camera keyframe that
    # must not show up in the radar index.
    rows = []
    for sample in ("s0", "s1"):
        for ch in _RADAR:
            path = os.path.join(root, "samples", "%s_%s.pcd" % (sample, ch))
            ts_pcd.write_pcd(path, np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 12.0]]),
                             list(ts_radar.RADAR_FIELDS))
            rows.append({"token": "sd_%s_%s" % (sample, ch),
                         "sample_token": sample,
                         "ego_pose_token": "pose_scan",
                         "calibrated_sensor_token": "cal_%s" % ch,
                         "timestamp": 1500000000000000, "fileformat": "pcd",
                         "is_key_frame": True, "height": 1, "width": 1,
                         "filename": os.path.relpath(path, root),
                         "prev": "", "next": ""})
        rows.append({"token": "sd_%s_sweep" % sample, "sample_token": sample,
                     "ego_pose_token": "pose_scan",
                     "calibrated_sensor_token": "cal_RADAR_LEFT_FRONT",
                     "timestamp": 1500000000500000, "fileformat": "pcd",
                     "is_key_frame": False, "height": 1, "width": 1,
                     "filename": os.path.relpath(rows[-3]["filename"], root),
                     "prev": "", "next": ""})
    rows.append({"token": "sd_cam", "sample_token": "s0",
                 "ego_pose_token": "pose_scan", "calibrated_sensor_token": "cal_cam",
                 "timestamp": 1500000000000000, "fileformat": "png",
                 "is_key_frame": True, "height": 1080, "width": 1920,
                 "filename": "samples/cam.png", "prev": "", "next": ""})
    dump("sample_data", rows)
    return root


def metadata_fixture_joins():
    """Channel resolution, keyframe indexing and scene lookup match the tables."""
    with work_dir("ts_fixture") as root:
        _write_fixture(root)
        ts = ts_meta.TruckScenes(root)
        summary = ts.summarize()
        assert summary["scenes"] == 1 and summary["samples"] == 2, summary
        assert summary["weather"] == {"snow": 1}, summary
        assert sorted(summary["channels"]) == sorted(
            list(_RADAR) + ["CAMERA_LEFT_FRONT"]), summary["channels"]
        # 6 radar keyframes + 1 camera keyframe; the sweep is excluded.
        assert summary["keyframe_records"] == 7, summary

        scene = ts.scene("scene-a-1")
        assert scene["weather"] == "snow" and scene["time_of_day"] == "noon"
        assert scene["tags"]["area"] == "city", scene["tags"]
        assert scene["annotation"]["temperature"] == -3.0, scene["annotation"]
        assert ts.scene(scene["token"])["name"] == "scene-a-1"
        assert [row["token"] for row in ts.samples_of_scene("scene_a")] == ["s0", "s1"]
        assert [row["token"] for row in ts.keyframe_samples("scene_a")] == ["s0", "s1"]

        records = ts.radar_records("s0")
        assert len(records) == 3, [row["channel"] for row in records]
        assert sorted(row["channel"] for row in records) == sorted(_RADAR)
        for record in records:
            assert os.path.exists(record["path"]), record["path"]
            assert record["transform"].shape == (4, 4)
        # Narrowing to one channel is allowed.
        assert len(ts.radar_records("s0", channels=["RADAR_LEFT_BACK"])) == 1


def metadata_fixture_transform_and_render():
    """The hand-computed sensor -> keyframe-ego transform and one raster pass."""
    with work_dir("ts_fixture2") as root:
        _write_fixture(root)
        ts = ts_meta.TruckScenes(root)
        records = ts.radar_records("s0")
        points = ts_radar.scan_points(records)
        assert points["n_points"] == 3, points["n_points"]
        np.testing.assert_allclose(points["xyz"], [[11.0, 3.0, 3.0]] * 3,
                                   rtol=1e-9, atol=1e-9)
        # A sensor-frame +x vector rotated 90 deg about z is +y, magnitude 1:
        # rotation only, never the translation.
        np.testing.assert_allclose(points["speed"], [1.0, 1.0, 1.0], rtol=1e-9)
        np.testing.assert_allclose(points["rcs"], [12.0, 12.0, 12.0])

        # Depth is the full 3-D norm, so 3 identical returns land in one cell.
        row, col, depth, valid = ts_radar.polar_cells(points["xyz"])
        assert valid.all(), valid
        np.testing.assert_allclose(depth, [np.sqrt(139.0)] * 3)
        expected_row = int(np.floor(np.sqrt(139.0) / 150.0 * 100))
        expected_col = int(np.floor(0.5 * (-np.arctan2(3.0, 11.0) / np.pi + 1.0)
                                    * 360)) % 360
        assert (row[0], col[0]) == (expected_row, expected_col), (row, col)

        scan = ts_radar.render_records(records)
        assert scan.n_points == 3
        assert scan.n_pixels == 1, scan.n_pixels
        assert scan.mask[expected_row, expected_col] == 1.0, (expected_row, expected_col)
        assert int(scan.rcs[expected_row, expected_col]) == round(32.0 / 60.0 * 255)
        assert int(scan.velocity[expected_row, expected_col]) == round(1.0 / 30.0 * 255)


def metadata_fixture_errors():
    """Missing tables fail with clear messages; optional tables may be absent."""
    with work_dir("ts_missing_dir") as root:
        try:
            ts_meta.TruckScenes(root)
        except FileNotFoundError as exc:
            assert "no TruckScenes metadata" in str(exc), str(exc)
        else:
            raise AssertionError("missing version dir accepted")

    with work_dir("ts_missing_table") as root:
        _write_fixture(root)
        os.remove(os.path.join(root, "v1.2-mini", "ego_pose.json"))
        try:
            ts_meta.TruckScenes(root)
        except FileNotFoundError as exc:
            assert "ego_pose" in str(exc), str(exc)
        else:
            raise AssertionError("missing required table accepted")

    # weather_annotation is optional; TruckScenes has no lidarseg table at all.
    with work_dir("ts_optional") as root:
        _write_fixture(root)
        os.remove(os.path.join(root, "v1.2-mini", "weather_annotation.json"))
        ts = ts_meta.TruckScenes(root)
        scene = ts.scene("scene-a-1")
        assert scene["weather"] == "snow"
        assert scene["annotation"] == {}, scene["annotation"]

    assert ts_meta.parse_description("weather.rain;area.highway") == {
        "weather": "rain", "area": "highway"}
    assert ts_meta.parse_description(None) == {}
    assert ts_meta.RADAR_CHANNELS and len(ts_meta.RADAR_CHANNELS) == 6


def main() -> int:
    for fn in (pcd_roundtrip_binary, pcd_roundtrip_ascii, pcd_empty_cloud,
               pcd_field_selection, pcd_header_errors,
               pcd_binary_compressed_roundtrip, lzf_copy_operations_and_errors,
               pcd_unsupported_count_and_truncated_payload,
               pcd_real_lidar_header_is_decoded_not_misread,
               pcd_real_lidar_payload_is_not_fabricated,
               renderer_cell_placement, renderer_max_merge,
               renderer_negative_rcs_floor_is_not_empty, renderer_clipping,
               renderer_range_window_drops_far_points, renderer_empty_scan,
               renderer_rejects_bad_inputs, metadata_fixture_joins,
               metadata_fixture_transform_and_render, metadata_fixture_errors):
        check(fn)
    if FAILED:
        print("\nFAILURES:")
        for failure in FAILED:
            print("  " + failure)
        return 1
    print("TRUCKSCENES RADAR OK  (loader %d checks, renderer 7, metadata 3)"
          % 10)
    return 0


if __name__ == "__main__":
    sys.exit(main())
