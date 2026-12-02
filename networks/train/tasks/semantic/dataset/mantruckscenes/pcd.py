"""Pure-numpy reader/writer for PCL ``.pcd`` point-cloud files.

MAN TruckScenes stores every LiDAR and radar scan as a PCD file (``VERSION
0.7``).  The layout is the plain PCL one::

    VERSION 0.7
    FIELDS x y z vrel_x vrel_y vrel_z rcs
    SIZE 4 4 4 4 4 4 4
    TYPE F F F F F F F
    COUNT 1 1 1 1 1 1 1
    WIDTH 784
    HEIGHT 1
    VIEWPOINT 0 0 0 1 0 0 0
    POINTS 784
    DATA binary

That is deliberately *not* the flavour nuScenes ships: nuScenes prefixes the
header with a ``#`` comment line and omits ``COUNT``/``HEIGHT``, which is why
:py:`dataset.nuscenes.radar` has its own 18-field header parser.  Here the
header is parsed generically, so radar (7 float32 fields) and LiDAR
(``x y z intensity timestamp``) both go through the same code path.

Everything is numpy: the binary payload is one ``np.frombuffer`` call against
a structurally-equivalent dtype, so a scan decodes without ``struct`` loops.

``DATA binary_compressed`` (what every TruckScenes LiDAR file uses) is PCL's
liblzf blob, not LZF or LZ4: ``pcl::lzfDecompress`` runs on the bytes that
follow a little-endian ``(compressed_size, uncompressed_size)`` pair, which
``pcl/io/src/pcd_io.cpp`` reads at ``data_idx + 0`` / ``data_idx + 4``.
:py:`lzf_decompress` below is a dependency-free port of that decoder.

MAN TruckScenes writes the decoded records **field-major (planar)**, not in
PCL's interleaved order: field ``i`` starts at ``sum(size[:i]) * n_points``.
Both layouts have identical byte counts, so they are told apart by content
(:py:`detect_layout`); the ``int64`` timestamp column of the LiDAR clouds is
what discriminates them -- see that function's docstring.
"""
from __future__ import annotations

import struct
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "PCD_TYPES",
    "PcdFormatError",
    "parse_header",
    "record_dtype",
    "decode_payload",
    "read_pcd",
    "column_map",
    "detect_layout",
    "lzf_decompress",
    "write_pcd",
]

# PCD TYPE letter -> numpy dtype string for each supported element SIZE.
PCD_TYPES: Dict[str, Dict[int, str]] = {
    "F": {2: "<f2", 4: "<f4", 8: "<f8"},
    "I": {1: "<i1", 2: "<i2", 4: "<i4", 8: "<i8"},
    "U": {1: "<u1", 2: "<u2", 4: "<u4", 8: "<u8"},
}

# ``DATA`` values PCL writes; only the first two are decodable here.
_BINARY = "binary"
_ASCII = "ascii"
_BINARY_COMPRESSED = "binary_compressed"


class PcdFormatError(ValueError):
    """Raised when a ``.pcd`` header or payload cannot be interpreted."""


def lzf_decompress(data: bytes, out_len: int) -> bytes:
    """Decode a liblzf stream (the codec behind PCL ``binary_compressed``).

    Port of liblzf ``lzf_decompress`` (``pcl::lzfDecompress`` wraps it):

    * control byte ``< 32``  -> literal run of ``ctrl + 1`` bytes
    * control byte ``>= 32`` -> back-reference; length is ``ctrl >> 5`` (plus a
      following byte when that is 7) and the copy is ``length + 2`` bytes from
      ``((ctrl & 0x1f) << 8) + 1 + next byte`` before the output position.

    Overlapping back-references are copied byte-by-byte like the C decoder
    does, because liblzf emits them for runs of repeated values.
    """
    out = bytearray(out_len)
    ip = 0
    op = 0
    n = len(data)
    while ip < n:
        ctrl = data[ip]
        ip += 1
        if ctrl < 32:
            run = ctrl + 1
            if ip + run > n or op + run > out_len:
                raise PcdFormatError("lzf literal run overruns the stream")
            out[op:op + run] = data[ip:ip + run]
            ip += run
            op += run
            continue
        length = ctrl >> 5
        distance = (ctrl & 0x1f) << 8
        if length == 7:
            if ip >= n:
                raise PcdFormatError("lzf stream ends inside a long match")
            length += data[ip]
            ip += 1
        if ip >= n:
            raise PcdFormatError("lzf stream ends inside a back-reference")
        distance += 1 + data[ip]
        ip += 1
        length += 2
        ref = op - distance
        if ref < 0 or op + length > out_len:
            raise PcdFormatError(
                "lzf back-reference out of range (offset %d, length %d at %d)"
                % (distance, length, op))
        if distance >= length:
            out[op:op + length] = out[ref:ref + length]
        else:
            for i in range(length):
                out[op + i] = out[ref + i]
        op += length
    if op != out_len:
        raise PcdFormatError(
            "lzf stream produced %d bytes, header declares %d" % (op, out_len))
    return bytes(out)


# A wide integer column counts as a TruckScenes microsecond timestamp only
# inside this window; dataset timestamps are ~1.69e15 us, while reading the
# same bytes with the wrong record layout lands orders of magnitude outside it.
_TS_MIN = 1e14
_TS_MAX = 1e18


def _planar_offsets(meta: Dict) -> List[int]:
    """Byte offset of each field when the payload is stored field-major."""
    offsets: List[int] = []
    offset = 0
    for size in meta["sizes"]:
        offsets.append(offset)
        offset += size * meta["n_points"]
    return offsets


def _looks_like_timestamp(values: np.ndarray) -> bool:
    if values.size == 0:
        return False
    # float64 keeps uint64 magnitudes comparable without wrap-around.
    wide = values.astype(np.float64)
    return bool(wide.min() >= _TS_MIN and wide.max() <= _TS_MAX)


def detect_layout(meta: Dict, payload: bytes) -> str:
    """Return ``"interleaved"`` or ``"planar"`` for a binary payload.

    PCL's own writer interleaves every field inside one record; MAN
    TruckScenes writes the fields as ``n_points``-long blocks (planar).  Both
    layouts occupy the same number of bytes, so the header cannot tell them
    apart.  The discriminator is the wide integer ``timestamp`` field of the
    LiDAR clouds: read planar it holds ~1.69e15 us, while the same 8 bytes read
    interleaved are the mantissa of a small float and land on nonsense (e.g.
    1.36e19).  Files without a wide integer field keep PCL's interleaved order,
    which is what the TruckScenes radar clouds use.
    """
    n_points = meta["n_points"]
    if n_points == 0:
        return "interleaved"
    wide = [index for index, (letter, size) in enumerate(
        zip(meta["types"], meta["sizes"])) if letter in ("I", "U") and size == 8]
    if not wide:
        return "interleaved"

    record_size = sum(meta["sizes"])
    try:
        record = np.frombuffer(payload[:record_size * n_points],
                              dtype=record_dtype(meta))
    except ValueError:
        record = None
    offsets = _planar_offsets(meta)
    for index in wide:
        kind = PCD_TYPES[meta["types"][index]][meta["sizes"][index]]
        if record is not None and record.shape[0] == n_points:
            if _looks_like_timestamp(record["f%d" % index]):
                return "interleaved"
        planar = None
        if offsets[index] + 8 * n_points <= len(payload):
            planar = np.frombuffer(payload, dtype=kind, count=n_points,
                                   offset=offsets[index])
        if planar is not None and _looks_like_timestamp(planar):
            return "planar"
    raise PcdFormatError(
        "%s: cannot tell interleaved from planar payload; no int64 column reads "
        "as a microsecond timestamp" % meta.get("path", "<pcd>"))


def _fields_of(parts: Sequence[str]) -> List[str]:
    return [name.strip() for name in parts]


def parse_header(path: str) -> Dict:
    """Parse the ASCII header of ``path`` and return its metadata.

    Returns a dict with:

    ``fields``   list of field names, in payload order (duplicates allowed)
    ``sizes``    element size per field, in bytes
    ``types``    PCL type letter per field (``F``/``I``/``U``)
    ``count``    elements per field (only ``1`` is supported)
    ``width`` / ``height`` / ``points``  grid/point counts as written
    ``n_points`` point count the payload must hold (``POINTS`` if present,
                 else ``WIDTH * HEIGHT``)
    ``data``     lower-cased ``DATA`` value
    ``header_bytes`` byte offset where the payload starts
    ``compressed_size`` / ``original_size``  ``binary_compressed`` only: the
                 sizes PCL writes ahead of the liblzf blob
    ``version`` / ``viewpoint``  raw header strings, kept for debugging
    """
    fields: Optional[List[str]] = None
    sizes: Optional[List[int]] = None
    types: Optional[List[str]] = None
    count: Optional[List[int]] = None
    width: Optional[int] = None
    height: Optional[int] = None
    points: Optional[int] = None
    version: Optional[str] = None
    data: Optional[str] = None
    viewpoint: Optional[str] = None

    with open(path, "rb") as fh:
        offset = 0
        header_end = None
        for raw in fh:
            offset += len(raw)
            line = raw.decode("utf-8", "replace").strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            key, rest = parts[0].upper(), parts[1:]
            if key == "FIELDS":
                fields = _fields_of(rest)
            elif key == "SIZE":
                sizes = [int(value) for value in rest]
            elif key == "TYPE":
                types = [value.upper() for value in rest]
            elif key == "COUNT":
                count = [int(value) for value in rest]
            elif key == "WIDTH":
                width = int(rest[0])
            elif key == "HEIGHT":
                height = int(rest[0])
            elif key == "POINTS":
                points = int(rest[0])
            elif key == "VERSION":
                version = rest[0] if rest else None
            elif key == "VIEWPOINT":
                viewpoint = " ".join(rest)
            elif key == "DATA":
                data = rest[0].lower() if rest else None
                header_end = offset
                break
        if header_end is None:
            raise PcdFormatError("%s: header has no DATA line" % path)

    if not fields:
        raise PcdFormatError("%s: header has no FIELDS line" % path)
    n_fields = len(fields)
    if sizes is None or len(sizes) != n_fields:
        raise PcdFormatError(
            "%s: SIZE must list one size per FIELDS entry (%d)" % (path, n_fields))
    if types is None or len(types) != n_fields:
        raise PcdFormatError(
            "%s: TYPE must list one type per FIELDS entry (%d)" % (path, n_fields))
    if count is None:
        count = [1] * n_fields
    if len(count) != n_fields:
        raise PcdFormatError(
            "%s: COUNT must list one count per FIELDS entry (%d)" % (path, n_fields))
    if any(value != 1 for value in count):
        raise PcdFormatError(
            "%s: multi-element fields (COUNT > 1) are not supported" % path)
    if data not in (_BINARY, _ASCII, _BINARY_COMPRESSED):
        raise PcdFormatError("%s: unsupported DATA %r" % (path, data))
    compressed_size = None
    original_size = None
    if data == _BINARY_COMPRESSED:
        # PCL writes two little-endian uint32 sizes right after the DATA line.
        with open(path, "rb") as fh:
            fh.seek(header_end)
            sizes_pair = fh.read(8)
        if len(sizes_pair) < 8:
            raise PcdFormatError("%s: binary_compressed payload has no sizes" % path)
        compressed_size, original_size = struct.unpack("<II", sizes_pair)
        if compressed_size == 0 or original_size == 0:
            raise PcdFormatError(
                "%s: binary_compressed sizes are zero (%d, %d)"
                % (path, compressed_size, original_size))

    if points is None:
        n_points = (width or 0) * (height or 1)
    else:
        n_points = points
    if width is not None and height is not None and height > 0 and points:
        if width * height != n_points:
            raise PcdFormatError(
                "%s: WIDTH*HEIGHT (%d) disagrees with POINTS (%d)"
                % (path, width * height, n_points))

    return {
        "fields": fields,
        "sizes": sizes,
        "types": types,
        "count": count,
        "width": width,
        "height": height,
        "points": points,
        "n_points": n_points,
        "data": data,
        "header_bytes": header_end,
        "compressed_size": compressed_size,
        "original_size": original_size,
        "version": version,
        "viewpoint": viewpoint,
        "path": path,
    }


def record_dtype(meta: Dict) -> np.dtype:
    """Structural dtype matching one header record (field order preserved)."""
    names: List[str] = []
    kinds: List[str] = []
    for index, (letter, size) in enumerate(zip(meta["types"], meta["sizes"])):
        table = PCD_TYPES.get(letter)
        if table is None or size not in table:
            raise PcdFormatError(
                "unsupported PCD field TYPE %r SIZE %d for field %r"
                % (letter, size, meta["fields"][index]))
        names.append("f%d" % index)
        kinds.append(table[size])
    return np.dtype({"names": names, "formats": kinds})


def column_map(meta: Dict) -> Dict[str, int]:
    """``{field name: column index}``; the first occurrence wins on duplicates."""
    mapping: Dict[str, int] = {}
    for index, name in enumerate(meta["fields"]):
        mapping.setdefault(name, index)
    return mapping


def decode_payload(payload: bytes, meta: Dict, layout: Optional[str] = None
                   ) -> np.ndarray:
    """Decode the payload into a ``(n_points, n_fields)`` float64 matrix.

    Integer fields are widened to float64 so downstream maths (and the
    snowfall-style float32 tensors) see one dtype.  ``layout`` overrides
    :py:`detect_layout` when the caller already knows the file's ordering.
    """
    n_fields = len(meta["fields"])
    n_points = meta["n_points"]
    if n_points == 0:
        return np.zeros((0, n_fields), dtype=np.float64)

    if meta["data"] == _BINARY_COMPRESSED:
        blob = payload[8:8 + meta["compressed_size"]]
        if len(blob) < meta["compressed_size"]:
            raise PcdFormatError(
                "payload holds %d compressed bytes, header declares %d"
                % (len(blob), meta["compressed_size"]))
        expected = sum(meta["sizes"]) * n_points
        if meta["original_size"] != expected:
            raise PcdFormatError(
                "uncompressed size %d disagrees with record size %d x %d points"
                % (meta["original_size"], sum(meta["sizes"]), n_points))
        raw = lzf_decompress(blob, meta["original_size"])
        return _decode_records(raw, meta,
                               layout or detect_layout(meta, raw))

    if meta["data"] == _BINARY:
        return _decode_records(payload, meta,
                               layout or detect_layout(meta, payload))

    text = payload.decode("utf-8", "replace")
    values = np.fromstring(text, dtype=np.float64, sep=" ")
    if values.size != n_points * n_fields:
        raise PcdFormatError(
            "ascii payload holds %d values, header declares %d x %d"
            % (values.size, n_points, n_fields))
    return values.reshape(n_points, n_fields)


def _decode_records(payload: bytes, meta: Dict, layout: str) -> np.ndarray:
    """Read a binary payload either as interleaved records or field blocks."""
    n_fields = len(meta["fields"])
    n_points = meta["n_points"]

    if layout == "planar":
        columns = []
        for index, offset in enumerate(_planar_offsets(meta)):
            kind = PCD_TYPES[meta["types"][index]][meta["sizes"][index]]
            columns.append(np.frombuffer(payload, dtype=kind, count=n_points,
                                         offset=offset))
        return np.stack(columns, axis=1).astype(np.float64)
    if layout != "interleaved":
        raise PcdFormatError("unknown pcd layout %r" % layout)

    dtype = record_dtype(meta)
    # Slice rather than let np.frombuffer raise on a truncated file, so a
    # short payload reports the size mismatch instead of a buffer error.
    record = np.frombuffer(payload[:dtype.itemsize * n_points], dtype=dtype)
    if record.shape[0] != n_points:
        raise PcdFormatError(
            "payload holds %d records, header declares %d"
            % (record.shape[0], n_points))
    return np.stack([record["f%d" % i] for i in range(n_fields)], axis=1
                    ).astype(np.float64)


def read_pcd(path: str, fields: Optional[Sequence[str]] = None,
             layout: Optional[str] = None) -> Tuple[np.ndarray, Dict]:
    """Read a ``.pcd`` file.

    ``fields`` optionally selects/reorders columns; returns the matrix and the
    parsed header meta.  A requested field missing from the file raises
    :py:`PcdFormatError`.
    """
    meta = parse_header(path)
    with open(path, "rb") as fh:
        fh.seek(meta["header_bytes"])
        payload = fh.read()
    values = decode_payload(payload, meta, layout)
    if fields is None:
        return values, meta

    mapping = column_map(meta)
    missing = [name for name in fields if name not in mapping]
    if missing:
        raise PcdFormatError(
            "%s has fields %s, requested %s"
            % (path, meta["fields"], missing))
    columns = [mapping[name] for name in fields]
    return values[:, columns], meta


def write_pcd(path: str, values: np.ndarray, fields: Sequence[str],
              types: Optional[Sequence[str]] = None,
              sizes: Optional[Sequence[int]] = None,
              data: str = _BINARY,
              viewpoint: Optional[str] = None) -> None:
    """Write a ``.pcd`` file for a ``(n_points, n_fields)`` array.

    Exists so the loader can be tested against files we generate ourselves,
    and so rendered/debug clouds can be dumped for CloudCompare.
    """
    values = np.asarray(values)
    if values.ndim != 2:
        raise ValueError("values must be (n_points, n_fields)")
    n_points, n_fields = values.shape
    if len(fields) != n_fields:
        raise ValueError("fields must name every column (%d)" % n_fields)
    types = list(types) if types is not None else ["F"] * n_fields
    sizes = list(sizes) if sizes is not None else [4] * n_fields
    if len(types) != n_fields or len(sizes) != n_fields:
        raise ValueError("types/sizes must have one entry per column")

    dtype = record_dtype({
        "fields": fields,
        "types": [t.upper() for t in types],
        "sizes": sizes,
        "count": [1] * n_fields,
    })
    record = np.zeros(n_points, dtype=dtype)
    for index, name in enumerate(fields):
        record["f%d" % index] = values[:, index]

    lines = [
        "VERSION 0.7",
        "FIELDS " + " ".join(fields),
        "SIZE " + " ".join(str(size) for size in sizes),
        "TYPE " + " ".join(t.upper() for t in types),
        "COUNT " + " ".join("1" for _ in fields),
        "WIDTH %d" % n_points,
        "HEIGHT 1",
        "VIEWPOINT " + (viewpoint or "0 0 0 1 0 0 0"),
        "POINTS %d" % n_points,
        "DATA %s" % data,
    ]
    header = ("\n".join(lines) + "\n").encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(header)
        if data == _BINARY:
            fh.write(record.tobytes())
        elif data == _ASCII:
            for row in values:
                fh.write((" ".join(repr(float(value)) for value in row)
                          + "\n").encode("utf-8"))
        else:
            raise ValueError("write_pcd supports DATA binary/ascii only")
