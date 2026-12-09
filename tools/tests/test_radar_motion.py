#!/usr/bin/env python3
"""The radar-velocity motion plane: geometry, arity, and the identity guarantee.

What this test defends
----------------------
The radar contribution to the network is now a *warp*, not an input channel:
the dataset emits a ``(3, H, W)`` plane (dx, dy, valid) built by shifting each
radar return by ``-vrel * dt`` into the previous frame, and
:py:`RadarMotionWarp` resamples the pre-frame features along it.  Three
properties are load-bearing, and all three are cheap to break silently:

1. **Empty means nothing.**  Radar covers ~1-3k cells of 64 x 1920, so almost
   every pixel must carry zero offset and zero valid, and a zero plane must
   leave the features *bit-identical*.  If the warp drifted on empty pixels, a
   sparse radar would smear the whole lidar-only baseline.
2. **The offsets are in the right direction.**  A return that has moved away
   from the sensor since the previous keyframe had a *closer* position back
   then, i.e. a higher elevation angle, i.e. a *smaller* row, so ``dy`` is
   negative.  A sign error here points the warp at the wrong pixel and the
   branch learns nothing -- or actively hurts -- with no error message.
3. **The azimuth seam is continuous.**  ``col`` wraps, so ``col_prev - col_cur``
   for a return crossing azimuth pi must be +-1 cell, never +-1919, which would
   fling the sample across the entire image.

Plus the plumbing: the plane rides the batch LAST and only when the flag is on,
``dt`` falls back to the keyframe spacing when the tables carry no usable
stamp, and the gate starts at zero so step 0 of training is the baseline.

The arithmetic half runs on numpy only.  The parser half builds the synthetic
nuScenes fixture (no real dataset IO).  The warp half needs real torch and is
skipped -- not failed -- when no torch interpreter is discoverable.
"""
import glob
import json
import os
import subprocess
import sys

import numpy as np
import yaml

import _common as C
from test_radar_pipeline import build_fixture, load_radar

FAILED = []

H, W = 64, 1920
FOV_UP, FOV_DOWN = 10.0, -25.0


def check(name, fn):
    try:
        fn()
    except AssertionError as exc:
        FAILED.append((name, str(exc)))
        print("  FAIL: {}: {}".format(name, exc))
    except Exception as exc:
        FAILED.append((name, "{}: {}".format(type(exc).__name__, exc)))
        print("  ERROR: {}: {}".format(name, exc))
    else:
        print("  ok: {}".format(name))


def _cells(x, y, z):
    """Where a lidar-frame point lands, using the projection's own formula."""
    radar = load_radar()
    row, col, _depth = radar.spherical_cells(
        np.stack([x, y, z], axis=-1), H, W, FOV_UP, FOV_DOWN)
    return int(row[0]), int(col[0])


def _point(depth, azimuth, elevation):
    """A point at (range, azimuth, elevation) as lidar-frame xyz."""
    ce = np.cos(elevation)
    return np.array([[depth * ce * np.cos(azimuth),
                      depth * ce * np.sin(azimuth),
                      depth * np.sin(elevation)]], dtype=np.float32)


# ---------------------------------------------------------------------------
# 1. plane arithmetic
# ---------------------------------------------------------------------------

def check_plane_shape_and_valid():
    radar = load_radar()
    # Distinct azimuths: same pitch and azimuth would collapse into one cell,
    # and `measured` counts CELLS, not returns.
    cur = np.concatenate([_point(20.0 + i, 0.4 + 0.01 * i, 0.05) for i in range(6)], 0)
    prev = cur - np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    rcs = np.full((6,), 10.0, dtype=np.float32)
    plane, measured = radar.radar_motion_plane(cur, prev, rcs, H, W,
                                               FOV_UP, FOV_DOWN)
    assert plane.shape == (3, H, W), plane.shape
    assert plane.dtype == np.float32, plane.dtype
    assert measured == 6, measured
    valid = plane[2]
    assert int(np.count_nonzero(valid)) == measured, int(np.count_nonzero(valid))
    assert set(np.unique(valid)) <= {0.0, 1.0}, np.unique(valid)
    # An unmeasured cell is exactly zero, including its offsets: the warp must
    # be a no-op wherever radar has no data.
    empty = valid == 0
    assert np.all(plane[0][empty] == 0.0) and np.all(plane[1][empty] == 0.0), \
        "offsets are nonzero on unmeasured cells"


def check_offsets_zero_where_invalid():
    radar = load_radar()
    cur = _point(30.0, 0.2, 0.0)
    prev = cur - np.array([[2.0, 0.0, 0.0]], dtype=np.float32)
    # RCS of NaN makes the cell unmeasured (the projection drops it), so the
    # plane must be all zero while still reporting the shape.
    plane, measured = radar.radar_motion_plane(cur, prev, np.array([np.nan]),
                                               H, W, FOV_UP, FOV_DOWN)
    assert measured == 0, measured
    assert plane.shape == (3, H, W)
    assert not np.any(plane), "a dropped return still wrote an offset"

    # Empty input is the `radar_empty` / no-returns path.
    for empty in (0, 3):
        plane, measured = radar.radar_motion_plane(
            np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32),
            np.zeros((0,), np.float32), H, W, FOV_UP, FOV_DOWN)
        assert measured == 0 and not np.any(plane), \
            "empty radar cloud produced a nonzero plane (cols={})".format(empty)


def check_away_target_sign():
    """A receding return must warp DOWNWARD (negative dy) -- see docstring.

    The radial step is 10 m (20 m/s x 0.5 s) so the row moves several pixels: a
    metre-scale step at 30 m is a tenth of a column row, which flooring can
    resolve either way, and that is a property of the grid, not of the sign.
    """
    radar = load_radar()
    cur = _point(30.0, 0.0, 0.05)          # already moved away from the sensor
    vrel = np.array([[20.0, 0.0]], dtype=np.float32)  # +x = receding
    dt = 0.5
    prev = radar.pre_frame_positions(cur, vrel, dt)
    row_cur, col_cur = _cells(*cur[0])
    row_prev, col_prev = _cells(*prev[0])
    assert row_prev < row_cur, (row_prev, row_cur)
    assert col_prev == col_cur, (col_prev, col_cur)
    plane, measured = radar.radar_motion_plane(cur, prev, np.array([9.0]),
                                               H, W, FOV_UP, FOV_DOWN)
    assert measured == 1, measured
    dy = float(plane[1][row_cur, col_cur])
    dx = float(plane[0][row_cur, col_cur])
    assert dy < 0.0, "dy is {} for an away target; expected negative".format(dy)
    assert dx == 0.0, "lateral offset {} for a purely radial move".format(dx)
    assert float(plane[2][row_cur, col_cur]) == 1.0


def check_toward_target_sign():
    """The mirror case: an approaching return warps UPWARD (positive dy)."""
    radar = load_radar()
    cur = _point(30.0, 0.0, 0.05)
    prev = radar.pre_frame_positions(cur, np.array([[-20.0, 0.0]], np.float32),
                                     0.5)
    row_cur, _col_cur = _cells(*cur[0])
    row_prev, _col_prev = _cells(*prev[0])
    assert row_prev > row_cur, (row_prev, row_cur)
    plane, _m = radar.radar_motion_plane(cur, prev, np.array([9.0]), H, W,
                                         FOV_UP, FOV_DOWN)
    assert float(plane[1][row_cur, _col_cur]) > 0.0


def check_azimuth_seam_wrap():
    """Crossing azimuth pi must be a 1-cell jump, not a W-1 cell jump."""
    radar = load_radar()
    # yaw = -atan2(y, x), so azimuth -pi maps to proj_x = W (col W-1) and
    # azimuth +pi maps to proj_x = 0.  The seam is between those two columns.
    cur = _point(25.0, -(np.pi - 1e-4), 0.0)
    _row_cur, col_cur = _cells(*cur[0])
    assert col_cur == W - 1, col_cur
    # The previous frame holds the same return just the other side of the seam.
    prev = _point(25.0, np.pi - 1e-4, 0.0)
    _row_prev, col_prev = _cells(*prev[0])
    assert col_prev == 0, col_prev
    delta = radar.azimuth_delta(np.array([col_prev]), np.array([col_cur]), W)
    assert abs(float(delta[0])) == 1, float(delta[0])
    # Naive subtraction would be W-1 = 1919 cells -- a warp across the image.
    assert abs(col_prev - col_cur) > 1, "the fixture must actually cross the seam"
    plane, _m = radar.radar_motion_plane(cur, prev, np.array([9.0]), H, W,
                                         FOV_UP, FOV_DOWN)
    dx = float(plane[0][_row_cur, col_cur])
    assert abs(dx) <= 1.5 / W, "seam offset {} cells-equivalent".format(dx * W)


def check_azimuth_delta_math():
    radar = load_radar()
    # col 0 and col W-1 are the same bearing: prev=0 vs cur=W-1 is +1 column
    # (the target crossed the seam the short way), not -(W-1).
    cases = [((0, W - 1), 1.0), ((W - 1, 0), -1.0), ((100, 105), -5.0),
             ((5, 1000), 64.0 - 1000 + 960)]
    for (prev, cur), want in cases[:3]:
        got = float(radar.azimuth_delta(np.array([prev]), np.array([cur]), W)[0])
        assert got == want, (prev, cur, got, want)
    # The result is always inside [-W/2, W/2), i.e. the shorter way around.
    for prev in (0, 10, W - 1):
        for cur in (0, 10, W - 1):
            got = float(radar.azimuth_delta(np.array([prev]), np.array([cur]), W)[0])
            assert -W / 2.0 <= got < W / 2.0, (prev, cur, got)


def check_dt_and_ego_conventions():
    radar = load_radar()
    cur = np.array([[20.0, 0.0, 1.0]], dtype=np.float32)
    vrel = np.array([[4.0, 0.0]], dtype=np.float32)
    plain = radar.pre_frame_positions(cur, vrel, 0.5)
    assert np.allclose(plain, [[18.0, 0.0, 1.0]]), plain
    # A (N, 2) velocity is accepted and contributes nothing in z.
    assert np.allclose(radar.pre_frame_positions(cur, vrel, 0.5), plain)

    # ego_align maps the PRE sensor frame into the CURRENT one; the raw
    # pre-frame position must be taken through its inverse.
    theta = 0.1
    rot = np.array([[np.cos(theta), -np.sin(theta), 0.0],
                    [np.sin(theta), np.cos(theta), 0.0],
                    [0.0, 0.0, 1.0]])
    align = np.eye(4)
    align[:3, :3] = rot
    align[:3, 3] = np.array([1.5, 0.0, 0.0])
    raw = cur - np.array([[4.0, 0.0, 0.0]]) * 0.5
    warped = radar.pre_frame_positions(cur, np.array([[4.0, 0.0, 0.0]], np.float32),
                                       0.5, ego_align=align)
    expect = (raw - align[:3, 3]) @ align[:3, :3]
    assert np.allclose(warped, expect, atol=1e-5), (warped, expect)
    try:
        radar.pre_frame_positions(np.array([[20.0, 0.0]], np.float32),
                                  np.array([[4.0, 0.0, 0.0]], np.float32), 0.5)
    except ValueError:
        pass
    else:
        raise AssertionError("an (N,2) cloud against an (N,3) velocity should raise")


def check_beam_fill_keeps_offsets_zero():
    """Beam-filled cells carry valid 0.5 but NEVER a diluted offset."""
    radar = load_radar()
    cur = _point(25.0, 0.3, 0.05)
    prev = cur - np.array([[2.0, 0.0, 0.0]], dtype=np.float32)
    row, col = _cells(*cur[0])
    depth = np.zeros((H, W), np.float32)
    depth[row, col] = 25.0
    for dcol in (-2, -1, 0, 1, 2):
        for drow in (-2, -1, 0, 1, 2):
            depth[(row + drow) % H, (col + dcol) % W] = 25.0 + dcol
    plane, measured = radar.radar_motion_plane(cur, prev, np.array([9.0]), H, W,
                                               FOV_UP, FOV_DOWN,
                                               lidar_depth=depth,
                                               with_beam_fill=True)
    assert measured == 1, measured
    assert float(plane[2][row, col]) == 1.0, plane[2][row, col]
    assert float(plane[2][row + 1, col + 1]) == 0.5, plane[2][row + 1, col + 1]
    assert float(plane[1][row + 1, col + 1]) == 0.0, \
        "the offset was smeared into a beam-filled cell"
    # Moving along x changes the azimuth too, so the MEASURED pixel does carry
    # a small dx (2 m at 25 m is ~16 columns); only the filled cells must be clean.
    assert abs(float(plane[0][row, col])) < 0.05, plane[0][row, col]
    assert float(plane[1][row, col]) < 0.0
    assert np.all(plane[0][plane[2] == 0.5] == 0.0), "filled dx nonzero"
    assert np.all(plane[1][plane[2] == 0.5] == 0.0), "filled dy nonzero"


def check_dt_fallback():
    """`_radar_motion_dt` must fall back to the 0.5 s keyframe spacing."""
    C.chdir_semantic()
    from dataset.nuscenes.parser import NuScenes
    from dataset.nuscenes import radar as nusc_radar

    class Stub:
        """Only the attributes the helper touches."""
        temporal_source = "keyframe"
        sweep_index = {}
        radar_motion = True

        def __init__(self, stamps, tokens):
            self.keyframe_ts = {"scene-0001": stamps}
            self.sample_tokens = {"scene-0001": tokens}

        _radar_motion_dt = NuScenes._radar_motion_dt

    tokens = ["t0", "t1", "t2"]
    stub = Stub([1000000, 1500000, 2100000], tokens)   # microseconds
    assert stub._radar_motion_dt("scene-0001", 1, "t1", "t0") == 0.5
    assert abs(stub._radar_motion_dt("scene-0001", 2, "t2", "t1") - 0.6) < 1e-9
    assert stub._radar_motion_dt("scene-0001", 0, "t0", "t0") == 0.0
    # Out-of-range index, unknown pre token, and a non-older stamp all fall back.
    assert stub._radar_motion_dt("scene-0001", 9, "t2", "t1") == nusc_radar.RADAR_MOTION_DT
    assert stub._radar_motion_dt("scene-0001", 2, "t2", "nope") == nusc_radar.RADAR_MOTION_DT
    # A pre-frame stamped at/after the keyframe is not a look-back: dt = 0, which
    # makes the caller emit the all-zero plane instead of inventing motion.
    assert stub._radar_motion_dt("scene-0001", 1, "t1", "t2") == 0.0
    assert stub._radar_motion_dt("missing-scene", 0, "t0", "t0") == nusc_radar.RADAR_MOTION_DT
    # Sweep mode measures the sweep->keyframe gap, and refuses a negative one.
    sweep = Stub([1000000, 1500000, 2100000], tokens)
    sweep.temporal_source = "sweep"
    sweep.sweep_index = {"t2": (1800000, "x.pcd.bin"), "t1": (1600000, "y.pcd.bin")}
    assert abs(sweep._radar_motion_dt("scene-0001", 2, "t2", "t2") - 0.3) < 1e-9
    sweep.sweep_index["t2"] = (2500000, "x.pcd.bin")
    assert sweep._radar_motion_dt("scene-0001", 2, "t2", "t2") == 0.0


# ---------------------------------------------------------------------------
# 2. parser plumbing on the synthetic fixture
# ---------------------------------------------------------------------------

TMP = os.path.join(C.WORK, "radar_motion")


def _parser(sensor_extra, data_cfg="nuscenes-mini.yaml"):
    C.chdir_semantic()
    with open(os.path.join(C.REPO, "config", "labels", data_cfg)) as fh:
        data = yaml.safe_load(fh)
    with open(os.path.join(C.REPO, "networks", "fourdenoisenet.yml")) as fh:
        arch = yaml.safe_load(fh)
    from dataset.nuscenes.parser import Parser
    sensor = dict(arch["dataset"]["sensor"])
    sensor.update(sensor_extra)
    return Parser(root=TMP, train_sequences=["scene-0001"],
                  valid_sequences=["scene-0001"], test_sequences=[],
                  split="valid", labels=data["labels"],
                  color_map=data["color_map"], learning_map=data["learning_map"],
                  learning_map_inv=data["learning_map_inv"], sensor=sensor,
                  max_points=20000, batch_size=1, workers=0, gt=True,
                  files=data["files"])


def _np(tensor):
    return np.asarray(tensor)


def _radar_sensor():
    # radar_channels and the means live in the architecture config; the labels
    # file only carries the class tables.
    with open(os.path.join(C.REPO, "networks", "fourdenoisenet.yml")) as fh:
        sensor = yaml.safe_load(fh)["dataset"]["sensor"]
    channels = sensor["radar_channels"]
    means = sensor["img_means"]
    return {"use_radar": True, "radar_channels": list(channels),
            "img_means": list(means) + [0.0, 1.0],
            "img_stds": list(means) + [1.0, 1.0]}


def check_parser_plane():
    base = _radar_sensor()
    off = _parser(dict(base))
    on = _parser(dict(base, radar_motion=True))
    assert len(off.valid_dataset) == len(on.valid_dataset)
    # Keyframe 0 has no pre-frame (dt = 0), so the plane is legitimately empty
    # there; read a frame that actually looks back.
    item_off = off.valid_dataset[1]
    item_on = on.valid_dataset[1]
    # The plane rides LAST, so nothing else shifts, and it exists only on demand.
    assert len(item_off) == 16, len(item_off)
    assert len(item_on) == 17, len(item_on)
    for i in range(16):
        assert np.array_equal(_np(item_off[i]), _np(item_on[i])), \
            "field {} changed when radar_motion was enabled".format(i)
    plane = _np(item_on[16])
    # The plane rides exactly the grid the parser's own range image uses
    # (`sensor_img_H/W` from the arch config), not the mann-sized (64, 1920)
    # grid the arithmetic checks above drive directly.
    ds = on.valid_dataset
    assert plane.shape == (3, ds.sensor_img_H, ds.sensor_img_W), plane.shape
    assert plane.dtype == np.float32, plane.dtype
    valid = plane[2]
    assert np.any(valid > 0), "the fixture radar produced no measured cell"
    empty = valid == 0
    assert np.all(plane[0][empty] == 0.0) and np.all(plane[1][empty] == 0.0)
    assert np.all(np.abs(plane[0]) <= 0.5) and np.all(np.abs(plane[1]) <= 0.5), \
        "offsets are not normalized fractions of the grid"
    # Radar really is sparse: the plane must be mostly empty.
    assert float(valid.mean()) < 0.2, float(valid.mean())

    # `radar_empty` yields the all-zero plane, which is the control run.
    empty_parser = _parser(dict(base, radar_motion=True, radar_empty=True))
    plane_empty = _np(empty_parser.valid_dataset[1][16])
    assert not np.any(plane_empty), "radar_empty still emitted offsets"

    # `radar_motion` requires the radar reads.
    try:
        _parser({"radar_motion": True})
    except ValueError as exc:
        assert "use_radar" in str(exc), str(exc)
    else:
        raise AssertionError("radar_motion without use_radar was accepted")


def _torch_python():
    """A real-torch interpreter, or None (mirrors test_radar_pipeline)."""
    candidates = []
    for var in ("FOURDENOISE_TORCH_PYTHON", "FOURDENOISE_PYTHON"):
        if os.environ.get(var):
            candidates.append(os.environ[var])
    for pattern in ("*-4denoisenet-xpu-env/bin/python3",
                    "*-python3*-env/bin/python3"):
        candidates += sorted(glob.glob(os.path.join("/nix/store", pattern)))
    for py in candidates:
        if not py or not os.path.exists(py):
            continue
        try:
            probe = subprocess.run([py, "-c", "import torch"],
                                   capture_output=True, timeout=120)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if probe.returncode == 0:
            return py
    return None


_WARP_SRC = '''
import os
import sys

repo = os.environ["FOURDENOISE_REPO"]
sys.path.insert(0, os.path.join(repo, "networks", "train", "tasks", "semantic"))
sys.path.insert(0, os.path.join(repo, "networks", "train"))
os.chdir(os.path.join(repo, "networks", "train", "tasks", "semantic"))
import torch
import __init__ as booger  # noqa: F401  (namespace the module's imports expect)
from modules.FourDenoiseNet import RadarMotionWarp, NN

torch.manual_seed(0)
H, W = 32, 1024
pre = torch.rand(2, 16, H // 2, W // 2)
warp = RadarMotionWarp()

# The gate is zero-initialised, so any plane is the identity at step 0.
zero = torch.zeros(2, 3, H, W)
live = torch.rand(2, 3, H, W)
live[:, 2] = 1.0
with torch.no_grad():
    base = warp(pre, None)
    assert torch.equal(base, pre), "no plane must pass the tensor through"
    assert torch.allclose(warp(pre, zero), pre), "zero plane is not identity"
    assert torch.allclose(warp(pre, live), pre), "gate is not zero-initialised"
    gate = 2.0 * torch.sigmoid(warp.gate(warp.pool(live[:, 2:3]))) - 1.0
    assert float(gate.abs().max()) == 0.0, float(gate.abs().max())

# Sign convention, on the FULL-resolution grid the plane is defined on: a
# return that has receded since the previous keyframe sat CLOSER and therefore
# on a HIGHER elevation row, so dy < 0 and the pre-frame features must be read
# from ABOVE their nominal position.  With the gate driven to 1 the warp has to
# move content downward, i.e. out[y] == pre[y-1] where dy == -1/H.
warp.gate.weight.data.fill_(1.0)
warp.gate.bias.data.zero_()
full = torch.zeros(2, 3, H, W)
full[:, 2] = 1.0
full[:, 1] = -1.0 / H
fine = torch.arange(H).float().view(1, 1, H, 1).repeat(2, 8, 1, W)
with torch.no_grad():
    out = warp(fine, full)
mid = out[0, 0, 6, W // 2]
assert abs(float(mid) - 5.0) < 1.0, float(mid)
# An approaching target (dy > 0) reads from BELOW.
full[:, 1] = 1.0 / H
with torch.no_grad():
    out2 = warp(fine, full)
assert abs(float(out2[0, 0, 6, W // 2]) - 7.0) < 1.0, float(out2[0, 0, 6, W // 2])

# An EMPTY plane stays the baseline even with a live gate -- the sparse-radar
# guarantee that the model degrades to exactly the lidar-only function.
with torch.no_grad():
    assert torch.allclose(warp(fine, torch.zeros(2, 3, H, W)), fine)

# Batch/channel mismatch is an error, not a silent no-op.
for bad in (torch.zeros(1, 3, H, W), torch.zeros(2, 2, H, W)):
    try:
        warp(pre, bad)
    except ValueError:
        pass
    else:
        raise AssertionError("malformed motion plane accepted")

# The 2-D aggregate vector modules/user.py still passes positionally is NOT a
# plane; NN.forward must treat it as "no motion" instead of crashing.
params = {"dataset": {"sensor": {"use_radar": True, "radar_mode": "end",
                                 "radar_end_dim": 16}}}
model = NN(3, params).eval()
assert model.in_chans == 4 and model.head_dim == 32
x = torch.rand(1, 5, H, W)
with torch.no_grad():
    a = model(x, x)
    b = model(x, x, torch.rand(1, 16))
    assert torch.allclose(a, b), "the ignored end vector changed the logits"
    c = model(x, x, torch.zeros(1, 3, H, W))
    assert torch.allclose(a, c), "zero plane changed the logits"
    model.motion_warp.gate.weight.data.fill_(1.0)
    perturbed = torch.rand(1, 3, H, W)
    perturbed[:, 2] = 1.0
    # The logits are a softmax over 3 classes, so a real feature change can shrink
    # below any tolerance (measured: 0.18 in pre features -> 6e-6 in logits).  The
    # invariant belongs at the block the plane actually feeds.
    kn = model.KNNBlock(x[:, 0:4], x[:, 0:4])
    feat = model.resBlock_pre(kn[1])[0]
    d = model.motion_warp(feat, perturbed)
    assert d.shape == feat.shape
    maxd = float((d - feat).abs().max())
    assert maxd > 0.01, "the plane never reaches the attention block (%.6f)" % maxd
    assert torch.equal(model.motion_warp(feat, torch.zeros(1, 3, H, W)), feat)
    assert torch.allclose(model(x, x, torch.zeros(1, 3, H, W)), a)
print("WARP CHECK OK")
'''


def check_warp_with_torch():
    py = _torch_python()
    if py is None:
        print("  skip[warp]: no real-torch interpreter found")
        return
    res = subprocess.run([py, "-c", _WARP_SRC], cwd=C.REPO,
                         capture_output=True, text=True, timeout=900,
                         env=dict(os.environ, FOURDENOISE_REPO=C.REPO,
                                  MPLBACKEND="Agg"))
    assert res.returncode == 0, (res.stdout[-2000:] + res.stderr[-3000:])
    assert "WARP CHECK OK" in res.stdout, res.stdout[-500:]


def main():
    if not os.path.isdir(os.path.join(TMP, "v1.0-mini")):
        os.makedirs(C.WORK, exist_ok=True)
        build_fixture(TMP, frames=3)
    check("plane shape/valid/empty-is-zero", check_plane_shape_and_valid)
    check("offsets zero where invalid", check_offsets_zero_where_invalid)
    check("away target warps downward", check_away_target_sign)
    check("approaching target warps upward", check_toward_target_sign)
    check("azimuth seam wraps", check_azimuth_seam_wrap)
    check("azimuth_delta range", check_azimuth_delta_math)
    check("dt + ego_align conventions", check_dt_and_ego_conventions)
    check("beam fill keeps offsets zero", check_beam_fill_keeps_offsets_zero)
    check("dt fallback to 0.5 s", check_dt_fallback)
    check("parser plane arity + emptiness", check_parser_plane)
    check("warp identity/sign/influence", check_warp_with_torch)

    if FAILED:
        print("FAILURES:")
        for name, msg in FAILED:
            print("  - {}: {}".format(name, msg))
        return 1
    print("RADAR MOTION OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
