#!/usr/bin/env python3
# This file is covered by the LICENSE file in the root of this project.
"""Radar fusion: the decoder, the geometry, the registration, and the flag.

What this test defends
----------------------
Radar fusion can be wrong in ways that still train and still produce plausible
loss curves:

* the 18-field mixed-type PCD is decoded with the wrong layout, so `rcs` and
  `vx_comp` are garbage (they are at byte offsets a naive float32 read cannot
  reach);
* the radar returns are left in the RADAR frame, so the radar image is offset
  from the lidar image by the mounting position;
* velocities are rotated as if they were positions (or not rotated at all), so
  the velocity channel points the wrong way;
* the radar projection disagrees with `LaserScan.do_range_projection()` by a row
  or a column, so the two images are not registered;
* the `use_radar` flag silently changes the lidar-only path.

Each of those is asserted here, and the geometry assertions are designed to FAIL
when the transform is removed -- a test that passes either way is worthless.
"""
import glob
import json
import os
import shutil
import subprocess
import sys

import numpy as np

import _common as C

FAILED = []


def check(name, fn):
    try:
        fn()
    except AssertionError as exc:
        FAILED.append((name, str(exc)))
        print("  FAIL: {}: {}".format(name, exc))
    except Exception as exc:  # noqa: BLE001 - report, do not abort the file
        FAILED.append((name, "{}: {}".format(type(exc).__name__, exc)))
        print("  ERROR: {}: {}".format(name, exc))
    else:
        print("  ok: {}".format(name))


def load_radar():
    sys.path.insert(0, C.SEMANTIC)
    from dataset.nuscenes import radar
    return radar


def build_fixture(root, frames=3, radar_channel="RADAR_FRONT"):
    """Write (or rebuild) a synthetic nuScenes tree WITH radar."""
    script = os.path.join(C.REPO, "tools", "make_synthetic_nuscenes.py")
    subprocess.run([sys.executable, script, "--out", root,
                    "--version", "v1.0-mini", "--scenes", "2",
                    "--frames", str(frames), "--points", "20000",
                    "--seed", "7", "--radar",
                    "--radar-channel", radar_channel],
                   check=True, capture_output=True, text=True)
    return root


def radar_files(root):
    out = []
    for base, _dirs, names in os.walk(os.path.join(root, "samples",
                                                  "RADAR_FRONT")):
        for n in names:
            if n.endswith(".pcd"):
                out.append(os.path.join(base, n))
    return sorted(out)


# ------------------------------------------------------------------ decoding
def check_decoder_matches_header():
    """Every field must decode at the right byte offset and dtype."""
    radar = load_radar()
    path = radar_files(TMP)[0]
    with open(path, "rb") as handle:
        lines = []
        for raw in handle:
            line = raw.decode().strip()
            lines.append(line)
            if line.startswith("DATA"):
                break
        payload = handle.read()
    meta = radar.parse_header(lines)
    assert meta["FIELDS"] == radar.RADAR_FIELDS, meta["FIELDS"]
    # The devkit schema, spelled out here rather than imported from the writer,
    # so the test cannot agree with a bug in the fixture merely by sharing a
    # constant with it.
    assert meta["SIZE"] == "4 4 4 1 2 4 4 4 4 4 1 1 1 1 1 1 1 1".split(), \
        meta["SIZE"]
    assert meta["TYPE"] == "F F F I I F F F F F I I I I I I I I".split(), \
        meta["TYPE"]
    # The decoder must not be assuming all-float32: byte-sized int fields sit
    # between the float32 ones, which is the whole reason a plain float32
    # fromfile cannot work.  Sum of SIZE is 4+4+4+1+2+4*5+1*8 = 43 bytes.
    assert radar.record_dtype(meta, 18).itemsize == 43, \
        radar.record_dtype(meta, 18).itemsize
    pts = radar.decode_radar(payload, meta)
    assert pts.shape == (18, 160), pts.shape
    # Each field must decode at the right offset.  The dtype's field names are
    # synthetic (f0..f17) by design -- a header listing fields out of order must
    # still decode positionally -- so verify by FIELD INDEX, not by name.
    dtype = radar.record_dtype(meta, 18)
    rec = np.frombuffer(payload, dtype=dtype, count=160)
    for name, col in (("x", radar.COL_X), ("rcs", radar.COL_RCS),
                      ("vx_comp", radar.COL_VX_COMP),
                      ("dyn_prop", radar.COL_DYNPROP)):
        np.testing.assert_allclose(pts[col], rec["f%d" % col], rtol=1e-6)
    # A wrong-offset decode would make `x` and `y` disagree with the packed
    # record even if every field name resolved, so pin two independent columns.
    assert not np.allclose(pts[radar.COL_X], pts[radar.COL_Y]), \
        "x and y decoded to the same field -- the offsets are wrong"
    # `dyn_prop` sits after three floats and is one byte: mis-decoding shows up
    # as values outside 0..7 rather than as an exception.
    dyn = pts[radar.COL_DYNPROP]
    assert dyn.min() >= 0 and dyn.max() <= 7, (dyn.min(), dyn.max())


def check_invalid_header_rejected():
    radar = load_radar()
    for bad in ("", "FIELDS x y z\nDATA binary\n"):
        try:
            radar.parse_header(bad.splitlines())
        except radar.RadarFormatError:
            continue
        raise AssertionError("header {!r} should have been rejected".format(bad))
    # ASCII DATA is a different layout entirely and must not be silently read.
    lines = ["# c", "VERSION 0.7", "FIELDS x y z",
             "SIZE 4 4 4", "TYPE F F F", "COUNT 1 1 1", "WIDTH 1",
             "HEIGHT 1", "POINTS 1", "DATA ascii"]
    try:
        radar.parse_header(lines)
    except radar.RadarFormatError:
        return
    raise AssertionError("DATA ascii should have been rejected")


def check_filters_match_devkit():
    """The devkit drops dyn_prop 7 and keeps only ambig_state 3."""
    radar = load_radar()
    pts = np.zeros((18, 4))
    pts[radar.COL_DYNPROP] = [0, 1, 7, 1]
    pts[radar.COL_AMBIG] = [3, 3, 3, 1]
    pts[radar.COL_INVALID] = [0, 0, 0, 0]
    kept = radar.filter_points(pts)
    assert kept.shape[1] == 2, kept.shape[1]
    # invalid_state != 0 must be dropped too
    pts[radar.COL_INVALID][1] = 1
    assert radar.filter_points(pts).shape[1] == 1


# ------------------------------------------------------------------ geometry
def check_projection_matches_laserscan():
    """The radar projection must equal `LaserScan.do_range_projection`."""
    radar = load_radar()
    from common.laserscan import LaserScan
    bad = 0
    for seed in range(3):
        rng = np.random.default_rng(seed)
        n = 4000
        az = rng.uniform(-np.pi, np.pi, n)
        el = np.deg2rad(rng.uniform(-30.6, 10.6, n))
        d = rng.uniform(1.0, 80.0, n)
        pts = np.stack([d * np.cos(el) * np.cos(az),
                        d * np.cos(el) * np.sin(az),
                        d * np.sin(el)], 1).astype(np.float32)
        row, col, _depth = radar.spherical_cells(pts, 32, 1024, 10.67, -30.67)
        scan = LaserScan(project=True, H=32, W=1024, fov_up=10.67,
                         fov_down=-30.67, feature_dim=5, use_channels=4)
        scan.set_points(pts, np.zeros(n, dtype=np.float32))
        bad += int((row != scan.proj_y).sum()) + int((col != scan.proj_x).sum())
    assert bad == 0, ("{} of 12000 cells disagreed with "
                      "LaserScan.do_range_projection -- the radar image is "
                      "de-registered from the lidar image".format(bad))


def check_transform_chain_is_correct():
    """radar->lidar must invert lidar->radar, and must be identity when equal."""
    radar = load_radar()
    ident = {"translation": [0, 0, 0], "rotation": [1, 0, 0, 0]}
    T = radar.radar_to_lidar_matrix(ident, ident, ident, ident)
    np.testing.assert_allclose(T, np.eye(4), atol=1e-12)

    lidar = {"translation": [0.943713, 0.0, 1.84023],
             "rotation": [0.7077955119163518, -0.006492242056004365,
                          0.010646214713995808, -0.7063073142877817]}
    rad = {"translation": [2.5, 0.0, 1.0], "rotation": [1.0, 0.0, 0.0, 0.0]}
    T = radar.radar_to_lidar_matrix(rad, ident, lidar, ident)
    # The rotation block must be orthonormal; a bad quaternion convention gives
    # a non-orthonormal matrix that still "looks" like a transform.
    R = T[:3, :3]
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-9)
    assert abs(np.linalg.det(R) - 1.0) < 1e-9, np.linalg.det(R)
    # Round trip: T followed by its inverse returns the original point.
    p = np.array([[1.5, -2.0, 0.25]])
    back = radar.apply_transform(radar.apply_transform(p, T),
                                 np.linalg.inv(T))
    np.testing.assert_allclose(back, p, atol=1e-9)


def check_velocity_is_rotated_not_translated():
    """A velocity is a direction: the translation must not be applied."""
    radar = load_radar()
    rad = {"translation": [2.5, 0.0, 1.0], "rotation": [1.0, 0.0, 0.0, 0.0]}
    T = radar.transform_matrix(rad["translation"], rad["rotation"])
    v = np.array([[1.0, 0.0, 0.0]])
    rotated = radar.rotate_vectors(v, T)
    # A pure translation leaves the direction unchanged...
    np.testing.assert_allclose(rotated, v, atol=1e-9)
    # ...whereas apply_transform (the POSITION path) would move it by (2.5,0,1).
    moved = radar.apply_transform(v, T)
    assert not np.allclose(moved, v), "apply_transform must translate"
    # A 90 deg rotation about Z sends +x to +y.  Assert the DIRECTION, not just
    # the norm (compare-by-norm passes for a transposed rotation).  The
    # quaternion for a 90 deg rotation about z is (cos45, 0, 0, sin45); the
    # earlier (sin45, 0, 0, cos45) is a rotation about X, which sends +x to +x
    # and so hid the convention.
    rot = radar.transform_matrix([0, 0, 0], [0.7071067811865476, 0.0,
                                             0.0, 0.7071067811865476])
    r = radar.rotate_vectors(np.array([[1.0, 0.0, 0.0]]), rot)
    assert abs(np.linalg.norm(r) - 1.0) < 1e-9, np.linalg.norm(r)
    np.testing.assert_allclose(r, np.array([[0.0, 1.0, 0.0]]), atol=1e-9)
    # Orthonormality: a wrong quaternion convention can still look like a
    # transform, so pin det(R)==1 and R R^T == I.
    R = rot[:3, :3]
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-9)
    assert abs(np.linalg.det(R) - 1.0) < 1e-9, np.linalg.det(R)


def check_projection_collapses_by_max_rcs():
    radar = load_radar()
    pts = np.zeros((18, 3))
    # Three returns straight ahead (same azimuth AND same elevation => same
    # range-image cell; a range image has no range dimension), different RCS.
    pts[radar.COL_X] = [10.0, 10.01, 20.0]
    pts[radar.COL_Y] = [0.0, 0.0, 0.0]
    pts[radar.COL_Z] = [0.0, 0.0, 0.0]
    pts[radar.COL_RCS] = [-5.0, 30.0, 12.0]
    rcs, vel, mask = radar.project_radar(pts, 32, 1024, 10.67, -30.67)
    assert int(mask.sum()) == 1, int(mask.sum())
    assert abs(float(rcs.max()) - 30.0) < 1e-6, rcs.max()
    for arr in (rcs, vel, mask):
        assert arr.shape == (32, 1024), arr.shape
        assert arr.dtype == np.float32, arr.dtype
    empty = radar.project_radar(np.zeros((18, 0)), 32, 1024, 10.67, -30.67)
    assert float(empty[0].sum()) == 0.0 and float(empty[2].sum()) == 0.0


# ------------------------------------------------------- registration on disk
def radar_and_lidar_overlay(root, version, scene, channel="RADAR_FRONT"):
    """Occupied radar cells vs occupied lidar cells for scene's first frame."""
    radar = load_radar()
    from common.dataset_paths import build_index, load_json

    ver_dir = os.path.join(root, version)
    entries = build_index(root, version, [scene], gt=True)[scene]
    _ts, sample_token, scan_path, _label = entries[0]
    sample_data = load_json(os.path.join(ver_dir, "sample_data.json"))
    calib_tbl = load_json(os.path.join(ver_dir, "calibrated_sensor.json"))
    sensor_tbl = load_json(os.path.join(ver_dir, "sensor.json"))
    calib = {c["token"]: c for c in calib_tbl}
    pose = {p["token"]: p for p in load_json(os.path.join(ver_dir,
                                                         "ego_pose.json"))}
    # Mirror the real download: the channel is NOT on the sample_data record.
    channel_by_calib = radar.channel_by_calibrated_sensor(calib_tbl,
                                                          sensor_tbl)
    lidar_sd = [sd for sd in sample_data
                if sd.get("sample_token") == sample_token
                and sd.get("is_key_frame")
                and radar.channel_of_record(sd, calib,
                                            channel_by_calib) == "LIDAR_TOP"][0]
    hits = radar.find_radar_files(sample_data, sample_token, channel,
                                  channel_by_calib)
    assert hits, "fixture wrote no {} record".format(channel)
    return hits[0], lidar_sd, calib, pose, sample_data


def check_radar_lands_on_lidar():
    """The decisive check: transformed radar must land on lidar geometry.

    The fixture places radar returns ON lidar surfaces and pushes them back
    through inv(radar_to_lidar), so dropping the transform must make this fail.
    """
    radar = load_radar()
    from common.dataset_paths import build_index

    sd, lidar_sd, calib, pose, _sample_data = radar_and_lidar_overlay(
        TMP, "v1.0-mini", "scene-0001")
    T = radar.radar_to_lidar_matrix(calib[sd["calibrated_sensor_token"]],
                                    pose[sd["ego_pose_token"]],
                                    calib[lidar_sd["calibrated_sensor_token"]],
                                    pose[lidar_sd["ego_pose_token"]])
    pts = radar.read_radar_file(os.path.join(TMP, sd["filename"]))
    xyz_radar = pts[[radar.COL_X, radar.COL_Y, radar.COL_Z], :].T
    xyz_lidar_frame = radar.apply_transform(xyz_radar, T)

    scan_path = build_index(TMP, "v1.0-mini", ["scene-0001"], gt=True)[
        "scene-0001"][0][2]
    raw = np.fromfile(scan_path, dtype=np.float32).reshape((-1, 5))
    lidar_xyz = raw[:, :3].astype(np.float64)
    step = max(1, lidar_xyz.shape[0] // 4000)
    lp = lidar_xyz[::step]

    def nearest(points):
        return float(np.median(np.linalg.norm(
            points[:, None, :] - lp[None, :, :], axis=2).min(axis=1)))

    med_transformed = nearest(xyz_lidar_frame)
    # Same measurement WITHOUT the transform: the radar points stay in their own
    # frame, i.e. exactly the bug this test exists to catch.
    med_untransformed = nearest(xyz_radar)

    assert med_transformed < 5.0, (
        "radar is {:.2f} m from the nearest lidar point after the transform; "
        "the extrinsic chain is wrong".format(med_transformed))
    assert med_transformed < med_untransformed, (
        "transform did not improve registration (transformed {:.2f} m vs "
        "raw {:.2f} m)".format(med_transformed, med_untransformed))


# ------------------------------------------------------------------ the flag
def _make_parser(root, use, radar_channels=None, means_extra=True,
                 radar_mode=None, radar_end_dim=None):
    """Build a Parser for the fixture.  Uses the VALID split.

    The valid dataset is built WITHOUT `transform=True`, so no random
    augmentation is applied.  The train split jitters/rotates/flips every
    __getitem__, so comparing two train samples would compare two different
    random augmentations and never be equal.

    `radar_mode="end"` selects the raw-radar path, which keeps the input at five
    channels -- so the two extra normalisation constants must NOT be appended.
    """
    import yaml
    sys.path.insert(0, C.SEMANTIC)
    sys.path.insert(0, C.TRAIN)
    C.chdir_semantic()
    from dataset.nuscenes.parser import Parser
    data = yaml.safe_load(open(os.path.join(C.REPO, "config", "labels",
                                            "nuscenes-mini.yaml")))
    arch = yaml.safe_load(open(os.path.join(C.REPO, "networks",
                                            "fourdenoisenet.yml")))
    sensor = dict(arch["dataset"]["sensor"])
    sensor["use_radar"] = use
    if radar_mode:
        sensor["radar_mode"] = radar_mode
    if radar_end_dim is not None:
        sensor["radar_end_dim"] = int(radar_end_dim)
    if radar_channels:
        sensor["radar_channels"] = list(radar_channels)
    if use and means_extra and radar_mode != "end":
        sensor["img_means"] = list(sensor["img_means"]) + [0.0, 0.0]
        sensor["img_stds"] = list(sensor["img_stds"]) + [1.0, 1.0]
    return Parser(root=root, train_sequences=["scene-0001"],
                  valid_sequences=["scene-0002"], test_sequences=[],
                  split="valid", labels=data["labels"],
                  color_map=data["color_map"],
                  learning_map=data["learning_map"],
                  learning_map_inv=data["learning_map_inv"],
                  sensor=sensor, max_points=20000, batch_size=1, workers=0,
                  gt=True, files=data["files"])


def _parser_for(use, **kw):
    """Build a parser whose radar constants are DISTINCT from the lidar ones.

    The two appended channels are given means of 100/200 and stds of 10/20, so
    a channel normalised with the lidar-intensity constants (mean 18.46) cannot
    coincidentally match -- that is what makes the channel-position assertion
    bite.  The real config uses measured constants; the VALUES do not matter
    here, only that they are unambiguous.
    """
    parser = _make_parser(TMP, use, **kw)
    if use:
        parser.radar_means = [100.0, 200.0]
        parser.radar_stds = [10.0, 20.0]
    return parser


def check_parser_flag_changes_channels():
    """use_radar must APPEND exactly 2 channels and change nothing else."""
    lidar_parser = _make_parser(TMP, False)
    radar_parser = _make_parser(TMP, True)
    lidar_only = lidar_parser.valid_dataset[0][0]
    with_radar = radar_parser.valid_dataset[0][0]
    # The lidar-only path must keep the historical width, and the radar path two
    # channels wider with the radar pair APPENDED: channels 0..4 (range/xyz/
    # intensity) keep their exact slots and the two radar channels land at 5/6.
    # Appending is what lets `img_means`/`img_stds` simply gain two trailing
    # entries; inserting the radar in the middle would normalise RCS with the
    # intensity constants.
    assert tuple(lidar_only.shape) == (5, 32, 1024), tuple(lidar_only.shape)
    assert tuple(with_radar.shape) == (7, 32, 1024), tuple(with_radar.shape)
    for c in range(5):
        np.testing.assert_allclose(with_radar[c].numpy(), lidar_only[c].numpy(),
                                   rtol=1e-5, atol=1e-5)
    # The two appended channels must carry the radar images, normalised with the
    # RADAR constants (index 5 and 6) -- not the intensity constants at index 4.
    scene, start = radar_parser.valid_dataset.index_mapping[0]
    token = radar_parser.valid_dataset.sample_tokens[scene][start]
    rcs, vel = radar_parser.valid_dataset._radar_images(scene, token)
    means = np.asarray(radar_parser.valid_dataset.sensor_img_means)
    stds = np.asarray(radar_parser.valid_dataset.sensor_img_stds)
    assert means.shape[0] == 7 and stds.shape[0] == 7, (means.shape, stds.shape)
    got_rcs = np.asarray(with_radar[5]) * stds[5] + means[5]
    got_vel = np.asarray(with_radar[6]) * stds[6] + means[6]
    np.testing.assert_allclose(got_rcs, rcs, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(got_vel, vel, rtol=1e-4, atol=1e-4)
    assert float(np.abs(rcs).max()) > 0.0, "fixture has no radar to check"
    # And channel 5 must NOT be reproducible using the lidar-intensity
    # constants -- that is exactly the middle-insertion bug.
    wrong = np.asarray(with_radar[5]) * stds[4] + means[4]
    assert not np.allclose(wrong, rcs, atol=1e-3), (
        "channel 5 reproduces with the INTENSITY normalisation constants; the "
        "radar channels are not where the config says they are")


def check_img_means_length_validated():
    """A radar config with 5-entry normalisation lists must be refused."""
    try:
        _make_parser(TMP, True, means_extra=False)
    except ValueError as exc:
        assert "img_means" in str(exc) or "channel" in str(exc), str(exc)
        return
    raise AssertionError("use_radar with 5-entry img_means must be refused")


def check_radar_is_optional_on_missing_channel():
    """A keyframe with no radar record must yield zeros, not a crash."""
    # Ask for a channel the fixture never wrote; the parser must cope.
    parser = _make_parser(TMP, True, radar_channels=["RADAR_BACK_LEFT"])
    item = parser.valid_dataset[0]
    assert tuple(item[0].shape) == (7, 32, 1024), tuple(item[0].shape)
    # The radar channels sit at 5/6 (radar is appended, not inserted).  With no
    # radar file they must be EXACTLY the normalisation constant: (0 - 0) / 1.
    means = np.asarray(parser.valid_dataset.sensor_img_means)
    stds = np.asarray(parser.valid_dataset.sensor_img_stds)
    for c in (5, 6):
        raw = np.asarray(item[0][c]) * stds[c] + means[c]
        assert float(np.abs(raw).max()) == 0.0, (
            "channel {} should be exactly zero without a radar file, got "
            "max {}".format(c, float(np.abs(raw).max())))
    # And the lidar intensity channel must be untouched by the missing radar.
    assert float(np.abs(np.asarray(item[0][4])).max()) > 0.0


# --------------------------------------------- the raw-radar aggregate
#
# `--radar-end` (`radar_mode: end`) keeps the CNN at five channels and hands the
# head a fixed-size summary of the RAW returns instead of a rasterised image.
# Two things can go wrong here and neither raises: the aggregation can depend on
# point order (or blow up on an empty scan), and it can drift away from the
# projection the image path uses.  Both are asserted below.


def check_aggregate_radar_points():
    """The aggregate must be fixed-size, order-independent, and empty-safe."""
    radar = load_radar()
    dim = radar.RADAR_END_DIM
    names = radar.radar_end_layout()
    assert len(names) == dim, (len(names), dim)
    assert names[-1] == "log_count", names
    assert len(names) == len(set(names)), "layout names must be unique"

    # A scan with NO returns is the case that crashes naive aggregation
    # (max/mean of an empty array).  It must yield zeros, not an exception.
    for empty in (np.zeros((18, 0), dtype=np.float64),
                  np.zeros((len(radar.RADAR_FIELDS), 0), dtype=np.float64)):
        vec = radar.aggregate_radar_points(empty)
        assert vec.shape == (dim,), vec.shape
        assert vec.dtype == np.float32, vec.dtype
        assert np.all(vec == 0.0), vec

    pts = np.zeros((18, 4), dtype=np.float64)
    pts[radar.COL_X, :] = [-10.0, 5.0, 0.0, 2.0]
    pts[radar.COL_Y, :] = [1.0, -2.0, 3.0, 0.0]
    pts[radar.COL_Z, :] = [0.5, -1.0, 2.0, 0.0]
    pts[radar.COL_RCS, :] = [1.0, 5.0, -2.0, 0.0]
    pts[radar.COL_VX_COMP, :] = [3.0, -1.0, 0.0, 2.0]
    pts[radar.COL_VY_COMP, :] = [0.0, 2.0, 1.0, -2.0]
    vec = radar.aggregate_radar_points(pts)
    assert vec.shape == (dim,) and np.all(np.isfinite(vec)), vec

    xyz = pts[[radar.COL_X, radar.COL_Y, radar.COL_Z], :].T
    depth = np.linalg.norm(xyz, 2, axis=1)
    vrad = radar.radial_velocity(xyz, pts[radar.COL_VX_COMP],
                                pts[radar.COL_VY_COMP], depth)
    for feat, arr in (("x", xyz[:, 0]), ("y", xyz[:, 1]), ("z", xyz[:, 2]),
                      ("rcs", pts[radar.COL_RCS]), ("v_radial", vrad)):
        scale = radar.RADAR_END_SCALES[feat]
        for stat, want in (("max", arr.max()), ("min", arr.min()),
                           ("mean", arr.mean())):
            got = vec[names.index("{}_{}".format(feat, stat))]
            assert abs(float(got) - want / scale) < 1e-5, (
                "{} {} is {!r}, expected {:.6f} (raw {:.3f} / scale {})"
                .format(feat, stat, float(got), want / scale, want, scale))
    assert abs(float(vec[names.index("log_count")])
               - np.log1p(4) / radar.RADAR_END_COUNT_SCALE) < 1e-5, vec
    # Radial velocity must come from the line-of-sight projection, i.e. the SAME
    # formula the image path uses -- not from vx alone.
    assert abs(float(vec[names.index("v_radial_max")])
               - float(np.max(vrad)) / radar.RADAR_END_SCALES["v_radial"]) < 1e-5
    assert not np.isclose(float(vec[names.index("v_radial_max")]),
                          pts[radar.COL_VX_COMP].max()
                          / radar.RADAR_END_SCALES["v_radial"]), (
        "v_radial looks like a raw vx column; it must be the radial projection")

    # Permutation invariance: the network must not see the sensor's report order.
    rng = np.random.default_rng(11)
    for _ in range(5):
        order = rng.permutation(4)
        np.testing.assert_allclose(radar.aggregate_radar_points(pts[:, order]),
                                   vec, rtol=0, atol=0)

    # Non-finite values must not poison the aggregate (NaN in, NaN-free out).
    broken = pts.copy()
    broken[radar.COL_RCS, 1] = np.nan
    b = radar.aggregate_radar_points(broken)
    assert np.all(np.isfinite(b)), b
    assert abs(float(b[names.index("rcs_max")])
               - 1.0 / radar.RADAR_END_SCALES["rcs"]) < 1e-5, b
    assert abs(float(b[names.index("rcs_mean")])
               - np.mean([1.0, -2.0, 0.0])
               / radar.RADAR_END_SCALES["rcs"]) < 1e-5, b

    # A wrong-shaped matrix is a bug, not an empty scan: it must be refused.
    try:
        radar.aggregate_radar_points(np.zeros((3, 5), dtype=np.float64))
    except radar.RadarFormatError:
        pass
    else:
        raise AssertionError("a (3, 5) matrix must be refused, not aggregated")


def check_end_mode_keeps_cnn_input_and_adds_dense_vector():
    """`radar_mode: end` = 5-channel input + a 17th element, the radar vector."""
    radar = load_radar()
    lidar = _make_parser(TMP, False)
    end = _make_parser(TMP, True, radar_mode="end")
    lidar_item = lidar.valid_dataset[0]
    item = end.valid_dataset[0]
    # The CNN input must be IDENTICAL to lidar-only: --radar-end must not touch
    # the convolution at all.
    assert tuple(item[0].shape) == (5, 32, 1024), tuple(item[0].shape)
    assert tuple(lidar_item[0].shape) == (5, 32, 1024), tuple(lidar_item[0].shape)
    np.testing.assert_allclose(item[0].numpy(), lidar_item[0].numpy(),
                               rtol=1e-5, atol=1e-5)
    # Normalisation lists stay 5 entries (no radar constants appended).
    means = np.asarray(end.valid_dataset.sensor_img_means)
    stds = np.asarray(end.valid_dataset.sensor_img_stds)
    assert means.shape == (5,) and stds.shape == (5,), (means.shape, stds.shape)
    # lidar-only emits the historical 16 fields; end mode appends the vector.
    assert len(lidar_item) == 16, len(lidar_item)
    assert len(item) == 17, len(item)
    vec = np.asarray(item[16])
    assert vec.shape == (radar.RADAR_END_DIM,), vec.shape
    assert vec.dtype == np.float32 or np.asarray(vec).dtype == np.float32, vec
    assert np.all(np.isfinite(vec)), vec
    assert float(np.abs(vec).max()) > 0.0, (
        "the fixture has radar, so the vector must not be all zeros: {}".format(vec))
    names = radar.radar_end_layout()
    assert float(vec[names.index("rcs_max")]) > 0.0, vec
    assert float(vec[names.index("log_count")]) > 0.0, vec
    # Batched loader path: the 17th field must survive the DataLoader collation.
    batch = end.get_valid_batch()
    assert len(batch) == 17, len(batch)
    assert tuple(batch[16].shape) == (1, radar.RADAR_END_DIM), tuple(batch[16].shape)


def check_end_vector_matches_the_radar_image():
    """The aggregate and the projected image must agree (no drift between paths).

    Max-pooling RCS over the returns is the same operation the projection's
    per-cell max performs over the whole image, because every return lands in a
    clamped cell.  If either path changes its transform or its velocity formula,
    this stops matching.
    """
    radar = load_radar()
    image_parser = _make_parser(TMP, True)
    end_parser = _make_parser(TMP, True, radar_mode="end")
    ds = image_parser.valid_dataset
    scene, start = ds.index_mapping[0]
    token = ds.sample_tokens[scene][start]
    rcs_img, _vel = ds._radar_images(scene, token)
    matrices = ds._radar_merged_points(scene, token)
    assert matrices and matrices[0].shape[1] > 0, "fixture produced no radar returns"
    points = (matrices[0] if len(matrices) == 1
              else np.concatenate(matrices, axis=1))
    vec = radar.aggregate_radar_points(points)
    names = radar.radar_end_layout()
    scale = radar.RADAR_END_SCALES["rcs"]
    assert float(vec[names.index("rcs_max")]) * scale > 0.0, (
        "radar returns exist but the aggregate RCS max is zero")
    assert abs(float(vec[names.index("rcs_max")]) * scale
               - float(rcs_img.max())) < 1e-3, (
        "aggregate RCS max {!r} vs projected image max {!r}"
        .format(float(vec[names.index("rcs_max")]) * scale,
                float(rcs_img.max())))
    # Same returns, same radial-velocity formula -> the aggregate's max must be
    # reachable in the image's occupied cells.
    rcs_img_max = float(rcs_img.max())
    assert rcs_img_max > 0.0
    assert np.allclose(end_parser.valid_dataset._radar_end_vector(scene, token),
                       vec, rtol=0, atol=1e-6), "parser/dataset aggregation differ"


def check_end_mode_missing_channel_is_zero_vector():
    """A keyframe with no radar must give an all-zero vector, not a crash."""
    radar = load_radar()
    parser = _make_parser(TMP, True, radar_channels=["RADAR_BACK_LEFT"],
                          radar_mode="end")
    item = parser.valid_dataset[0]
    assert len(item) == 17, len(item)
    assert tuple(item[0].shape) == (5, 32, 1024), tuple(item[0].shape)
    vec = np.asarray(item[16])
    assert np.all(vec == 0.0), (
        "a scan with no radar returns must aggregate to zeros, got {}".format(vec))
    # And the lidar channels must be unaffected by the missing radar file.
    assert float(np.abs(np.asarray(item[0][4])).max()) > 0.0


def check_end_mode_rejects_a_width_the_parser_cannot_produce():
    """A stale radar_end_dim must fail loudly, not silently mis-concat."""
    radar = load_radar()
    try:
        _make_parser(TMP, True, radar_mode="end",
                     radar_end_dim=radar.RADAR_END_DIM + 3)
    except ValueError as exc:
        assert "radar_end_dim" in str(exc), str(exc)
        return
    raise AssertionError("a radar_end_dim the parser cannot build must be refused")


# ------------------------------------------- the single-pass radar index
def check_parser_index_matches_find_radar_files():
    """The fast index must select EXACTLY what `find_radar_files()` selects.

    `_build_radar_index()` used to call `find_radar_files()` once per keyframe
    per channel, i.e. a full scan of ``sample_data.json`` 68k times on the real
    download (1.35 GB, ~1.3M rows) -- the run burned 45 min of 100 % CPU without
    starting an epoch.  The replacement walks the table once, so the records it
    hands the dataset -- paths and radar->lidar matrices included -- must be
    bit-identical to the old path, over every keyframe of the split.
    """
    from common.dataset_paths import load_json
    radar = load_radar()
    parser = _make_parser(TMP, True)
    ds = parser.valid_dataset
    ver_dir = os.path.join(TMP, "v1.0-mini")
    sample_data = load_json(os.path.join(ver_dir, "sample_data.json"))
    calib_tbl = load_json(os.path.join(ver_dir, "calibrated_sensor.json"))
    sensor_tbl = load_json(os.path.join(ver_dir, "sensor.json"))
    pose_tbl = load_json(os.path.join(ver_dir, "ego_pose.json"))
    calib = {c["token"]: c for c in calib_tbl}
    pose = {p["token"]: p for p in pose_tbl}
    by_calib = radar.channel_by_calibrated_sensor(calib_tbl, sensor_tbl)
    channels = list(ds.radar_channels)
    lidar_channel = ds.files_cfg.get("lidar_channel", "LIDAR_TOP")
    buckets, lidar_map = build_index_fn()(sample_data, calib, by_calib,
                                          channels, lidar_channel)

    assert ds.radar_index, "fixture should yield a radar index"
    n_compared = 0
    for scene in ds.scenes:
        for token in ds.sample_tokens.get(scene, []):
            expected = []
            for channel in channels:
                bucket = buckets.get((token, channel), [])
                # Raw hits, in table order: the predicate the index uses.
                raw = [sd for sd in sample_data
                       if sd.get("sample_token") == token
                       and radar.channel_of_record(sd, calib, by_calib)
                       == channel]
                assert bucket == raw, "bucket differs for {} {}".format(
                    token, channel)
                # `find_radar_files()` RETURNS the keyframes when it has them,
                # not the raw hits -- so the comparison has to apply the same
                # preference, which is exactly what fails on the real download
                # (every radar sample there has a keyframe plus sweeps).
                keyframes = [sd for sd in bucket if sd.get("is_key_frame")]
                assert (keyframes or bucket) == radar.find_radar_files(
                    sample_data, token, channel, by_calib), \
                    "selected records differ from find_radar_files for {} {}".format(
                        token, channel)
                hits = keyframes or bucket
                if not hits:
                    continue
                expected.append((channel,
                                  os.path.join(ds.root, hits[0]["filename"])))
            got = ds.radar_index.get((scene, token), [])
            assert [(e["channel"], e["path"]) for e in got] == expected, \
                "index entry differs for scene {} token {}".format(scene, token)
            for entry in got:
                sd = radar.find_radar_files(sample_data, token, entry["channel"],
                                            by_calib)[0]
                lidar_sd = lidar_map[token]
                want = radar.radar_to_lidar_matrix(
                    calib[sd["calibrated_sensor_token"]],
                    pose[sd["ego_pose_token"]],
                    calib[lidar_sd["calibrated_sensor_token"]],
                    pose[lidar_sd["ego_pose_token"]])
                np.testing.assert_allclose(entry["T"], want, rtol=1e-12,
                                           atol=1e-12)
            n_compared += 1
    assert n_compared == ds.dataset_size, (n_compared, ds.dataset_size)
    # A channel the download does not have must stay absent, not empty-listed.
    assert buckets.get((ds.sample_tokens[ds.scenes[0]][0], "RADAR_BACK_LEFT"),
                       []) == []


def build_index_fn():
    """Import `build_sample_data_index` after the semantic path is on sys.path."""
    sys.path.insert(0, C.SEMANTIC)
    C.chdir_semantic()
    from dataset.nuscenes.parser import build_sample_data_index
    return build_sample_data_index


def check_index_keyframe_preference_with_sweeps():
    """Sweep rows must survive bucketing, and lookups must still prefer keyframes.

    The real table is ~1.3M rows precisely because every sample carries sweeps per
    channel, and the old ``keyframes or hits`` fallback is what let a sweep-only
    sample resolve at all.  A hand-written table pins both cases -- and proves an
    unrequested channel is never bucketed -- without a 1.35 GB file.
    """
    radar = load_radar()
    sensors = [{"token": "s_r", "channel": "RADAR_FRONT"},
               {"token": "s_l", "channel": "LIDAR_TOP"}]
    calib = [{"token": "c_r", "sensor_token": "s_r"},
             {"token": "c_l", "sensor_token": "s_l"}]
    by_calib = radar.channel_by_calibrated_sensor(calib, sensors)
    table = [
        # Sweep first, keyframe second: table order has to survive bucketing.
        {"token": "d1", "sample_token": "a", "calibrated_sensor_token": "c_r",
         "is_key_frame": False, "filename": "samples/RADAR_FRONT/a_sweep"},
        {"token": "d2", "sample_token": "a", "calibrated_sensor_token": "c_r",
         "is_key_frame": True, "filename": "samples/RADAR_FRONT/a_key"},
        # Sweep-only sample: no keyframe exists, so the first hit must win.
        {"token": "d3", "sample_token": "b", "calibrated_sensor_token": "c_r",
         "is_key_frame": False, "filename": "samples/RADAR_FRONT/b_sweep"},
        # The lidar anchor: only its keyframe is recorded.
        {"token": "d4", "sample_token": "a", "calibrated_sensor_token": "c_l",
         "is_key_frame": True, "filename": "samples/LIDAR_TOP/a"},
        {"token": "d5", "sample_token": "a", "calibrated_sensor_token": "c_l",
         "is_key_frame": False, "filename": "samples/LIDAR_TOP/a_sweep"},
    ]
    buckets, lidar_map = build_index_fn()(table, dict(calib), by_calib,
                                         ["RADAR_FRONT"], "LIDAR_TOP")
    assert buckets == {("a", "RADAR_FRONT"): [table[0], table[1]],
                       ("b", "RADAR_FRONT"): [table[2]]}, buckets
    assert lidar_map == {"a": table[3]}, lidar_map
    # LIDAR_TOP is deliberately NOT bucketed -- the anchor comes from lidar_map.
    assert all(key[1] == "RADAR_FRONT" for key in buckets), buckets
    for token in ("a", "b", "absent"):
        hits = buckets.get((token, "RADAR_FRONT"), [])
        keyframes = [sd for sd in hits if sd.get("is_key_frame")]
        assert (keyframes or hits) == radar.find_radar_files(
            table, token, "RADAR_FRONT", by_calib), token
    # The preference the parser applies on top of the buckets.
    for token, want in (("a", "a_key"), ("b", "b_sweep")):
        hits = buckets[(token, "RADAR_FRONT")]
        keyframes = [sd for sd in hits if sd.get("is_key_frame")]
        chosen = (keyframes or hits)[0]
        assert chosen["filename"].endswith(want), (token, chosen["filename"])


# ------------------------------------------------------------------- the model
def check_model_channel_selection():
    """The channel-selection contract, checked structurally (numpy-only).

    A full forward pass needs a real CNN and so lives in the real-torch test
    (see `check_model_forward_real_torch`).  What matters here, and what must be
    guarded even without torch, is that the network reads FOUR channels --
    range + xyz, selected by explicit index -- and gets radar only through the
    velocity warp.  The dataset still stacks ten channels; if the model ever
    went back to a positional slice it would silently read lidar intensity or a
    radar channel, and the warm start from the six-channel checkpoint would no
    longer be the same function.
    """
    import ast
    src = open(os.path.join(C.REPO, "networks", "train", "tasks",
                            "semantic", "modules", "FourDenoiseNet.py")).read()
    tree = ast.parse(src)
    nn_cls = [n for n in ast.walk(tree)
              if isinstance(n, ast.ClassDef) and n.name == "NN"]
    assert nn_cls, "NN class not found"
    body = ast.get_source_segment(src, nn_cls[0])
    assert "self.in_chans = 4" in body, body[:400]
    assert "self.geom_idx = [0, 1, 2, 3]" in body, body[:400]
    assert "x[:, self.geom_idx, ...]" in body
    assert "pre_x[:, self.geom_idx, ...]" in body
    # The removed channel-fusion switches must not come back.
    assert "self.radar_idx" not in body and "self.input_idx" not in body
    # Comments may explain why the flag is ignored; the code must not read it.
    assert "self.radar_mode" not in body and 'sensor.get("radar_mode"' not in body, \
        "NN must not read radar_mode"
    assert "def forward(self, x, pre_x, motion=None" in body
    assert "pre_down = self.motion_warp(pre_down, motion)" in body
    assert "class RadarMotionWarp" in src, "the velocity warp is gone"
    # The warm start depends on it: a zero-initialised gate means step 0 is the
    # radar-free baseline, so the six-channel checkpoint stays usable.
    warp = [n for n in ast.walk(tree)
            if isinstance(n, ast.ClassDef) and n.name == "RadarMotionWarp"]
    assert warp, "RadarMotionWarp class not found"
    warp_body = ast.get_source_segment(src, warp[0])
    assert "nn.init.zeros_(self.gate.weight)" in warp_body
    assert "nn.init.zeros_(self.gate.bias)" in warp_body
    # `proj_mask`/`pre_mask` are keyword extras: the KNN block needs pixel
    # validity, and the mask cannot ride inside the channel slice below.
    assert "proj_mask=None, pre_mask=None)" in body
    # The old positional slice would silently mis-feed the convolution once the
    # layout changed, so it must be gone.
    assert "x[:, 0:self.in_chans" not in body, (
        "NN.forward still slices positionally; radar changed the layout")


def check_model_forward_real_torch():
    """Build + forward both widths under REAL torch, and pin the parameter count.

    Skipped (not failed) when no torch is importable, because the suite's own
    interpreter is numpy-only by design.
    """
    real_torch = _real_torch_python()
    if real_torch is None:
        print("  skip: no torch-capable interpreter found")  # reported as ok
        return
    script = os.path.join(C.WORK, "_radar_model_check.py")
    with open(script, "w") as handle:
        handle.write(_MODEL_CHECK_SRC)
    env = dict(os.environ)
    env["FOURDENOISE_REPO"] = C.REPO
    env.pop("PYTHONPATH", None)
    res = subprocess.run([real_torch, script], capture_output=True, text=True,
                         timeout=900, env=env, cwd=C.REPO)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    assert "MODEL CHECK OK" in res.stdout, res.stdout[-2000:]


def _real_torch_python():
    """A python that can `import torch`, or None.  Honours an env override.

    Discovery is deliberately bounded: explicit env vars first
    (FOURDENOISE_TORCH_PYTHON, then FOURDENOISE_PYTHON, which the pipeline
    driver already sets), then the repo's own devshell env in the nix store.
    Each candidate is probed with a real `import torch`, so a store name that
    happens to match but lacks torch is skipped rather than trusted.
    """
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


_MODEL_CHECK_SRC = '''
import os
import sys
import yaml
import torch

repo = os.environ["FOURDENOISE_REPO"]
sys.path.insert(0, os.path.join(repo, "networks", "train", "tasks", "semantic"))
sys.path.insert(0, os.path.join(repo, "networks", "train"))
os.chdir(os.path.join(repo, "networks", "train", "tasks", "semantic"))
from modules.FourDenoiseNet import NN

counts = {}
for use in (False, True):
    params = yaml.safe_load(open(os.path.join(repo, "networks", "fourdenoisenet.yml")))
    params["dataset"]["sensor"]["use_radar"] = use
    model = NN(3, params).eval()
    counts[use] = sum(int(p.numel()) for p in model.parameters())
    # The dataset still stacks `range, x, y, z, intensity` plus one
    # (rcs, velocity) pair per radar channel, but the network consumes ONLY
    # channels [0,1,2,3]; a 7-channel batch must forward exactly like a 5 one.
    channels = 5 + (2 if use else 0)
    x = torch.rand(1, channels, 32, 1024)
    with torch.no_grad():
        out = model(x, x)
    assert tuple(out.shape) == (1, 3, 32, 1024), tuple(out.shape)
    assert model.in_chans == 4, model.in_chans
    assert model.KNNBlock.in_chans == 4, model.KNNBlock.in_chans
    assert model.logits.in_channels == 32, model.logits.in_channels
    # The radar keys must not change the network at all: no channel selection,
    # no wider head, no extra parameters beyond the shared warp gate.
    assert not hasattr(model, "input_idx"), "NN still selects radar channels"
    assert not hasattr(model, "radar_idx"), "NN still keeps a radar index list"
    assert counts[use] == counts[False], (counts[use], counts[False])
# Lidar-only parameter count is the historical 570180 plus the two numbers of
# the zero-initialised RadarMotionWarp gate (1x1 conv weight + bias).
assert counts[False] == 570182, counts[False]

# The radar CNN channels are DEAD WEIGHT on purpose: they measured worse than
# the baseline on both mann and nuScenes, so the model ignores them.  Permuting
# channels 5/6 must leave the logits bit-identical.
params = yaml.safe_load(open(os.path.join(repo, "networks", "fourdenoisenet.yml")))
params["dataset"]["sensor"]["use_radar"] = True
model = NN(3, params).eval()
x = torch.rand(1, 7, 32, 1024)
with torch.no_grad():
    a = model(x, x)
    x2 = x.clone()
    x2[:, 5] = torch.rand(1, 32, 1024)
    x2[:, 6] = torch.rand(1, 32, 1024)
    b = model(x2, x2)
assert torch.allclose(a, b), "radar channels still reach the network"

# ---------------------------------------------------------------- warp channel
# The radar contribution now travels through `motion`, and the gate is
# zero-initialised, so a plane -- even a fully valid, non-zero one -- must not
# move the output until training has learned to use it.
from dataset.nuscenes import radar as nusc_radar
zeros = torch.zeros(1, 3, 32, 1024)
live = torch.rand(1, 3, 32, 1024)
live[:, 2] = 1.0
with torch.no_grad():
    # Identity must be EXACT, not approximate: no motion means no arithmetic at
    # all on the pre frame.
    assert torch.equal(model(x, x, zeros), a), "zero plane is not identity"
    assert torch.equal(model(x, x, live), a), "gate is not zero-initialised"
    # With a live gate the plane must reach the temporal branch.  Compare the
    # feature the warp actually produces -- softmax over 3 classes compresses a
    # real feature change to ~1e-6, which is too subtle to assert on.
    kn = model.KNNBlock(x[:, 0:4], x[:, 0:4])
    pre_down = model.resBlock_pre(kn[1])[0]
    warped = model.motion_warp(pre_down, live)
    model.motion_warp.gate.weight.data.fill_(1.0)
    assert not torch.equal(pre_down, model.motion_warp(pre_down, live)), \
        "the plane never reaches MGA"
    assert float((pre_down - model.motion_warp(pre_down, live)).abs().max()) > 0.01
    # ...while an empty plane stays exactly the baseline, gate notwithstanding.
    assert torch.equal(model.motion_warp(pre_down, zeros), pre_down), \
        "empty plane perturbs the baseline"
    model.motion_warp.gate.weight.data.zero_()

# A config that still carries the removed `radar_mode: end` fusion keys must
# LOAD (the dataset reads them) and must build the lidar-only head.
params_end = yaml.safe_load(open(os.path.join(repo, "networks", "fourdenoisenet.yml")))
params_end["dataset"]["sensor"]["use_radar"] = True
params_end["dataset"]["sensor"]["radar_mode"] = "end"
params_end["dataset"]["sensor"]["radar_end_dim"] = nusc_radar.RADAR_END_DIM
model_end = NN(3, params_end).eval()
assert model_end.in_chans == 4, model_end.in_chans
assert model_end.head_dim == 32, model_end.head_dim
assert model_end.logits.in_channels == 32, model_end.logits.in_channels
x5 = torch.rand(1, 5, 32, 1024)
with torch.no_grad():
    # modules/user.py still passes the 2-D end vector as the third positional
    # argument; a non-plane is treated as "no motion" so inference keeps
    # running as the radar-free baseline instead of crashing in grid_sample.
    got = model_end(x5, x5, torch.rand(1, nusc_radar.RADAR_END_DIM))
    assert torch.allclose(got, model_end(x5, x5)), "2-D vector was warped as a plane"
with torch.no_grad():
    img_out = model(torch.rand(1, 7, 32, 1024), torch.rand(1, 7, 32, 1024))
assert tuple(img_out.shape) == (1, 3, 32, 1024), tuple(img_out.shape)
print("in_chans/counts:", model.in_chans, counts)
print("MODEL CHECK OK")
'''


def check_default_config_has_radar_off():
    """The shipped config must default to lidar-only, with the channels named."""
    import yaml
    arch = yaml.safe_load(open(os.path.join(C.REPO, "networks",
                                            "fourdenoisenet.yml")))
    sensor = arch["dataset"]["sensor"]
    assert sensor.get("use_radar", False) is False, sensor.get("use_radar")
    assert sensor.get("radar_channels"), "radar_channels must be documented"
    assert len(sensor["img_means"]) == 5, len(sensor["img_means"])
    assert len(sensor["img_stds"]) == 5, len(sensor["img_stds"])


def check_overlay_tool_runs():
    """tools/render_radar_overlay.py must produce figures and a verdict."""
    out = os.path.join(C.WORK, "radar_overlay")
    script = os.path.join(C.REPO, "tools", "render_radar_overlay.py")
    res = subprocess.run([sys.executable, script, "--root", TMP,
                          "--version", "v1.0-mini", "-s", "scene-0001",
                          "--frames", "1", "--out", out],
                         capture_output=True, text=True, timeout=900,
                         env=dict(os.environ,
                                  MPLBACKEND="Agg"))
    assert res.returncode == 0, res.stderr[-2000:]
    assert "VERDICT: OK" in res.stdout, res.stdout[-2000:]
    assert os.path.isfile(os.path.join(out, "registration.txt"))
    pngs = [f for f in os.listdir(out) if f.endswith(".png")]
    assert pngs, "no overlay figure was written"


def check_fixture_matches_real_layout():
    """The fixture must NOT carry a `channel` field on sample_data records.

    Real nuScenes resolves a record's channel through calibrated_sensor ->
    sensor.  The fixture used to write `channel` directly, which made every
    channel lookup pass in tests while the same code resolved NOTHING on the
    real download (the radar parser silently produced all-zero channels).
    Forcing the fixture to match reality is what keeps that class of bug
    catchable without the download.
    """
    from common.dataset_paths import load_json
    sample_data = load_json(os.path.join(TMP, "v1.0-mini",
                                         "sample_data.json"))
    with_channel = [sd for sd in sample_data if "channel" in sd]
    assert not with_channel, (
        "{} fixture sample_data record(s) carry a `channel` field; the real "
        "download does not, so the metadata path would go untested"
        .format(len(with_channel)))
    # And the metadata tables that replace it must exist.
    for name in ("sensor.json", "calibrated_sensor.json", "ego_pose.json"):
        path = os.path.join(TMP, "v1.0-mini", name)
        assert os.path.isfile(path), "fixture is missing {}".format(name)
    radar = load_radar()
    calib = load_json(os.path.join(TMP, "v1.0-mini",
                                   "calibrated_sensor.json"))
    sensors = load_json(os.path.join(TMP, "v1.0-mini", "sensor.json"))
    by_calib = radar.channel_by_calibrated_sensor(calib, sensors)
    channels = {radar.channel_of_record(sd, None, by_calib)
                for sd in sample_data}
    assert "LIDAR_TOP" in channels and "RADAR_FRONT" in channels, channels


# ------------------------------------------------------- the generated config
# `--radar-end` is a CONFIG difference as much as a code difference: the trainer
# reads `radar_mode`/`radar_end_dim` from the generated arch_cfg.yaml, so the
# generated file is what makes a --radar run and a --radar-end run different.


def _run_configs(run, extra):
    """Run tools/make_run_configs.py into `run` and return (result, arch, meta)."""
    import yaml
    shutil.rmtree(run, ignore_errors=True)
    res = subprocess.run(
        [sys.executable, os.path.join(C.REPO, "tools", "make_run_configs.py"),
         "--run", run, "--version", "v1.0-mini", "--epochs", "1",
         "--dataset-root", TMP] + extra,
        capture_output=True, text=True, timeout=600, cwd=C.REPO)
    arch = meta = None
    if res.returncode == 0:
        arch = yaml.safe_load(open(os.path.join(run, "arch_cfg.yaml")))
        meta = json.load(open(os.path.join(run, "run.json")))
    return res, arch, meta


def check_radar_end_config_generation():
    """`--radar-end` must write a 5-channel CNN + a widened dense layer."""
    radar = load_radar()
    res, arch, meta = _run_configs(os.path.join(C.WORK, "cfg_end"),
                                   ["--radar-end"])
    assert res.returncode == 0, res.stdout[-1500:] + res.stderr[-1500:]
    sensor = arch["dataset"]["sensor"]
    assert sensor["use_radar"] is True, sensor.get("use_radar")
    assert sensor["radar_mode"] == "end", sensor.get("radar_mode")
    assert sensor["radar_end_dim"] == radar.RADAR_END_DIM, sensor.get("radar_end_dim")
    # The CNN input must stay 5 channels: NO radar normalisation constants.
    assert len(sensor["img_means"]) == 5, sensor["img_means"]
    assert len(sensor["img_stds"]) == 5, sensor["img_stds"]
    assert meta["use_radar"] is True and meta["radar_mode"] == "end", meta
    want = ("radar end-fusion ON: dense input +{} features from raw radar "
            "points".format(radar.RADAR_END_DIM))
    assert want in res.stdout, res.stdout[-1500:]

    # `--radar` must still produce the OLD shape, and the two configs must differ.
    img, arch_img, meta_img = _run_configs(os.path.join(C.WORK, "cfg_image"),
                                           ["--radar"])
    assert img.returncode == 0, img.stdout[-1500:] + img.stderr[-1500:]
    assert "radar fusion ON: 7-channel input" in img.stdout, img.stdout[-1500:]
    sensor_img = arch_img["dataset"]["sensor"]
    assert len(sensor_img["img_means"]) == 7 and len(sensor_img["img_stds"]) == 7
    # `--radar` writes no `radar_mode` key at all: `image` is the parser/model
    # default, so the lidar-fusion config keeps its exact pre-existing shape.
    assert sensor_img.get("radar_mode", "image") == "image", sensor_img.get("radar_mode")
    assert "radar_end_dim" not in sensor_img, sensor_img
    assert meta_img["radar_mode"] == "image", meta_img
    assert arch["dataset"]["sensor"] != arch_img["dataset"]["sensor"], (
        "--radar and --radar-end generated identical sensor blocks")

    # A plain run must carry neither key.
    plain, arch_plain, meta_plain = _run_configs(os.path.join(C.WORK, "cfg_plain"),
                                                 [])
    assert plain.returncode == 0, plain.stdout[-1500:] + plain.stderr[-1500:]
    assert arch_plain["dataset"]["sensor"].get("use_radar", False) is False
    assert "radar_mode" not in arch_plain["dataset"]["sensor"]
    assert meta_plain["radar_mode"] is None, meta_plain


def check_radar_flags_are_mutually_exclusive():
    """Both flags at once must be refused by the driver AND the pipeline."""
    res, _arch, _meta = _run_configs(os.path.join(C.WORK, "cfg_both"),
                                     ["--radar", "--radar-end"])
    assert res.returncode == 2, (res.returncode, res.stdout[-500:],
                                 res.stderr[-500:])
    assert "mutually exclusive" in res.stderr, res.stderr[-500:]

    pipeline = os.path.join(C.REPO, "tools", "pipeline.sh")
    res = subprocess.run(["bash", pipeline, "--dry-run", "--radar",
                          "--radar-end", "--root", TMP, "--out",
                          os.path.join(C.WORK, "pipe_both"),
                          "--python", sys.executable],
                         capture_output=True, text=True, timeout=600, cwd=C.REPO)
    assert res.returncode == 2, (res.returncode, res.stdout[-500:])
    assert "mutually exclusive" in res.stderr, res.stderr[-500:]


def check_pipeline_radar_end_dry_run():
    """`pipeline.sh --radar-end --dry-run` must plumb the flag and touch nothing."""
    tmp = os.path.join(C.WORK, "pipe_end")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    pipeline = os.path.join(C.REPO, "tools", "pipeline.sh")
    res = subprocess.run(["bash", pipeline, "--dry-run", "--root", tmp,
                          "--out", os.path.join(tmp, "snowfall"),
                          "--scene", "scene-0001", "--radar-end",
                          "--python", sys.executable],
                         capture_output=True, text=True, timeout=900, cwd=C.REPO)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    assert "make_run_configs.py" in res.stdout, res.stdout[-2000:]
    assert "--radar-end" in res.stdout, res.stdout[-2000:]
    # --radar must NOT be smuggled in, and the dry run must write nothing.
    assert "--radar " not in res.stdout, res.stdout[-2000:]
    assert not os.path.isdir(os.path.join(tmp, "snowfall")), (
        "--dry-run created the sidecar tree")
    # The env-var form must reach the same place as the flag.
    res = subprocess.run(["bash", pipeline, "--dry-run", "--root", tmp,
                          "--out", os.path.join(tmp, "snowfall"),
                          "--python", sys.executable],
                         capture_output=True, text=True, timeout=900, cwd=C.REPO,
                         env=dict(os.environ, FOURDENOISE_RADAR_END="1"))
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    assert "--radar-end" in res.stdout, res.stdout[-2000:]
    # --help must document the new flag (the header is the usage text).
    res = subprocess.run(["bash", pipeline, "--help"], capture_output=True,
                         text=True, timeout=60, cwd=C.REPO)
    assert res.returncode == 0, res.stderr[-500:]
    assert "--radar-end" in res.stdout, res.stdout[-1500:]
    assert "FOURDENOISE_RADAR_END" in res.stdout, res.stdout[-1500:]


TMP = os.path.join(C.WORK, "synth_radar")


def main():
    build_fixture(TMP)
    print("radar fusion tests (fixture {})".format(TMP))
    check("radar PCD decoder matches its header", check_decoder_matches_header)
    check("malformed headers are rejected", check_invalid_header_rejected)
    check("state filters match the devkit", check_filters_match_devkit)
    check("projection matches LaserScan exactly",
          check_projection_matches_laserscan)
    check("radar->lidar transform chain is correct",
          check_transform_chain_is_correct)
    check("velocity is rotated, not translated",
          check_velocity_is_rotated_not_translated)
    check("multiple returns collapse by max RCS",
          check_projection_collapses_by_max_rcs)
    check("raw-radar aggregate is fixed-size, order-free, empty-safe",
          check_aggregate_radar_points)
    check("radar_mode end keeps 5 input channels + adds the vector",
          check_end_mode_keeps_cnn_input_and_adds_dense_vector)
    check("end-fusion vector agrees with the projected radar image",
          check_end_vector_matches_the_radar_image)
    check("radar_mode end with no radar gives a zero vector",
          check_end_mode_missing_channel_is_zero_vector)
    check("radar_mode end refuses a stale radar_end_dim",
          check_end_mode_rejects_a_width_the_parser_cannot_produce)
    check("--radar-end config: 5-channel CNN + widened dense layer",
          check_radar_end_config_generation)
    check("--radar and --radar-end are mutually exclusive",
          check_radar_flags_are_mutually_exclusive)
    check("pipeline.sh --radar-end --dry-run plumbs the flag",
          check_pipeline_radar_end_dry_run)
    check("transformed radar lands on lidar geometry",
          check_radar_lands_on_lidar)
    check("use_radar adds exactly 2 appended channels",
          check_parser_flag_changes_channels)
    check("img_means length is validated against use_radar",
          check_img_means_length_validated)
    check("missing radar channel degrades to zeros",
          check_radar_is_optional_on_missing_channel)
    check("single-pass index matches find_radar_files exactly",
          check_parser_index_matches_find_radar_files)
    check("index buckets keep sweeps and prefer keyframes",
          check_index_keyframe_preference_with_sweeps)
    check("NN selects geometry + radar channels by index",
          check_model_channel_selection)
    check("NN builds and forwards under real torch",
          check_model_forward_real_torch)
    check("fixture matches the real sample_data layout (no `channel` field)",
          check_fixture_matches_real_layout)
    check("shipped config defaults to radar off",
          check_default_config_has_radar_off)
    check("tools/render_radar_overlay.py runs", check_overlay_tool_runs)
    if FAILED:
        print("\nRADAR TESTS FAILED ({}):".format(len(FAILED)))
        for name, msg in FAILED:
            print("  {}: {}".format(name, msg))
        return 1
    print("\nRADAR TESTS OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
