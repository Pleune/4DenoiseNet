#!/usr/bin/env python3
"""Pre-frame radar registration: the temporal pair must carry velocity.

`sensor.radar_preframe` rasterises the PREVIOUS keyframe's own radar onto the
pre-frame's spherical grid, so the second half of the temporal pair carries
Doppler too.  Two properties have to hold, and both are checkable without any
dataset:

  1. REGISTRATION.  The radar chain for a token uses THAT token's ego pose, so
     a static return lands in the pre-frame cell its world position implies --
     displaced from the keyframe cell by exactly the ego motion, nothing else.
     With `ego_compensate_pre_frame: true` the same warp `_open_scan` applies
     to the pre cloud re-registers it onto the keyframe cell.
  2. VECTORS ROTATE, DO NOT TRANSLATE.  A velocity is a direction: the ego
     warp rotates it and must never add the ego offset to it.

Plus the stack contract: 10 channels with the wide radar flags, and
`sensor.radar_empty` zero-filling velocity_prev / radar_valid_prev exactly like
the other radar channels.  numpy + torch only; no dataset, no GPU.
"""
import os
import subprocess
import sys

import numpy as np

import _common as C

FAILED = []

MANN_SCENE = "scene-0044384af3d8494e913fb8b14915239e-11"
NUSCENE = "scene-0001"


def load_torch():
    """Real torch, or None.

    `_common` puts the harness stub torch on sys.path first, and the stack
    assembly needs the real thing: the stub directory is filtered out and a
    missing torch just skips the torch-only checks.
    """
    saved = list(sys.path)
    sys.path[:] = [q for q in sys.path
                   if os.path.abspath(q) != os.path.abspath(C.STUB)]
    try:
        import torch
    except ImportError:
        return None
    finally:
        sys.path[:] = saved
    if not hasattr(torch, "all"):  # the harness stub, not a real torch
        return None
    return torch


def close(actual, want, tol=1e-4):
    """float32 tensor element vs python float, compared with tolerance."""
    return abs(float(actual) - want) <= tol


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


IDENT = {"translation": [0.0, 0.0, 0.0], "rotation": [1.0, 0.0, 0.0, 0.0]}


def yaw_pose(x, y, z, yaw_rad):
    """Ego pose record: straight-line motion along +x, optionally yawed."""
    w = np.cos(yaw_rad / 2.0)
    s = np.sin(yaw_rad / 2.0)
    return {"translation": [float(x), float(y), float(z)],
            "rotation": [float(w), 0.0, 0.0, float(s)]}


def registration(radar, ego_pose, radar_calib, lidar_calib=IDENT):
    """The parser's chain: radar record -> that keyframe's lidar sensor frame.

    Mirrors `_build_radar_index` (radar_to_lidar_matrix with the token's own
    lidar ego pose) plus `apply_transform`, which is exactly how
    `_radar_merged_points` puts a return on the grid of THAT keyframe.
    """
    T = radar.radar_to_lidar_matrix(radar_calib, ego_pose, lidar_calib,
                                    ego_pose)
    to_ego = radar.transform_matrix(ego_pose["translation"],
                                    ego_pose["rotation"])
    to_radar = radar.transform_matrix(radar_calib["translation"],
                                      radar_calib["rotation"])
    world = np.asarray([[20.0, 1.0, 0.5]], dtype=np.float64)
    sensor = radar.apply_transform(world, np.linalg.inv(to_radar)
                                   @ np.linalg.inv(to_ego))
    return radar.apply_transform(sensor, T), T


def ego_align(radar, cur_pose, pre_pose):
    """The parser's pre -> current warp (dataset/nuscenes/parser.py:_ego_align).

    Re-implemented here so the test pins the MATH, not the parser's pose cache:
    ``R = R_cur^T R_pre``, ``t = R_cur^T (t_pre - t_cur)``.
    """
    r_cur = radar.quaternion_to_rotation(cur_pose["rotation"])
    r_pre = radar.quaternion_to_rotation(pre_pose["rotation"])
    t_cur = np.asarray(cur_pose["translation"], np.float64)
    t_pre = np.asarray(pre_pose["translation"], np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = r_cur.T @ r_pre
    T[:3, 3] = r_cur.T @ (t_pre - t_cur)
    return T


def check_static_return_displaced_by_ego_motion():
    """Pre-frame cell = keyframe cell shifted by the ego motion, nothing else."""
    radar = load_radar()
    H, W, up, down = 64, 1920, 45.0, -45.0
    # Straight-line trajectory: the truck moved 2 m along +x between the two
    # keyframes; the radar sits 0.5 m forward, 0.2 m left, 1.0 m up.
    calib = {"translation": [0.5, 0.2, 1.0], "rotation": [1.0, 0.0, 0.0, 0.0]}
    pre = yaw_pose(8.0, 0.0, 0.0, 0.0)
    cur = yaw_pose(10.0, 0.0, 0.0, 0.0)

    p_cur, _ = registration(radar, cur, calib)
    p_pre, _ = registration(radar, pre, calib)

    # In the current rig frame the static return is 10 m ahead of the truck;
    # in the pre-frame rig it is 12 m ahead -- the 2 m of ego motion, and the
    # lateral/vertical offsets are untouched because the path is straight.
    assert np.allclose(p_cur, [[10.0, 1.0, 0.5]], atol=1e-9), \
        "keyframe registration gave {}, want the world point relative to the " \
        "keyframe rig".format(p_cur)
    assert np.allclose(p_pre, [[12.0, 1.0, 0.5]], atol=1e-9), \
        "pre-frame registration gave {}, want the same world point relative to " \
        "the pre-frame rig (2 m further along x)".format(p_pre)
    assert np.allclose(p_pre - p_cur, [[2.0, 0.0, 0.0]]), \
        "the displacement must be PURELY the ego translation, got {}".format(
            p_pre - p_cur)

    row_c, col_c, depth_c = radar.spherical_cells(p_cur[0], H, W, up, down)
    row_p, col_p, depth_p = radar.spherical_cells(p_pre[0], H, W, up, down)
    assert depth_c[0] < depth_p[0], "the pre-frame return must read farther out"
    assert (row_c[0], col_c[0]) != (row_p[0], col_p[0]), \
        "the return must NOT land in the same cell in both frames -- a " \
        "pre-frame grid built from keyframe-transformed radar would"
    # The cells are exactly what the pre-frame coordinates imply.
    want_row, want_col, _ = radar.spherical_cells(np.array([12.0, 1.0, 0.5]),
                                                  H, W, up, down)
    assert (row_p[0], col_p[0]) == (want_row[0], want_col[0]), \
        "pre-frame cell mismatch"


def check_ego_compensation_re_registers_onto_keyframe_cell():
    """With ego compensation ON, radar and pre geometry share one frame."""
    radar = load_radar()
    H, W, up, down = 64, 1920, 45.0, -45.0
    calib = {"translation": [0.5, 0.2, 1.0], "rotation": [1.0, 0.0, 0.0, 0.0]}
    pre = yaw_pose(8.0, 0.0, 0.0, 0.0)
    cur = yaw_pose(10.0, 0.0, 0.0, 0.0)
    p_cur, _ = registration(radar, cur, calib)
    p_pre, _ = registration(radar, pre, calib)

    warp = ego_align(radar, cur, pre)
    warped = radar.apply_transform(p_pre, warp)
    assert np.allclose(warped, p_cur, atol=1e-9), \
        "the warp _open_scan applies to the pre cloud must put the radar in " \
        "the same frame -- {} vs {}".format(warped, p_cur)
    row_w, col_w, _ = radar.spherical_cells(warped[0], H, W, up, down)
    row_c, col_c, _ = radar.spherical_cells(p_cur[0], H, W, up, down)
    assert (row_w[0], col_w[0]) == (row_c[0], col_c[0]), \
        "compensated pre-frame radar must land in the keyframe cell of the " \
        "static return: {} vs {}".format((row_w[0], col_w[0]),
                                         (row_c[0], col_c[0]))


def check_velocity_rotates_and_is_never_translated():
    """A yawed trajectory rotates the velocity; the ego offset must not add on."""
    radar = load_radar()
    calib = {"translation": [0.5, 0.2, 1.0], "rotation": [1.0, 0.0, 0.0, 0.0]}
    yaw = np.deg2rad(30.0)
    pre = yaw_pose(8.0, 0.0, 0.0, yaw)
    cur = yaw_pose(10.0, 0.0, 0.0, 0.0)

    # A velocity written in the pre-frame ego frame, i.e. what a radar record
    # carries after its own ego alignment.
    to_ego_pre = radar.transform_matrix(pre["translation"], pre["rotation"])
    v_ego = np.array([[3.0, -1.0, 0.0]], dtype=np.float64)
    v_sensor = v_ego @ np.linalg.inv(to_ego_pre)[:3, :3].T

    warp = ego_align(radar, cur, pre)
    r_warp = warp[:3, :3]
    v_cur = radar.rotate_vectors(v_sensor, warp)

    assert np.allclose(v_cur, v_sensor @ r_warp.T), \
        "rotate_vectors must apply the rotation part only"
    assert np.isclose(np.linalg.norm(v_cur[0]), np.linalg.norm(v_sensor[0])), \
        "a rotation cannot change a speed: {} -> {}".format(
            np.linalg.norm(v_sensor[0]), np.linalg.norm(v_cur[0]))
    # The rotation is the relative yaw, and it is a real rotation here.
    assert not np.allclose(v_cur, v_sensor), \
        "a 30 deg relative yaw must rotate the velocity vector"
    wrong = radar.apply_transform(v_sensor, warp)
    assert not np.allclose(v_cur, wrong), \
        "the velocity was TRANSLATED by the ego offset -- apply_transform " \
        "must never be used on a velocity"
    assert np.allclose(wrong[0] - v_cur[0], warp[:3, 3]), \
        "the translation the guard prevents is exactly the ego offset"
    # A straight (unrotated) path leaves the vector alone while still moving
    # the position, which is the case the pre-frame pair hits most often.
    straight = ego_align(radar, cur, yaw_pose(8.0, 0.0, 0.0, 0.0))
    assert np.allclose(radar.rotate_vectors(v_sensor, straight), v_sensor), \
        "a pure translation must not change the velocity"


def _radar_matrix(radar, x, rcs, vx):
    """One return straight ahead, in the lidar frame, as `_radar_merged_points`
    would hand it to the rasteriser: an (18, N) matrix."""
    m = np.zeros((len(radar.RADAR_FIELDS), 1), np.float32)
    m[radar.COL_X, 0] = x
    m[radar.COL_Y, 0] = 0.0
    m[radar.COL_Z, 0] = 0.0
    m[radar.COL_RCS, 0] = rcs
    m[radar.COL_VX_COMP, 0] = vx
    m[radar.COL_VY_COMP, 0] = 0.0
    return m


def _fake_parser(radar_empty=False):
    """A NuScenes instance whose radar FILES are replaced by synthetic returns.

    Only the file/pose plumbing is stubbed (`_radar_merged_points`); the
    rasteriser, the beam fill, the pre-frame warp path and the stack assembly
    are the real code, so the channel bookkeeping is checked end to end
    without touching any dataset.
    """
    torch = load_torch()
    sys.path.insert(0, C.SEMANTIC)
    sys.path.insert(0, C.TRAIN)
    C.chdir_semantic()
    from dataset.nuscenes import radar as radar_mod
    from dataset.nuscenes.parser import NuScenes

    H, W = 8, 16
    obj = NuScenes.__new__(NuScenes)
    obj.sensor_img_H, obj.sensor_img_W = H, W
    obj.sensor_fov_up, obj.sensor_fov_down = 45.0, -45.0
    obj._beams = False
    obj.use_radar = True
    obj.radar_mode = "image"
    obj.radar_empty = radar_empty
    obj.radar_beam_fill = True
    obj.radar_preframe = True
    obj.radar_channels = ["RADAR_FRONT"]
    means = [0.0, 0.0, 0.0, 0.0, 0.0, 100.0, 200.0, 0.0, 200.0, 0.0]
    stds = [1.0, 1.0, 1.0, 1.0, 1.0, 10.0, 20.0, 1.0, 20.0, 1.0]
    obj.sensor_img_means = torch.tensor(means, dtype=torch.float)
    obj.sensor_img_stds = torch.tensor(stds, dtype=torch.float)
    # Keyframe return: 10 m ahead, RCS 7, receding at 2 m/s (radial = 2).
    # Pre-frame return: 12 m ahead, RCS 5, approaching at 3 m/s (radial = -3).
    kf = _radar_matrix(radar_mod, 10.0, 7.0, 2.0)
    pre = _radar_matrix(radar_mod, 12.0, 5.0, -3.0)
    obj._radar_merged_points = lambda scene, token, aug=None: [
        kf if token == "tok-1" else pre]
    obj.depth = np.full((H, W), 10.0, np.float32)
    obj.pre_depth = np.full((H, W), 12.0, np.float32)
    return obj, H, W


def check_stack_is_ten_channels():
    """--radar wide stack: 5 lidar + rcs + velocity + valid + prev pair = 10."""
    torch = load_torch()
    if torch is None:
        print("  SKIP: no torch interpreter")
        return
    obj, H, W = _fake_parser()
    rcs, vel, valid = obj._radar_images("scene-1", "tok-1",
                                        lidar_depth=obj.depth)
    assert rcs.shape == (H, W) and vel.shape == (H, W) and valid.shape == (H, W)
    measured = valid == 1.0
    filled = valid == 0.5
    assert measured.sum() == 1, "one return must measure exactly one cell, got " \
        "{}".format(int(measured.sum()))
    assert filled.sum() > 0, "beam fill produced nothing on the stack"
    assert set(np.unique(valid).tolist()) <= {0.0, 0.5, 1.0}, \
        "radar_valid leaked a non-flag value: {}".format(np.unique(valid))
    mi, mj = np.argwhere(measured)[0]
    assert np.isclose(rcs[mi, mj], 7.0), "raw RCS must stay the measured value"
    assert np.isclose(vel[mi, mj], 2.0), "measured velocity lost"
    assert np.allclose(vel[filled], 2.0), \
        "beam-filled cells must carry the return's velocity"

    proj_range = torch.zeros(H, W)
    proj_range[mi, mj] = float(obj.depth[mi, mj])
    proj_xyz = torch.zeros(H, W, 3)
    proj_remission = torch.zeros(H, W)
    proj = obj._stack_channels(proj_range, proj_xyz, proj_remission,
                               "scene-1", "tok-1", with_radar=True)
    assert proj.shape[0] == 8, \
        "_stack_channels built {} channels, want 8 (the pre-frame pair is " \
        "appended by __getitem__ onto the main tensor)".format(proj.shape[0])
    vel_prev, valid_prev = obj._radar_preframe_channels("scene-1", "tok-prev",
                                                       None, obj.pre_depth)
    assert np.isclose(vel_prev[int(np.argwhere(valid_prev == 1.0)[0][0]),
                               int(np.argwhere(valid_prev == 1.0)[0][1])], -3.0), \
        "pre-frame velocity missing"
    prev = obj._radar_prev_tensor(vel_prev, valid_prev)
    full = torch.cat((proj, prev), 0)
    assert full.shape[0] == 10, "temporal pair must make the stack 10 wide, got " \
        "{}".format(full.shape[0])

    # Channel order: 5 lidar, 5 rcs, 6 velocity, 7 radar_valid, 8
    # velocity_prev, 9 radar_valid_prev, each normalised with its own
    # constants (means 100/200/0/200/0, stds 10/20/1/20/1).
    assert close(full[5, mi, mj], (7.0 - 100.0) / 10.0), \
        "rcs normalised with the wrong constants: {}".format(full[5, mi, mj])
    assert close(full[6, mi, mj], (2.0 - 200.0) / 20.0), \
        "velocity normalised with the wrong constants"
    assert close(full[7, mi, mj], 1.0), \
        "radar_valid must pass its {0, 0.5, 1} flags through unnormalised"
    assert close(full[0, mi, mj], obj.depth[mi, mj]), \
        "channel 0 must stay the lidar range"
    pi, pj = np.argwhere(valid_prev == 1.0)[0]
    assert close(full[8, pi, pj], (-3.0 - 200.0) / 20.0), \
        "velocity_prev must share the velocity constants"
    assert close(full[9, pi, pj], 1.0) and close(full[9, 0, 0], 0.0), \
        "radar_valid_prev must pass its flags through unnormalised"
    filled_prev = valid_prev == 0.5
    assert filled_prev.sum() > 0 and np.allclose(vel_prev[filled_prev], -3.0), \
        "the pre-frame velocity must be beam-filled too"


def check_radar_empty_zero_fills_every_radar_channel():
    """The ablation must be an exact zero-filled stack, prev channels included."""
    torch = load_torch()
    if torch is None:
        print("  SKIP: no torch interpreter")
        return
    obj, H, W = _fake_parser(radar_empty=True)
    rcs, vel, valid = obj._radar_images("scene-1", "tok-1",
                                        lidar_depth=obj.depth)
    for name, arr in (("rcs", rcs), ("velocity", vel), ("radar_valid", valid)):
        assert arr.shape == (H, W) and arr.dtype == np.float32, \
            "{} shape/dtype changed under radar_empty".format(name)
        assert np.all(arr == 0.0), "{} is not zero-filled".format(name)
    vel_prev, valid_prev = obj._radar_preframe_channels(
        "scene-1", "tok-prev", None, obj.pre_depth)
    assert np.all(vel_prev == 0.0) and np.all(valid_prev == 0.0), \
        "radar_empty left content in the pre-frame channels"
    proj = obj._stack_channels(torch.zeros(H, W), torch.zeros(H, W, 3),
                               torch.zeros(H, W), "scene-1", "tok-1",
                               with_radar=True)
    prev = obj._radar_prev_tensor(vel_prev, valid_prev)
    full = torch.cat((proj, prev), 0)
    assert full.shape[0] == 10
    for ch, mean, std in ((5, 100.0, 10.0), (6, 200.0, 20.0), (7, 0.0, 1.0),
                          (8, 200.0, 20.0), (9, 0.0, 1.0)):
        want = (0.0 - mean) / std
        plane = full[ch].numpy()
        assert np.all(np.abs(plane - want) <= 1e-5), \
            "channel {} is not the zero-filled plane normalize(0) = {}".format(
                ch, want)


def check_run_config_writes_ten_channels():
    """make_run_configs must hand the parser 10 constants + the sensor flags."""
    import yaml
    work = os.path.join(C.WORK, "preframe_cfg")
    os.makedirs(work, exist_ok=True)
    for extra, want_empty in ((["--radar"], False), (["--radar-empty"], True)):
        run = os.path.join(work, "run_" + ("empty" if want_empty else "radar"))
        os.makedirs(run, exist_ok=True)
        proc = subprocess.run(
            [sys.executable, os.path.join(C.REPO, "tools",
                                          "make_run_configs.py"),
             "--run", run, "--dataset", "mantruckscenes", "--scenes",
             MANN_SCENE] + extra,
            capture_output=True, text=True)
        assert proc.returncode == 0, \
            "make_run_configs failed ({}): {}".format(proc.returncode,
                                                      proc.stderr[-400:])
        arch = yaml.safe_load(open(os.path.join(run, "arch_cfg.yaml")))
        sensor = arch["dataset"]["sensor"]
        assert len(sensor["img_means"]) == 10, \
            "{}: img_means has {} entries, want 10".format(extra[0],
                                                           len(sensor["img_means"]))
        assert len(sensor["img_stds"]) == 10
        assert sensor.get("radar_beam_fill") is True, \
            "radar_beam_fill not written"
        assert sensor.get("radar_preframe") is True, "radar_preframe not written"
        assert sensor["img_means"][7] == 0.0 and sensor["img_stds"][7] == 1.0, \
            "radar_valid must be normalised as a raw 0/0.5/1 flag"
        assert sensor["img_means"][8] == sensor["img_means"][6], \
            "velocity_prev must reuse the velocity constant"
        assert sensor["img_means"][9] == 0.0 and sensor["img_stds"][9] == 1.0
        if want_empty:
            assert sensor.get("radar_empty") is True
        assert "10-channel" in proc.stdout, \
            "the run summary must say 10-channel, got: {}".format(
                proc.stdout.strip()[-200:])
    # nuScenes keeps the historical 7-channel stack untouched.
    run = os.path.join(work, "run_nuscenes")
    os.makedirs(run, exist_ok=True)
    proc = subprocess.run(
        [sys.executable, os.path.join(C.REPO, "tools", "make_run_configs.py"),
         "--run", run, "--dataset", "nuscenes", "--scenes", NUSCENE,
         "--radar"], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-400:]
    arch = yaml.safe_load(open(os.path.join(run, "arch_cfg.yaml")))
    sensor = arch["dataset"]["sensor"]
    assert len(sensor["img_means"]) == 7, \
        "nuScenes --radar must stay 7 channels, got {}".format(
            len(sensor["img_means"]))
    assert "radar_beam_fill" not in sensor and "radar_preframe" not in sensor
    assert "radar fusion ON: 7-channel input" in proc.stdout


def main():
    checks = [
        ("static_return_displaced_by_ego_motion",
         check_static_return_displaced_by_ego_motion),
        ("ego_compensation_re_registers_onto_keyframe_cell",
         check_ego_compensation_re_registers_onto_keyframe_cell),
        ("velocity_rotates_never_translated",
         check_velocity_rotates_and_is_never_translated),
        ("stack_is_ten_channels", check_stack_is_ten_channels),
        ("radar_empty_zero_fills_every_channel",
         check_radar_empty_zero_fills_every_radar_channel),
        ("run_config_writes_ten_channels", check_run_config_writes_ten_channels),
    ]
    print("pre-frame radar registration + 10-channel stack")
    for name, fn in checks:
        check(name, fn)
    if FAILED:
        print("\n{} FAILED".format(len(FAILED)))
        for name, msg in FAILED:
            print("  - {}: {}".format(name, msg))
        return 1
    print("\nOK: pre-frame radar registers by ego pose, velocities rotate only, "
          "stack is 10 channels and radar_empty zero-fills them all")
    return 0


if __name__ == "__main__":
    sys.exit(main())
