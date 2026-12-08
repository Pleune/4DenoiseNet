"""Occupancy-aware normalisation of the two radar channels (`sensor.radar_norm`).

The radar channels carry physical units no lidar channel has: RCS in dBsm and a
radial velocity in m/s.  Normalising them with FULL-IMAGE moments is what made
the CNN see impulses -- only ~0.5% of the cells hold a return, so the mean/std
are set by the ~99.5% empty cells (rcs 0.0442 +/- 0.8169, velocity
-0.0002 +/- 0.1073), and a raw +/-13 m/s Doppler then arrives as ~120 sigma.
Scaling on the OCCUPIED moments instead (rcs 8.56 +/- 7.50, velocity
-0.040 +/- 1.492, clip 3.0) puts a hit at +/-1 sigma and keeps a moderate
return inside a few sigmas.

This test pins the five properties that make that safe, on synthetic returns
with known values -- no /mnt/nuScenes, no GPU, no training:

1. An occupied cell holds `clip((raw - occupied_mean) / occupied_std, +/-clip)`,
   and an extreme velocity (+/-13 m/s raw) clips to exactly +/-clip.
2. Occupancy comes from the MERGE MASK, not from the value: a return whose RCS
   is EXACTLY 0.0 is a hit.  Its rcs cell is indistinguishable from background
   by construction ((0 - mean)/std is the background constant), so the proof is
   read from the VELOCITY cell of the same return, which must hold its own
   scaled value, plus the merge mask itself.
3. A background cell holds `clip((0 - mean) / std, +/-clip)` -- the same
   constant `--radar-empty` writes, which is what makes the ablation and a real
   run share one input geometry.
4. Without `radar_norm` the radar path returns the merge output untouched, i.e.
   byte-for-byte the legacy full-image behaviour older configs rely on.
5. Augmentation still moves the radar raster with the lidar transform, and the
   scaled values stay inside +/-clip afterwards.

Run standalone:  python tools/tests/test_radar_norm_occupancy.py
"""

import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C  # noqa: E402  path bootstrap
import test_radar_pipeline as RP  # noqa: E402  synthetic nuScenes fixture

TMP = os.path.join(C.WORK, "radar_norm_occupancy")

# The occupied-only moments the nuScenes profile ships in `sensor.radar_norm`.
MEANS = [8.56, -0.040]
STDS = [7.50, 1.492]
CLIP = 3.0
# The full-image pair, i.e. what a config WITHOUT radar_norm still uses.
LEGACY_MEANS = [0.0442, -0.0002]
LEGACY_STDS = [0.8169, 0.1073]

FAILED = []


def check(name, fn):
    try:
        fn()
        print("  ok: {}".format(name))
    except Exception as exc:  # noqa: BLE001 - the suite reports, never crashes
        FAILED.append(name)
        print("  ERROR: {}: {}".format(name, exc))
        if os.environ.get("RADARNORM_TRACE"):
            import traceback
            traceback.print_exc()


def _clip(value, clip=CLIP):
    return max(-clip, min(clip, value))


def _scale(raw, channel):
    """The expected value of an occupied cell of channel `channel`."""
    return _clip((raw - MEANS[channel]) / STDS[channel])


def _background(channel):
    """The expected value of a cell with no return."""
    return _clip((0.0 - MEANS[channel]) / STDS[channel])


# ---------------------------------------------------------------------------
# fixture + parser builders
# ---------------------------------------------------------------------------
def _parser(radar_norm, means, stds, extra=None):
    """A valid-split Parser over the synthetic fixture with a chosen radar rig.

    `means`/`stds` are the constants APPENDED for the two radar channels: the
    identity pair when `radar_norm` owns their scaling, the full-image pair when
    it does not.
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
    sensor["use_radar"] = True
    sensor["radar_mode"] = "image"
    sensor["img_means"] = list(sensor["img_means"]) + list(means)
    sensor["img_stds"] = list(sensor["img_stds"]) + list(stds)
    if radar_norm is not None:
        sensor["radar_norm"] = dict(radar_norm)
    if extra:
        sensor.update(extra)
    parser = Parser(root=TMP, train_sequences=["scene-0001"],
                    valid_sequences=["scene-0002"], test_sequences=[],
                    split="valid", labels=data["labels"],
                    color_map=data["color_map"],
                    learning_map=data["learning_map"],
                    learning_map_inv=data["learning_map_inv"],
                    sensor=sensor, max_points=20000, batch_size=1, workers=0,
                    gt=True, files=data["files"])
    return parser.valid_dataset


def _radar_module():
    sys.path.insert(0, C.SEMANTIC)
    C.chdir_semantic()
    from dataset.nuscenes import radar as nusc_radar
    return nusc_radar


# Returns whose raw values the assertions know exactly.  Positions are spread
# over distinct azimuths so every return lands in its own range-image cell
# (the column depends only on azimuth), and inside the lidar's vertical field.
RETURNS = [
    # (azimuth deg, elevation deg, rcs, radial velocity m/s)
    (15.0, 4.0, 20.0, 13.0),     # strong + extreme Doppler -> clipped
    (-25.0, -6.0, 0.0, -13.0),   # rcs EXACTLY 0, extreme negative Doppler
    (55.0, -12.0, 8.56, 0.0),    # rcs exactly the occupied mean -> 0 sigma
    (-80.0, -18.0, 3.0, 2.0),    # an ordinary moderate return
]


def _synthetic_points(nusc_radar, distance=10.0):
    """(18, N) returns in the lidar frame, velocities along the line of sight.

    `vx_comp`/`vy_comp` are set so `radial_velocity()` reproduces the requested
    radial speed, which is what `project_radar` rasterises.
    """
    points = np.zeros((len(nusc_radar.RADAR_FIELDS), len(RETURNS)),
                      dtype=np.float64)
    for i, (az_deg, el_deg, rcs, radial) in enumerate(RETURNS):
        az = np.deg2rad(az_deg)
        el = np.deg2rad(el_deg)
        x = distance * np.cos(el) * np.cos(az)
        y = distance * np.cos(el) * np.sin(az)
        z = distance * np.sin(el)
        points[nusc_radar.COL_X, i] = x
        points[nusc_radar.COL_Y, i] = y
        points[nusc_radar.COL_Z, i] = z
        points[nusc_radar.COL_RCS, i] = rcs
        # v along the horizontal part of the line of sight: radial_velocity
        # divides by the 3D depth, so vx = k*x, vy = k*y gives
        # radial = k*(x^2 + y^2)/depth = k*horizontal^2/depth.  Solve k for the
        # requested radial speed instead of guessing, so the assertion values are
        # the raw values the raster actually carries.
        horizontal = float(np.hypot(x, y))
        k = radial * distance / (horizontal * horizontal)
        points[nusc_radar.COL_VX_COMP, i] = k * x
        points[nusc_radar.COL_VY_COMP, i] = k * y
    return points


def _stub_radar(ds, nusc_radar, points):
    """Feed the parser synthetic returns instead of reading the fixture's radar.

    Only `_radar_merged_points` is replaced, so everything under test -- the
    merge, the occupancy mask, `_radar_occupancy_scale`, `_radar_images` and the
    augmentation applied to the returns -- is the real code.
    """
    ds._radar_merged_points = lambda scene, token, aug=None: [
        ds._augment_radar(points.copy(), aug)]


def _dataset(radar_norm=True, extra=None):
    ds = _parser({"mode": "occupancy", "means": list(MEANS),
                  "stds": list(STDS), "clip": CLIP} if radar_norm else None,
                 [0.0, 0.0] if radar_norm else list(LEGACY_MEANS),
                 [1.0, 1.0] if radar_norm else list(LEGACY_STDS), extra=extra)
    return ds


def _scene_token(ds):
    scene, start = ds.index_mapping[0]
    return scene, ds.sample_tokens[scene][start]


def _cells(ds, nusc_radar, points):
    """The range-image cell of each synthetic return, same mapping as the merge."""
    xyz = points[[nusc_radar.COL_X, nusc_radar.COL_Y, nusc_radar.COL_Z], :].T
    row, col, depth = nusc_radar.spherical_cells(
        xyz, ds.sensor_img_H, ds.sensor_img_W, ds.sensor_fov_up,
        ds.sensor_fov_down, beam_elevations=ds.beam_elevations())
    return row, col, depth


# ---------------------------------------------------------------------------
# 1. occupied cells use the occupied moments, and extremes clip
# ---------------------------------------------------------------------------
def check_occupied_cells_and_clipping():
    nusc_radar = _radar_module()
    ds = _dataset()
    points = _synthetic_points(nusc_radar)
    _stub_radar(ds, nusc_radar, points)
    scene, token = _scene_token(ds)
    rcs, vel = ds._radar_images(scene, token)
    row, col, depth = _cells(ds, nusc_radar, points)
    assert len(set(zip(row.tolist(), col.tolist()))) == len(RETURNS), \
        "the synthetic returns share range-image cells: {}".format(
            list(zip(row.tolist(), col.tolist())))

    for i, (_az, _el, raw_rcs, raw_vel) in enumerate(RETURNS):
        r, c = int(row[i]), int(col[i])
        radial = float(nusc_radar.radial_velocity(
            points[[nusc_radar.COL_X, nusc_radar.COL_Y,
                    nusc_radar.COL_Z], i:i + 1].T,
            np.array([points[nusc_radar.COL_VX_COMP, i]]),
            np.array([points[nusc_radar.COL_VY_COMP, i]]),
            np.array([depth[i]]))[0])
        assert abs(radial - raw_vel) < 1e-3, (radial, raw_vel)
        assert np.isclose(rcs[r, c], _scale(raw_rcs, 0)), \
            "rcs cell {} of raw {} = {}, expected {}".format((r, c), raw_rcs,
                                                             rcs[r, c],
                                                             _scale(raw_rcs, 0))
        assert np.isclose(vel[r, c], _scale(raw_vel, 1)), \
            "velocity cell {} of raw {} = {}, expected {}".format(
                (r, c), raw_vel, vel[r, c], _scale(raw_vel, 1))

    # The extreme Doppler returns must sit exactly on the clip, not at 8-9 sigma.
    assert vel[int(row[0]), int(col[0])] == CLIP, \
        "raw +13 m/s is not clipped to +{}".format(CLIP)
    assert vel[int(row[1]), int(col[1])] == -CLIP, \
        "raw -13 m/s is not clipped to -{}".format(CLIP)
    # A return exactly at the occupied mean reads 0 sigma.
    assert abs(rcs[int(row[2]), int(col[2])]) < 1e-6, "rcs 8.56 should be 0"
    # Nothing anywhere exceeds the clip, on either channel.
    assert float(np.abs(rcs).max()) <= CLIP and float(np.abs(vel).max()) <= CLIP


# ---------------------------------------------------------------------------
# 2. occupancy is mask-driven: a return with rcs EXACTLY 0 is a hit
# ---------------------------------------------------------------------------
def check_zero_rcs_return_is_occupied():
    nusc_radar = _radar_module()
    ds = _dataset()
    points = _synthetic_points(nusc_radar)
    _stub_radar(ds, nusc_radar, points)
    scene, token = _scene_token(ds)
    rcs, vel = ds._radar_images(scene, token)
    row, col, _depth = _cells(ds, nusc_radar, points)
    r, c = int(row[1]), int(col[1])          # the return with rcs == 0.0
    assert float(points[nusc_radar.COL_RCS, 1]) == 0.0, "fixture changed"

    mask = ds._radar_project_merge([points])[2]
    assert mask[r, c] == 1.0, "the merge does not mark a rcs==0.0 return as " \
                              "occupied; occupancy would be value-driven"
    # Its rcs cell equals the background constant BY CONSTRUCTION, so it proves
    # nothing on its own; the velocity cell of the same return does.
    assert np.isclose(rcs[r, c], _background(0)), (rcs[r, c], _background(0))
    assert np.isclose(vel[r, c], -CLIP), \
        "the rcs==0.0 return's velocity cell reads {}, i.e. the background " \
        "{}: a value-driven mask would flatten real returns into empty cells".format(
            vel[r, c], _background(1))
    assert vel[r, c] != _background(1)


# ---------------------------------------------------------------------------
# 3. background cells hold the clipped (0 - mean) / std constant
# ---------------------------------------------------------------------------
def check_background_constant_everywhere_else():
    nusc_radar = _radar_module()
    ds = _dataset()
    points = _synthetic_points(nusc_radar)
    _stub_radar(ds, nusc_radar, points)
    scene, token = _scene_token(ds)
    rcs, vel = ds._radar_images(scene, token)
    occupied = ds._radar_project_merge([points])[2] > 0.0
    assert int(occupied.sum()) == len(RETURNS), (int(occupied.sum()),
                                                 len(RETURNS))

    bg_rcs, bg_vel = _background(0), _background(1)
    empty = ~occupied
    assert int(empty.sum()) > 0.9 * empty.size, "the fixture is not sparse"
    assert np.allclose(rcs[empty], bg_rcs), \
        "empty rcs cells are not the single background constant {}".format(bg_rcs)
    assert np.allclose(vel[empty], bg_vel), \
        "empty velocity cells are not the single background constant {}".format(
            bg_vel)
    # Values the config implies, computed independently of the parser.
    assert abs(bg_rcs - (0.0 - 8.56) / 7.50) < 1e-6, bg_rcs
    assert abs(bg_vel - (0.0 + 0.040) / 1.492) < 1e-6, bg_vel
    assert ds.radar_norm == {"mode": "occupancy", "means": list(MEANS),
                             "stds": list(STDS), "clip": CLIP}, ds.radar_norm
    # The appended constants must be the identity pair, or the stack-wide pass
    # would rescale what the parser already scaled.
    means = np.asarray(ds.sensor_img_means)
    stds = np.asarray(ds.sensor_img_stds)
    assert list(means[5:7]) == [0.0, 0.0] and list(stds[5:7]) == [1.0, 1.0], \
        (means[5:7], stds[5:7])


# ---------------------------------------------------------------------------
# 4. --radar-empty: one uniform constant, the same one a real run uses
# ---------------------------------------------------------------------------
def check_radar_empty_is_the_same_background():
    ds_empty = _dataset(extra={"radar_empty": True})
    scene, token = _scene_token(ds_empty)
    rcs, vel = ds_empty._radar_images(scene, token)
    assert rcs.shape == (ds_empty.sensor_img_H, ds_empty.sensor_img_W)
    assert rcs.dtype == np.float32 and vel.dtype == np.float32
    assert np.allclose(rcs, _background(0)), "radar-empty rcs is not uniform " \
                                             "on the background constant"
    assert np.allclose(vel, _background(1)), "radar-empty velocity is not " \
                                             "uniform on the background constant"

    nusc_radar = _radar_module()
    ds = _dataset()
    points = _synthetic_points(nusc_radar)
    _stub_radar(ds, nusc_radar, points)
    scene, token = _scene_token(ds)
    real_rcs, real_vel = ds._radar_images(scene, token)
    empty = ~(ds._radar_project_merge([points])[2] > 0.0)
    assert np.allclose(real_rcs[empty], rcs[empty]), \
        "--radar-empty and a real radar run disagree on empty rcs cells"
    assert np.allclose(real_vel[empty], vel[empty]), \
        "--radar-empty and a real radar run disagree on empty velocity cells"


# ---------------------------------------------------------------------------
# 5. no radar_norm => the legacy full-image path, untouched
# ---------------------------------------------------------------------------
def check_absent_radar_norm_is_legacy():
    nusc_radar = _radar_module()
    ds = _dataset(radar_norm=False)
    assert ds.radar_norm is None, ds.radar_norm
    points = _synthetic_points(nusc_radar)
    _stub_radar(ds, nusc_radar, points)
    scene, token = _scene_token(ds)

    # The scaling hook must hand back the very same array object.
    raster = ds._radar_project_merge([points])
    assert ds._radar_occupancy_scale(raster[0], raster[2], 0) is raster[0], \
        "radar_norm is absent but the radar channel was still scaled"
    assert ds._radar_occupancy_scale(raster[1], raster[2], 1) is raster[1], \
        "radar_norm is absent but the velocity channel was still scaled"
    assert ds._radar_occupancy_background(0) == 0.0, \
        "without radar_norm an empty cell must stay raw 0, normalised later"

    rcs, vel = ds._radar_images(scene, token)
    legacy_rcs, legacy_vel, legacy_mask = nusc_radar.project_radar(
        points, ds.sensor_img_H, ds.sensor_img_W, ds.sensor_fov_up,
        ds.sensor_fov_down, beam_elevations=ds.beam_elevations())
    np.testing.assert_array_equal(rcs, legacy_rcs)
    np.testing.assert_array_equal(vel, legacy_vel)
    np.testing.assert_array_equal(legacy_mask, raster[2])
    # And the constants that DO normalise it are the full-image pair.
    assert np.allclose(np.asarray(ds.sensor_img_means)[5:7], LEGACY_MEANS), \
        np.asarray(ds.sensor_img_means)[5:7]
    assert np.allclose(np.asarray(ds.sensor_img_stds)[5:7], LEGACY_STDS), \
        np.asarray(ds.sensor_img_stds)[5:7]
    # `_radar_images` returns the RAW raster; the stack-wide pass normalises it
    # afterwards.  On the legacy path that pass divides by the FULL-IMAGE std, so
    # an extreme Doppler reaches far beyond a few sigma -- exactly the impulse the
    # occupancy mode removes.  Assert that signature is still here.
    sigma = np.abs(legacy_vel - LEGACY_MEANS[1]) / LEGACY_STDS[1]
    assert float(sigma.max()) > 20.0, float(sigma.max())
    assert float(np.abs(legacy_vel).max()) > 0.0, "fixture has no radar"


# ---------------------------------------------------------------------------
# 6. augmentation still moves the radar with the transform, within the clip
# ---------------------------------------------------------------------------
def check_augmentation_parity_survives_scaling():
    nusc_radar = _radar_module()
    ds = _dataset()
    points = _synthetic_points(nusc_radar)
    _stub_radar(ds, nusc_radar, points)
    scene, token = _scene_token(ds)
    plain_rcs, plain_vel = ds._radar_images(scene, token)
    aug = {"DA": True, "flip_sign": -1.0, "jitter": (0.0, 0.0, 0.0)}
    aug_rcs, aug_vel = ds._radar_images(scene, token, aug=aug)

    assert not np.array_equal(plain_rcs, aug_rcs), \
        "radar did not follow the augmentation"
    assert not np.array_equal(plain_vel, aug_vel), \
        "radar velocity did not follow the augmentation"
    # A y-flip mirrors the azimuths, so each return must appear in the cell of
    # its mirrored position -- i.e. the transform is applied to the RETURNS, not
    # to the raster, exactly as for lidar.
    flipped = points.copy()
    flipped[nusc_radar.COL_Y, :] = -flipped[nusc_radar.COL_Y, :]
    flipped[nusc_radar.COL_VY_COMP, :] = -flipped[nusc_radar.COL_VY_COMP, :]
    row, col, _d = _cells(ds, nusc_radar, flipped)
    for i, (_az, _el, raw_rcs, raw_vel) in enumerate(RETURNS):
        r, c = int(row[i]), int(col[i])
        assert np.isclose(aug_rcs[r, c], _scale(raw_rcs, 0)), (
            "augmented rcs cell {} is not the scaled value of its return".format(
                (r, c)))
        assert np.isclose(aug_vel[r, c], _scale(raw_vel, 1)), (
            "augmented velocity cell {} is not the scaled value of its "
            "return".format((r, c)))
    assert float(np.abs(aug_rcs).max()) <= CLIP
    assert float(np.abs(aug_vel).max()) <= CLIP


# ---------------------------------------------------------------------------
# 7. bad radar_norm blocks are refused, and end mode ignores them
# ---------------------------------------------------------------------------
def check_radar_norm_validation():
    for bad, needle in (
        ({"mode": "image", "means": list(MEANS), "stds": list(STDS)},
         "mode"),
        ({"mode": "occupancy", "means": [8.56], "stds": list(STDS)}, "2 means"),
        ({"mode": "occupancy", "means": list(MEANS), "stds": [7.50, 0.0]},
         "stds must all be > 0"),
        ({"mode": "occupancy", "means": list(MEANS), "stds": list(STDS),
          "clip": 0.0}, "clip must be > 0"),
    ):
        try:
            _parser(bad, [0.0, 0.0], [1.0, 1.0])
        except ValueError as exc:
            assert needle in str(exc), "{} -> {}".format(bad, exc)
        else:
            raise AssertionError("radar_norm {} accepted".format(bad))

    # A radar_mode=end config carries the block but must not use it.  End mode
    # keeps the input at five channels, so no radar constants are appended.
    ds = _parser({"mode": "occupancy", "means": list(MEANS),
                  "stds": list(STDS), "clip": CLIP},
                 [], [], extra={"radar_mode": "end",
                                "radar_end_dim": _radar_module().RADAR_END_DIM})
    assert ds.radar_norm is None, "end mode adopted sensor.radar_norm"


def main():
    if os.path.isdir(TMP):
        shutil.rmtree(TMP)
    RP.build_fixture(TMP, frames=2)

    check("occupied cells use the occupied moments and clip at +/-clip",
          check_occupied_cells_and_clipping)
    check("a return with rcs EXACTLY 0.0 counts as occupied",
          check_zero_rcs_return_is_occupied)
    check("background cells hold the clipped (0 - mean) / std constant",
          check_background_constant_everywhere_else)
    check("--radar-empty writes the same background constant as a radar run",
          check_radar_empty_is_the_same_background)
    check("absent radar_norm keeps the legacy full-image path byte-for-byte",
          check_absent_radar_norm_is_legacy)
    check("augmentation still moves the radar raster, within the clip",
          check_augmentation_parity_survives_scaling)
    check("bad radar_norm blocks are refused; end mode ignores them",
          check_radar_norm_validation)

    if FAILED:
        print("\nRADAR-NORM OCCUPANCY TESTS FAILED: {}".format(
            ", ".join(FAILED)))
        return 1
    print("\nRADAR-NORM OCCUPANCY TESTS OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
