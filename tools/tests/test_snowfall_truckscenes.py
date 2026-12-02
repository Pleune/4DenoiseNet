#!/usr/bin/env python3
# This file is covered by the LICENSE file in the root of this project.
"""Defend ``tools/make_snowfall_truckscenes.py`` on a fixture, then on real data.

The fixture half runs IN-PROCESS (one simulator handle, one particle cache) and
proves:

* the elevation-derived channel axis has exactly as many beams as the calibration
  -- that axis is what ``augment()`` iterates over, so a wrong beam count
  augments the wrong number of channels;
* the mirror is keyed by SAMPLE TOKEN and only for the chosen LiDAR channel: a
  radar keyframe and a LiDAR sweep present in the same tables must produce no
  sidecar, because ``dataset.nuscenes.parser`` looks files up by token and would
  otherwise attach snow to a cloud nobody reads;
* ``<token>.snow.labels.bin`` is one uint8 per OUTPUT point holding only the two
  raw ids the task knows (1 clean, 32 synthetic snow).  Snow is the REPLACED
  rows only: an attenuated row is a real return with an intensity edit, so it
  keeps raw 1.  The file agrees row for row with the sidecar's 0/1/2 simulator
  marks (``raw == 32`` <-> ``mark == 2``);
* ego returns and beyond-range returns survive untouched: same coordinates, same
  clean label, and ``n_output == n_input`` -- dropping them would renumber every
  other row and break ``dataset.nuscenes.sidecar.reconstruct()``;
* the round trip through the PRODUCTION reader reproduces the augmented cloud,
  and its ``source_checksum`` accepts the fixture scan and rejects a *different*
  scan of the same length -- the exact stale-pair failure mode;
* the same seed yields byte-identical sidecars, a different seed does not.

The real half (``--limit 2`` keyframes of v1.2-trainval) SKIPS when the download
or a warm particle cache is absent, so ``run_all.py`` stays green on a machine
without either.  Override the location with ``TRUCKSCENES_ROOT=...``.

Fixture beams are 12 lines at 7 deg pitch and the particle sets live in a cache
under the work dir: the production cache keys combo directories by snowfall rate
and velocity only (``tools/snowfall_particles.py:132``) and rebuilds on a beam
count mismatch, so a small-beam fixture must never share it.
"""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import yaml

import _common as C

for _path in (C.TRAIN, C.SEMANTIC):
    if _path not in sys.path:
        sys.path.insert(0, _path)
if C.REPO not in [p for p in sys.path if p.endswith("tools")]:
    sys.path.insert(0, os.path.join(C.REPO, "tools"))

from dataset.mantruckscenes import metadata as ts_meta   # noqa: E402
from dataset.mantruckscenes import pcd as ts_pcd         # noqa: E402
from dataset.nuscenes import sidecar as nsc_sidecar      # noqa: E402

import make_snowfall_nuscenes as nsc                     # noqa: E402
import make_snowfall_truckscenes as tst                  # noqa: E402
import snowfall_particles                                # noqa: E402
import snowfall_sidecar                                  # noqa: E402

TOOL = os.path.join(C.REPO, "tools", "make_snowfall_truckscenes.py")
VERSION = "v1.2-trainval"
ENV_VAR = "TRUCKSCENES_ROOT"
DEFAULT_ROOT = tst.DEFAULT_ROOT
CLEAN = tst.CLEAN_RAW_ID            # 1
SNOW = tst.SNOW_RAW_ID              # 32
LIDAR_FIELDS = ("x", "y", "z", "intensity", "timestamp")
PRIMARY = tst.CANONICAL_CHANNEL     # LIDAR_TOP_FRONT
SECOND = "LIDAR_TOP_LEFT"
RADAR = ts_meta.RADAR_CHANNELS[0]
SCENE = "scene-fixture-1"
# 12 beams at 7 deg: separated by far more than DEFAULT_LINE_TOLERANCE (0.75),
# so the fixture's measured beam count is exactly this length, and small enough
# that building its particle sets costs seconds rather than minutes.
FIXTURE_BEAMS = [-40.0, -33.0, -26.0, -19.0, -12.0, -5.0, -2.8,
                 4.0, 11.0, 18.0, 25.0, 32.0]
# Road plane height; its elevation (~-2.8 deg) is merged into a beam on purpose.
ROAD_Z = -1.85
TEST_CACHE = os.path.join(C.WORK, "ts_snow_test_cache")

FAILED = []


def check(fn):
    try:
        fn()
    except Exception as exc:  # noqa: BLE001 - a failing check is the report
        FAILED.append("%s: %s" % (fn.__name__, exc))


# ------------------------------------------------------------- fixture cloud

def make_cloud(rng, lines, *, per_beam=60, ground=800, azimuth_span=2.0 * np.pi):
    """Synthetic roof-LiDAR scan: beam ladder + road + ego shell + 2 far points.

    Road returns are drawn at 35..40 m so their elevation lands inside one beam
    line instead of inventing a 13th one, and their count is fixed -- the
    checksum check below needs two scans of identical length.  Everything but
    the two far points sits inside the simulator's 120 m range.
    """
    rows = []
    for elevation in lines:
        azimuth = rng.uniform(0.0, azimuth_span, per_beam)
        radius = rng.uniform(3.0, 45.0, per_beam)
        tilt = np.radians(elevation) + rng.normal(0.0, 0.05, per_beam)
        rows.append(np.column_stack([
            radius * np.cos(tilt) * np.cos(azimuth),
            radius * np.cos(tilt) * np.sin(azimuth),
            radius * np.sin(tilt)]))
    angle = rng.uniform(0.0, 2.0 * np.pi, ground)
    radius = rng.uniform(35.0, 40.0, ground)
    rows.append(np.column_stack([
        radius * np.cos(angle), radius * np.sin(angle),
        ROAD_Z + rng.normal(0.0, 0.04, ground)]))
    # Ego returns: a tight shell around the sensor (few enough points that they
    # cannot form a beam line of their own).
    ego = rng.normal(0.0, 1.0, (20, 3))
    ego *= rng.uniform(0.25, 0.6, (20, 1)) / np.maximum(
        np.linalg.norm(ego, axis=1, keepdims=True), 1e-6)
    rows.append(ego)
    rows.append(np.array([[150.0, 0.0, 0.0], [-145.0, 0.0, 1.0]], dtype=np.float32))
    xyz = np.vstack(rows).astype(np.float32)
    intensity = np.full(xyz.shape[0], 0.3, dtype=np.float32)
    timestamp = np.arange(xyz.shape[0], dtype=np.float32)
    return np.column_stack([xyz, intensity, timestamp])


def ego_and_far_indices(cloud):
    distance = np.linalg.norm(cloud[:, :3], axis=1)
    return (np.where(distance < tst.DEFAULT_EGO_RADIUS)[0],
            np.where(distance >= tst.SIM_MAX_RANGE)[0])


# ------------------------------------------------------------ fixture tables

def write_fixture(root, *, version=VERSION, samples=2, lines=FIXTURE_BEAMS):
    """Miniature TruckScenes tree: 2 LiDAR channels, 1 radar channel, 1 sweep.

    Ego poses and LiDAR extrinsics are identity, so sensor coordinates equal ego
    coordinates -- this fixture defends the token keying and the label/column
    contract, not the geometry (``test_truckscenes_registration`` covers that).
    """
    meta = os.path.join(root, version)
    os.makedirs(meta, exist_ok=True)
    os.makedirs(os.path.join(root, "samples"), exist_ok=True)

    def dump(name, rows):
        with open(os.path.join(meta, name + ".json"), "w") as handle:
            json.dump(rows, handle)

    sensors, calibrated, data = [], [], []
    for channel in (PRIMARY, SECOND, RADAR):
        sensors.append({"token": "sen_" + channel, "channel": channel,
                        "modality": "radar" if channel == RADAR else "lidar"})
        calibrated.append({"token": "cal_" + channel, "sensor_token": "sen_" + channel,
                           "translation": [0.0, 0.0, 0.0],
                           "rotation": [1.0, 0.0, 0.0, 0.0],
                           "camera_intrinsic": []})
    dump("sensor", sensors)
    dump("calibrated_sensor", calibrated)
    dump("ego_pose", [{"token": "pose_0", "timestamp": 1500000000000000,
                       "translation": [0.0, 0.0, 0.0],
                       "rotation": [1.0, 0.0, 0.0, 0.0]}])
    dump("weather_annotation", [{"token": "wa0", "wind_speed": 3.0,
                                 "wind_direction": 9.0, "precipitation": 1.5,
                                 "temperature": -2.0}])
    dump("scene", [{"token": "sc0", "name": SCENE,
                    "description": "weather.snow;area.highway;daytime.noon",
                    "log_token": "", "nbr_samples": samples,
                    "first_sample_token": "s0",
                    "last_sample_token": "s%d" % (samples - 1),
                    "weather_annotation_token": "wa0"}])
    dump("sample", [{"token": "s%d" % index, "scene_token": "sc0",
                     "timestamp": 1500000000000000 + index * 100000000,
                     "prev": "s%d" % (index - 1) if index else "",
                     "next": "s%d" % (index + 1) if index + 1 < samples else "",
                     "ego_pose_token": "pose_0"} for index in range(samples)])

    rng = np.random.default_rng(1234)
    for index in range(samples):
        token = "s%d" % index
        for channel in (PRIMARY, SECOND, RADAR):
            # The roof unit sees the whole circle; the side unit is a wedge, so
            # the coverage ranking has a real ordering to defend.
            span = 2.0 * np.pi if channel == PRIMARY else 0.7 * np.pi
            path = os.path.join("samples", "%s_%s.pcd" % (token, channel))
            ts_pcd.write_pcd(os.path.join(root, path),
                             make_cloud(rng, lines, azimuth_span=span), LIDAR_FIELDS)
            data.append({"token": "sd_%s_%s" % (token, channel),
                         "sample_token": token, "ego_pose_token": "pose_0",
                         "calibrated_sensor_token": "cal_" + channel,
                         "timestamp": 1500000000000000 + index * 100000000,
                         "fileformat": "pcd", "is_key_frame": True,
                         "height": 1, "width": 1, "filename": path,
                         "prev": "", "next": ""})
        # A non-key frame sweep of the primary channel: the mirror is keyframes
        # only, so this token must never appear in the output tree.
        data.append({"token": "sd_sweep", "sample_token": "s0",
                     "ego_pose_token": "pose_0",
                     "calibrated_sensor_token": "cal_" + PRIMARY,
                     "timestamp": 1500000000500000, "fileformat": "pcd",
                     "is_key_frame": False, "height": 1, "width": 1,
                     "filename": "samples/s0_%s.pcd" % PRIMARY,
                     "prev": "", "next": ""})
    dump("sample_data", data)
    return root


# ------------------------------------------------------- in-process converter

def build_case(root, out):
    """Fixture tree + measured beams + calibration + particle sets + simulator."""
    write_fixture(root)
    db = ts_meta.TruckScenes(root, version=VERSION)
    jobs = tst.iter_keyframes(db, [SCENE], PRIMARY)
    elevations = []
    for _scene, _token, path in jobs:
        scan, _meta = tst.read_scan(path)
        elevations.append(tst.elevation_deg(scan[:, :3]))
    lines = tst.beam_lines(np.concatenate(elevations), tst.DEFAULT_LINE_TOLERANCE,
                           tst.DEFAULT_MIN_LINE_POINTS)
    assert len(lines) == len(FIXTURE_BEAMS), (len(lines), lines)
    calib = os.path.join(out, "calib.yaml")
    tst.write_calibration(calib, lines, channel=PRIMARY, beam_pitch_deg=7.0)
    os.makedirs(TEST_CACHE, exist_ok=True)
    combos = snowfall_particles.ensure_all(cache_dir=TEST_CACHE, seed=7,
                                          force=False, verbose=False,
                                          num_lasers=len(lines))
    sim = tst.setup_simulator(calib)
    scan, _meta = tst.read_scan(jobs[0][2])
    ground_height = tst.estimate_ground_height(scan[:, :3])
    tst.apply_ground_band(ground_height)
    return {"db": db, "jobs": jobs, "lines": lines, "calib": calib,
            "combos": combos, "sim": sim, "ground_height": ground_height}


def job_args(case, scene, token, path, out_root, *, seed=7):
    return {"scan_path": path, "out_root": out_root, "scene": scene,
            "sample_token": token, "combos": case["combos"], "seed": seed,
            "noise_floor": tst.DEFAULT_NOISE_FLOOR, "force": False,
            "calib": case["calib"], "lines": case["lines"], "channel": PRIMARY,
            "ego_radius": tst.DEFAULT_EGO_RADIUS,
            "ground_height": case["ground_height"], "ground_threshold": False,
            "sim": case["sim"]}


def convert(case, out_root, *, seed=7, limit=1):
    """Augment the first ``limit`` fixture keyframes into ``out_root``."""
    records = []
    for scene, token, path in case["jobs"][:limit]:
        records.append(tst._process_one_impl(job_args(case, scene, token, path,
                                                     out_root, seed=seed)))
    return records


def with_channel(scan4):
    """The 5-column view ``reconstruct()`` writes its channel column into."""
    return np.column_stack([scan4, np.zeros(scan4.shape[0], np.float32)])


def scan_of(case, token):
    record = case["db"].keyframes[token][PRIMARY]
    scan, _meta = tst.read_scan(case["db"].data_path(record["filename"]))
    return scan


def pairs(out_root):
    """``{sample_token: (npz, labels)}`` in the mirror tree."""
    found = {}
    base = os.path.join(out_root, "snowfall")
    for scene in os.listdir(base) if os.path.isdir(base) else []:
        for name in os.listdir(os.path.join(base, scene)):
            if name.endswith(".snow.npz"):
                token = name[:-len(".snow.npz")]
                found[token] = (os.path.join(base, scene, name),
                                os.path.join(base, scene,
                                             token + ".snow.labels.bin"))
    return found


def run_cli(argv):
    """Run the converter's ``main`` with stdout captured."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = tst.main(argv)
    return code, buffer.getvalue()


# ------------------------------------------------------------------- checks

def beam_axis_matches_the_calibration():
    """Measured beam count equals the calibration's beam count."""
    with tempfile.TemporaryDirectory(prefix="ts_snow_fix") as root, \
            tempfile.TemporaryDirectory(prefix="ts_snow_out") as out:
        case = build_case(root, out)
        with open(case["calib"]) as handle:
            calib = yaml.safe_load(handle)
        assert len(calib["lasers"]) == len(case["lines"]), calib["lasers"][:3]
        # Ground returns were absorbed into a beam, not counted as a 13th one.
        assert len(case["lines"]) == len(FIXTURE_BEAMS)


def channel_measurement_picks_the_roof_unit():
    """Coverage ranking prefers the canonical roof lidar and ignores radar."""
    with tempfile.TemporaryDirectory(prefix="ts_snow_fix") as root:
        write_fixture(root)
        db = ts_meta.TruckScenes(root, version=VERSION)
        choice = tst.select_primary_channel(db, [SCENE])
        assert choice["channel"] == PRIMARY, choice
        assert RADAR not in choice["coverage"], list(choice["coverage"])
        assert choice["coverage"][SECOND]["azimuth_bins"] < \
            choice["coverage"][PRIMARY]["azimuth_bins"], choice["coverage"]
        assert [token for _s, token, _p in
                tst.iter_keyframes(db, [SCENE], PRIMARY)] == ["s0", "s1"]


def converter_writes_token_keyed_mirror():
    """Only the chosen channel's keyframes get a sidecar pair, keyed by token."""
    with tempfile.TemporaryDirectory(prefix="ts_snow_fix") as root, \
            tempfile.TemporaryDirectory(prefix="ts_snow_out") as out:
        case = build_case(root, out)
        convert(case, out, limit=1)
        found = pairs(out)
        assert list(found) == ["s0"], found
        assert os.path.getsize(found["s0"][1]) > 0
        assert os.path.isfile(os.path.join(out, "snowfall", SCENE,
                                           "s0.snow.labels.bin"))


def labels_match_the_sidecar_marks():
    """One uint8 per OUTPUT point: raw 1 and raw 32 only, agreeing with the npz.

    raw 32 is exactly the sidecar's REPLACED (mark 2) rows.  The ATTENUATED
    (mark 1) rows are real returns whose intensity was lowered with xyz kept,
    so they stay raw 1 -- labeling them snow would teach the network to delete
    real geometry from a cloud it is given without any intensity channel.
    """
    with tempfile.TemporaryDirectory(prefix="ts_snow_fix") as root, \
            tempfile.TemporaryDirectory(prefix="ts_snow_out") as out:
        case = build_case(root, out)
        record = convert(case, out, limit=1)[0]
        npz, labels_path = pairs(out)["s0"]
        info = snowfall_sidecar.summary(npz)
        raw = np.fromfile(labels_path, dtype=np.uint8)
        assert raw.dtype == np.uint8 and raw.shape[0] == info["n_output"], \
            (raw.shape, info)
        assert set(np.unique(raw)) <= {CLEAN, SNOW}, np.unique(raw)
        assert int((raw == SNOW).sum()) > 0, "no snow applied"
        assert int((raw == SNOW).sum()) == info["replaced"], \
            ("snow labels must equal the REPLACED count", raw, info)
        # labels.bin carries the TASK's raw ids, the npz the simulator's 0/1/2
        # marks; the two must describe the same rows.
        with np.load(npz) as data:
            marks, index = data["label"], data["idx"]
        assert np.array_equal(raw == SNOW, marks == 2)
        assert np.array_equal(raw == CLEAN, marks != 2)
        assert (raw[marks == 1] == CLEAN).all(), \
            "an ATTENUATED row was labelled snow instead of staying clean"
        assert int(index[-1]) < info["n_input"]
        assert record["snow_labels"] == int((raw == SNOW).sum())


def reconstruct_round_trip_matches_augmented():
    """The production reader rebuilds the augmented cloud from the raw scan."""
    with tempfile.TemporaryDirectory(prefix="ts_snow_fix") as root, \
            tempfile.TemporaryDirectory(prefix="ts_snow_out") as out:
        case = build_case(root, out)
        convert(case, out, limit=1)
        npz, _labels = pairs(out)["s0"]
        scan4 = scan_of(case, "s0")
        scan5 = with_channel(scan4)
        augmented, label = nsc_sidecar.reconstruct(scan5, sidecar_file=npz)
        assert augmented.shape[0] == label.shape[0] > 0
        assert nsc_sidecar.snow_mask(label).any()
        index, _mark, intensity, xyz, n_input, checksum = nsc_sidecar.load("", npz)
        assert n_input == scan4.shape[0]
        assert checksum == nsc_sidecar._scan_checksum(scan5)
        untouched = label == 0
        assert np.allclose(augmented[untouched, :3], scan5[index[untouched], :3])
        assert np.allclose(augmented[label == 2, :3], xyz)
        assert np.array_equal(augmented[:, 3], intensity)


def wrong_scan_is_rejected():
    """source_checksum rejects a different scan of the same length."""
    with tempfile.TemporaryDirectory(prefix="ts_snow_fix") as root, \
            tempfile.TemporaryDirectory(prefix="ts_snow_out") as out:
        case = build_case(root, out)
        convert(case, out, limit=1)
        npz, _labels = pairs(out)["s0"]
        own, other = scan_of(case, "s0"), scan_of(case, "s1")
        assert own.shape == other.shape, (own.shape, other.shape)  # silent case
        nsc_sidecar.reconstruct(with_channel(own), sidecar_file=npz)
        try:
            nsc_sidecar.reconstruct(with_channel(other), sidecar_file=npz)
        except nsc_sidecar.SidecarError as error:
            assert "checksum" in str(error), error
        else:
            raise AssertionError("a different scan of the same length was accepted")


def ego_and_far_returns_pass_through():
    """Ego shell and beyond-range returns keep position and clean label."""
    with tempfile.TemporaryDirectory(prefix="ts_snow_fix") as root, \
            tempfile.TemporaryDirectory(prefix="ts_snow_out") as out:
        case = build_case(root, out)
        record = convert(case, out, limit=1)[0]
        cloud, _meta = ts_pcd.read_pcd(
            case["db"].data_path(case["db"].keyframes["s0"][PRIMARY]["filename"]),
            fields=LIDAR_FIELDS)
        ego, far = ego_and_far_indices(cloud)
        assert ego.size == record["n_ego_masked"] > 0, (ego.size, record)
        assert far.size == record["n_far_masked"] >= 1, (far.size, record)
        scan5 = with_channel(scan_of(case, "s0"))
        augmented, label = nsc_sidecar.reconstruct(scan5, sidecar_file=npz)
        index, _mark, _i, _xyz, _n, _c = nsc_sidecar.load("", npz)
        position = {int(row): i for i, row in enumerate(index)}
        for raw_index in list(ego) + list(far):
            row = position.get(raw_index)
            assert row is not None, "masked point %d vanished" % raw_index
            assert label[row] == 0, "masked point %d was augmented" % raw_index
            assert np.allclose(augmented[row, :3], scan5[raw_index, :3])
        # Nothing dropped: masked rows stay in the cloud, replaced rows become
        # particles one for one.
        assert record["n_output"] == record["n_input"], record


def seed_is_reproducible():
    """Same seed -> identical sidecars; a different seed does not."""
    with tempfile.TemporaryDirectory(prefix="ts_snow_fix") as root, \
            tempfile.TemporaryDirectory(prefix="ts_snow_a") as a, \
            tempfile.TemporaryDirectory(prefix="ts_snow_b") as b, \
            tempfile.TemporaryDirectory(prefix="ts_snow_c") as c:
        case = build_case(root, out=a)
        convert(case, a, seed=7)
        convert(case, b, seed=7)
        convert(case, c, seed=8)
        arrays = {}
        for name, out in (("a", a), ("b", b), ("c", c)):
            with np.load(pairs(out)["s0"][0]) as data:
                arrays[name] = {key: np.asarray(data[key]) for key in data.files}
        assert set(arrays["a"]) == set(arrays["b"])
        for key in arrays["a"]:
            assert np.array_equal(arrays["a"][key], arrays["b"][key]), key
        changed = [key for key in arrays["a"]
                   if not np.array_equal(arrays["a"][key], arrays["c"][key])]
        assert changed, "seed 7 and seed 8 produced identical sidecars"


def cli_report_records_masks_and_snow():
    """``--report`` carries channel, label ids, masks and snow counts."""
    with tempfile.TemporaryDirectory(prefix="ts_snow_fix") as root, \
            tempfile.TemporaryDirectory(prefix="ts_snow_out") as out:
        build_case(root, out)                      # warms TEST_CACHE
        report = os.path.join(out, "report.json")
        code, stdout = run_cli(["--root", root, "--version", VERSION,
                               "--scene", SCENE, "--out-root", out,
                               "--calib", os.path.join(out, "cli-calib.yaml"),
                               "--cache-dir", TEST_CACHE, "--seed", "7",
                               "--jobs", "1", "--limit", "1",
                               "--report", report, "--progress", "off"])
        assert code == 0, stdout
        assert "primary LiDAR channel: " + PRIMARY in stdout
        with open(report) as handle:
            data = json.load(handle)
        assert data["channel"] == PRIMARY and data["num_lasers"] == len(FIXTURE_BEAMS)
        assert data["clean_label_id"] == CLEAN and data["snow_label_id"] == SNOW
        rows = [row for row in data["records"] if not row.get("skipped")]
        assert len(rows) == 1 and rows[0]["sample_token"] == "s0", rows
        row = rows[0]
        assert row["n_ego_masked"] > 0 and row["n_far_masked"] >= 1, row
        # snow labels are the REPLACED rows only; attenuated rows stay clean
        assert row["snow_labels"] == row["replaced"] > 0, row
        assert row["clean_labels"] == row["n_output"] - row["replaced"], row
        assert row["clean_labels"] > 0 and row["n_output"] == row["n_input"], row


# ----------------------------------------------------------------- real data

def find_root():
    root = os.environ.get(ENV_VAR, DEFAULT_ROOT)
    if not os.path.isfile(os.path.join(root, VERSION, "scene.json")):
        return None
    return root


def committed_beam_count():
    """Beam count the committed TruckScenes calibration declares (None if absent)."""
    if not os.path.isfile(tst.DEFAULT_CALIB):
        return None
    with open(tst.DEFAULT_CALIB) as handle:
        calib = yaml.safe_load(handle)
    return int(calib.get("num_lasers") or len(calib.get("lasers", [])))


def cached_beam_counts(cache):
    """Beam counts a warm cache can serve (``COMPLETE`` holds ``num_lasers=``)."""
    counts = set()
    if not os.path.isdir(cache):
        return counts
    for name in os.listdir(cache):
        complete = os.path.join(cache, name, "COMPLETE")
        if not os.path.isfile(complete):
            continue
        with open(complete) as handle:
            for line in handle:
                if line.startswith("num_lasers="):
                    counts.add(int(line.split("=", 1)[1]))
    return counts


def real_data_smoke():
    """Two real trainval keyframes through the CLI: sidecars read back."""
    root = find_root()
    if root is None:
        print("real data: SKIP (no %s/%s metadata)" % (root, VERSION))
        return
    needed = committed_beam_count()
    served = cached_beam_counts(tst.DEFAULT_CACHE)
    if needed is None or needed not in served:
        print("real data: SKIP (particle cache %s serves beam counts %s; the "
              "committed calibration needs %s, and rebuilding its combo sets "
              "would dominate the runtime)"
              % (tst.DEFAULT_CACHE, sorted(served), needed))
        return
    out = os.path.join(C.WORK, "ts_snow_real")
    os.makedirs(out, exist_ok=True)
    started = time.time()
    cmd = [sys.executable, TOOL, "--root", root, "--version", VERSION,
           "--out-root", out, "--seed", "3", "--jobs", "1", "--limit", "2",
           "--calib", os.path.join(out, "calib.yaml"), "--progress", "off"]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [C.STUB, C.TRAIN, C.SEMANTIC, os.path.join(C.REPO, "tools")])
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env,
                          cwd=C.SEMANTIC, timeout=900)
    elapsed = time.time() - started
    if proc.returncode != 0:
        raise AssertionError("converter exited %d\n%s" % (proc.returncode,
                                                          proc.stdout + proc.stderr))
    assert "primary LiDAR channel: " + PRIMARY in proc.stdout
    found = pairs(out)
    assert len(found) == 2, found
    db = ts_meta.TruckScenes(root, version=VERSION)
    total_in = total_snow = 0
    for token, (npz, labels_path) in sorted(found.items()):
        info = snowfall_sidecar.summary(npz)
        raw = np.fromfile(labels_path, dtype=np.uint8)
        assert raw.shape[0] == info["n_output"], (token, raw.shape, info)
        assert set(np.unique(raw)) <= {CLEAN, SNOW}, np.unique(raw)
        assert info["replaced"] + info["attenuated"] > 0, info
        # snow LABELS are the replaced rows only (attenuated stays clean)
        assert int((raw == SNOW).sum()) == info["replaced"], (token, info, raw)
        _aug, label = nsc_sidecar.reconstruct(with_channel(scan_of_key(db, token)),
                                             sidecar_file=npz)
        assert nsc_sidecar.snow_mask(label).any(), token
        total_in += info["n_input"]
        total_snow += int((raw == SNOW).sum())
    print("real data: 2 keyframes, %d points, %.1f%% snow-labelled, %.1f s"
          % (total_in, 100.0 * total_snow / max(total_in, 1), elapsed))
    assert elapsed < 120.0, elapsed


def scan_of_key(db, token):
    record = db.keyframes[token][PRIMARY]
    scan, _meta = tst.read_scan(db.data_path(record["filename"]))
    return scan


def main() -> int:
    check(beam_axis_matches_the_calibration)
    check(channel_measurement_picks_the_roof_unit)
    check(converter_writes_token_keyed_mirror)
    check(labels_match_the_sidecar_marks)
    check(reconstruct_round_trip_matches_augmented)
    check(wrong_scan_is_rejected)
    check(ego_and_far_returns_pass_through)
    check(seed_is_reproducible)
    check(cli_report_records_masks_and_snow)
    check(real_data_smoke)
    if FAILED:
        for line in FAILED:
            print("FAIL " + line)
        return 1
    print("OK snowfall_truckscenes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
