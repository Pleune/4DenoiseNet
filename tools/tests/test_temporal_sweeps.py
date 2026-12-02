#!/usr/bin/env python3
"""Temporal adjacency of the pre-frame: sweeps, keyframe parity, and `none`.

``FourDenoiseNet.forward(x, pre_x)`` pairs every scan with one earlier scan.
The published paper pairs CONSECUTIVE ~10 Hz scans (dt ~ 0.1 s); a nuScenes
keyframe is 2 Hz, so pairing keyframe-with-keyframe hands the temporal branch
a frame that is ~0.5 s and several metres away.  ``files.temporal_source:
sweep`` fixes that by using the nearest raw ``sweeps/LIDAR_TOP`` scan strictly
before the keyframe (~50 ms on v1.0-trainval), and ``files.temporal_mode:
none`` is the Table III ablation (feed the scan as its own pre-frame).

What this pins down:

1. ``keyframe`` -- the default -- is UNCHANGED: previous keyframe, dt exactly
   the keyframe spacing, self-duplicate only at scene start;
2. ``sweep`` pre-frames are strictly earlier AND strictly closer than the
   keyframe predecessor, read through sample_data.json (no filename guessing);
3. a scene's first keyframe has no sweep, so ``sweep`` falls back to today's
   self-duplicate instead of crashing or reaching into the previous scene;
4. ``temporal_mode: none`` makes the pre tensor EQUAL the current tensor;
5. snowfall parity: a raw sweep gets the OWNING keyframe's snow points appended,
   so a snow run does not train on a clean pre-frame;
6. the plumbing: make_run_configs.py and pipeline.sh reach ``files:``.
7. against the real download: sweep dt really is far below the keyframe dt.
"""
import json
import os
import subprocess
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import REPO, SEMANTIC, STUB, TRAIN, WORK  # noqa: E402
# Reused rather than duplicated: it already writes spec-exact sidecars through
# tools/snowfall_sidecar, and it is root-agnostic.
from test_snowfall_dataset import build_sidecars  # noqa: E402

if STUB not in sys.path:
    sys.path.insert(0, STUB)
if TRAIN not in sys.path:
    sys.path.insert(0, TRAIN)

os.chdir(SEMANTIC)
sys.path.insert(0, SEMANTIC)

from dataset.nuscenes import sidecar as sc  # noqa: E402
from dataset.nuscenes.parser import lidar_sweep_index  # noqa: E402

FIXTURE = os.path.join(WORK, "synth_temporal")
VERSION = "v1.0-mini"
SCENES = ["scene-0001", "scene-0002"]
SWEEP_DIR = os.path.join(FIXTURE, "sweeps", "LIDAR_TOP")

# The fixture's own clock: keyframes 2 Hz, sweeps 20 Hz (microseconds, like
# real nuScenes).  Asserting against these numbers is what makes a pairing that
# silently fell back to the keyframe fail.
KEYFRAME_DT = 500000
SWEEP_DT = 50000


def make_fixture():
    """A fixture WITH sweeps; run_all's default fixture has none (--sweeps 0)."""
    script = os.path.join(REPO, "tools", "make_synthetic_nuscenes.py")
    subprocess.run([sys.executable, script, "--out", FIXTURE,
                    "--version", VERSION, "--scenes", "2", "--frames", "3",
                    "--points", "3000", "--sweeps", "2",
                    "--synthetic-snow-scene", "0"],
                   check=True, capture_output=True, text=True)
    assert os.path.isdir(SWEEP_DIR), SWEEP_DIR
    n = len([f for f in os.listdir(SWEEP_DIR) if f.endswith(".pcd.bin")])
    # 2 scenes x (3 frames - 1 first frame without sweeps) x 2 sweeps
    assert n == 2 * (3 - 1) * 2, (n, sorted(os.listdir(SWEEP_DIR))[:4])
    print("  ok: fixture has %d sweep scans under sweeps/LIDAR_TOP" % n)


def load(name):
    with open(os.path.join(FIXTURE, VERSION, name)) as f:
        return json.load(f)


def parser_for(files_cfg, scenes=SCENES):
    cfg = yaml.safe_load(open(os.path.join(REPO, "config", "labels",
                                           "nuscenes-mini.yaml")))
    cfg["dataroot"] = FIXTURE
    cfg["files"].update(files_cfg)
    arch = yaml.safe_load(open(os.path.join(REPO, "networks",
                                            "fourdenoisenet.yml")))
    import __init__ as booger  # noqa: F401,E402
    from dataset.nuscenes.parser import Parser
    return Parser(root=cfg["dataroot"], train_sequences=scenes,
                  valid_sequences=scenes, test_sequences=[], split="train",
                  labels=cfg["labels"], color_map=cfg["color_map"],
                  learning_map=cfg["learning_map"],
                  learning_map_inv=cfg["learning_map_inv"],
                  sensor=arch["dataset"]["sensor"],
                  max_points=arch["dataset"]["max_points"],
                  batch_size=1, workers=0, gt=True, shuffle_train=False,
                  files=cfg["files"], version=VERSION)


def dataset_for(files_cfg, scenes=SCENES):
    return parser_for(files_cfg, scenes).train_dataset


def ts_of_file(ds, scan_file):
    """Timestamp of a scan file, from metadata only (never from the name)."""
    for scene in ds.sample_tokens:
        for index, token in enumerate(ds.sample_tokens[scene]):
            if ds.scan_files[scene][index] == scan_file:
                return ds.keyframe_ts[scene][index], token
    return None, None


def sweep_ts(filename):
    """Timestamp of a sweep by its sample_data row -- the repo's only allowed way."""
    for row in load("sample_data.json"):
        if row["filename"].endswith(os.path.basename(filename)):
            assert row["is_key_frame"] is False, row
            return int(row["timestamp"])
    raise KeyError(filename)


def check_keyframe_default():
    """The default must be today's behaviour, byte-for-byte.

    Asserting the dt equals the KEYFRAME spacing (not just "some earlier file")
    is the point: a regression that quietly switched the pre-frame to a sweep,
    to the next frame, or to the frame two back would all still be "earlier".
    """
    ds = dataset_for({})
    assert ds.temporal_source == "keyframe", ds.temporal_source
    assert ds.temporal_mode == "full", ds.temporal_mode
    # keyframe mode must not pay for the 1.28 GB sweep table at all
    assert ds.sweep_index == {}, "keyframe mode built a sweep index"
    checked = 0
    for index in range(len(ds)):
        scene, start = ds.index_mapping[index]
        cur = ds.scan_files[scene][start]
        pre_file, pre_token, extra = ds._pre_frame(
            scene, start, ds.sample_tokens[scene][start])
        assert extra is None, "keyframe pre-frame carried extra snow rows"
        if start == 0:
            assert pre_file == cur, (pre_file, cur)
            assert pre_token == ds.sample_tokens[scene][start]
            continue
        assert pre_file == ds.scan_files[scene][start - 1], (pre_file, cur)
        dt = ds.keyframe_ts[scene][start] - ds.keyframe_ts[scene][start - 1]
        assert dt == KEYFRAME_DT, (index, dt)
        assert pre_token == ds.sample_tokens[scene][start - 1]
        checked += 1
    assert checked == 4, checked
    print("  ok: keyframe mode -- previous keyframe, dt %d us, self-duplicate at"
          " scene start (%d pairs)" % (KEYFRAME_DT, checked))
    return ds


def check_sweep_mode():
    ds = dataset_for({"temporal_source": "sweep"})
    assert ds.temporal_source == "sweep"
    assert ds.sweep_index, "sweep mode found no sweeps in a fixture that has them"
    n_pre_sweeps = 0
    for index in range(len(ds)):
        scene, start = ds.index_mapping[index]
        token = ds.sample_tokens[scene][start]
        pre_file, pre_token, extra = ds._pre_frame(scene, start, token)
        if start == 0:
            # A scene's first keyframe has no sweep (mirrors v1.0-trainval), so
            # this must fall back to the self-duplicate, NOT to the previous
            # scene's last frame.
            assert pre_file == ds.scan_files[scene][0], (pre_file, token)
            assert pre_token == token
            continue
        assert pre_file.startswith(os.path.join(FIXTURE, "sweeps")), pre_file
        assert os.path.isfile(pre_file), pre_file
        assert pre_token == token, (pre_token, token)
        dt = ds.keyframe_ts[scene][start] - sweep_ts(
            os.path.relpath(pre_file, FIXTURE))
        assert dt > 0, "sweep is not strictly before its keyframe: %d" % dt
        assert dt == SWEEP_DT, (index, dt)
        assert dt < KEYFRAME_DT, "sweep is no closer than the keyframe"
        # the sweep belongs to THIS keyframe's sample, and there is a sweep file
        # on disk for every other keyframe of the split
        n_pre_sweeps += 1
    assert n_pre_sweeps == 4, n_pre_sweeps
    print("  ok: sweep mode -- dt %d us (< keyframe dt %d us), strictly earlier,"
          " first frame falls back (%d sweeps used)"
          % (SWEEP_DT, KEYFRAME_DT, n_pre_sweeps))
    return ds


def check_sweep_index_is_not_a_filename_guess(ds):
    """The index must come from sample_data.json, and only pick the NEAREST."""
    table = load("sample_data.json")
    calib = {c["token"]: c for c in load("calibrated_sensor.json")}
    sensors = {s["token"]: s["channel"] for s in load("sensor.json")}
    channel_by_calib = {t: sensors.get(c.get("sensor_token"))
                        for t, c in calib.items()}
    sample_ts = {s["token"]: int(s["timestamp"]) for s in load("sample.json")}
    index = lidar_sweep_index.__wrapped__ if hasattr(lidar_sweep_index,
                                                     "__wrapped__") else None
    from dataset.nuscenes.parser import build_lidar_sweep_index
    built = build_lidar_sweep_index(table, calib, channel_by_calib,
                                    sample_ts=sample_ts)
    # two sweeps per keyframe except the first frame of each scene
    n_expected = 2 * (3 - 1)
    assert len(built) == n_expected, (len(built), n_expected)
    for token, (ts, filename) in built.items():
        assert filename.startswith("sweeps/LIDAR_TOP/"), filename
        older = [int(r["timestamp"]) for r in table
                 if r.get("sample_token") == token
                 and not r.get("is_key_frame")
                 and r["filename"].startswith("sweeps/LIDAR_TOP/")]
        assert older, token
        assert ts == max(older), (ts, max(older))
        assert ts < sample_ts[token], (ts, sample_ts[token])
    print("  ok: sweep index picks the NEAREST older sweep per sample (%d entries)"
          % len(built))


def tensor_equal(a, b):
    """Compare two batch tensors under either torch.

    The suite's own interpreter gets the numpy-backed ``tools/torchstub`` (see
    ``_common``), which has no ``torch.equal``; the devshell has real torch.  A
    numpy comparison is valid for both, so this test runs everywhere, while the
    ``torch.equal`` path keeps it exact when real torch is present.
    """
    import torch
    if hasattr(torch, "equal"):
        return bool(torch.equal(a, b))
    return bool(np.array_equal(np.asarray(a), np.asarray(b)))


def check_tensors_differ():
    """The pre tensor must be a DIFFERENT scan in full mode, identical in `none`.

    The batch is taken from the SECOND item, not the first: item 0 is a scene's
    first keyframe, whose pre-frame is the self-duplicate even in full mode, so
    comparing it would pass for the wrong reason.
    """
    for cfg, expect_equal in (({"temporal_source": "sweep"}, False),
                              ({"temporal_mode": "none"}, True),
                              ({}, False)):
        p = parser_for(cfg)
        if cfg.get("temporal_mode") == "none":
            assert p.train_dataset.sweep_index == {}, \
                "the ablation must not parse sample_data.json for sweeps"
        p.get_train_batch()             # item 0: scene start, always duplicated
        batch = p.get_train_batch()     # item 1: has a real pre-frame
        cur, pre = batch[0], batch[1]
        assert cur.shape == pre.shape, (cur.shape, pre.shape)
        equal = tensor_equal(cur, pre)
        if expect_equal:
            assert equal, "temporal_mode=none still feeds a different pre-frame"
        else:
            assert not equal, "%s produced an identical pre-frame" % cfg
        assert np.asarray(cur).size > 0
        print("  ok: %s -> pre %s current tensor"
              % (cfg, "equals" if equal else "differs from"))


def check_snow_parity():
    """A raw sweep must carry the snow of the keyframe it leads up to.

    Sweeps are never augmented on disk, so without this a snowfall run pairs a
    snowy scan with a CLEAN pre-frame -- the temporal branch would then learn
    "snow appeared out of nowhere" as the signal.  The owning keyframe's
    sidecar supplies the snowflake coordinates.
    """
    import tempfile
    with tempfile.TemporaryDirectory(prefix="temporal_snow_") as tmp:
        snow_dir = os.path.join(tmp, "snow")
        sidecars = build_sidecars(FIXTURE, VERSION, "scene-0001", snow_dir,
                                  limit=2, seed=11)
        assert len(sidecars) == 2, sidecars
        # build_sidecars takes the keyframes in sample-token order, so index 1 is
        # the SECOND frame -- the one that has a sweep, and whose sidecar must
        # supply that sweep's snow.
        sidecar_file = sidecars[1][3]

        def occupancy(files_cfg, scene, start):
            ds = dataset_for(files_cfg, [scene])
            pre_file, pre_token, extra = ds._pre_frame(
                scene, start, ds.sample_tokens[scene][start])
            assert pre_token == ds.sample_tokens[scene][start], \
                "a sweep pre-frame must belong to the SAME sample as its keyframe"
            scan = ds._make_scan()
            paths = ds.snow_sidecar_by_scan.get(os.path.abspath(pre_file))
            ds._open_scan(scan, pre_file,
                          paths[0] if paths else None, extra_points=extra)
            # `proj_range` saturates on this fixture (every BEV cell gets hit), so
            # the honest measure is the pre-frame's own point count.
            return int(scan.points.shape[0]), extra, pre_file

        # the SECOND frame (index 1) has a sweep; its keyframe has a sidecar
        plain, extra_plain, pre_plain = occupancy({"temporal_source": "sweep"},
                                                 "scene-0001", 1)
        snowy, extra_snow, pre_snow = occupancy(
            {"temporal_source": "sweep", "snowfall_dir": snow_dir},
            "scene-0001", 1)
        assert pre_plain == pre_snow, (pre_plain, pre_snow)
        assert extra_plain is None, "no sidecar configured but extra rows present"
        assert extra_snow is not None and extra_snow.shape[1] == 4, extra_snow
        assert np.array_equal(extra_snow, sc.snow_points(sidecar_file)), \
            "the sweep got a different snow field than its keyframe's sidecar"
        assert snowy == plain + extra_snow.shape[0], (plain, snowy, extra_snow.shape[0])
        assert snowy > plain, (plain, snowy)
        print("  ok: sweep pre-frame gains the keyframe's snow points"
              " (%d -> %d points, %d rows)"
              % (plain, snowy, extra_snow.shape[0]))

        # and the KEYFRAME path is untouched: it reconstructs from its own
        # sidecar rather than appending rows
        pre_file, _token, extra = dataset_for(
            {"snowfall_dir": snow_dir}, ["scene-0001"])._pre_frame(
            "scene-0001", 0, "sample00000001")
        assert extra is None, "keyframe pre-frame should use its own sidecar"
        assert pre_file.endswith(".pcd.bin")
        assert "sweeps" not in pre_file, pre_file


def check_plumbing():
    """--temporal / --temporal-none must land in files:, not in the arch config."""
    import tempfile
    sys.path.insert(0, os.path.join(REPO, "tools"))
    import make_run_configs
    with tempfile.TemporaryDirectory(prefix="temporal_cfg_") as tmp:
        for argv in ([
            ["--run", os.path.join(tmp, "r1"), "--dataset-root", FIXTURE,
             "--temporal", "sweep"],
            ["--run", os.path.join(tmp, "r2"), "--dataset-root", FIXTURE,
             "--temporal", "sweep", "--temporal-none"],
            ["--run", os.path.join(tmp, "r3"), "--dataset-root", FIXTURE],
        ]):
            assert make_run_configs.main(argv) == 0, argv
            cfg = yaml.safe_load(open(os.path.join(argv[1], "data_cfg.yaml")))
            run = json.load(open(os.path.join(argv[1], "run.json")))
            files = cfg["files"]
            if "--temporal-none" in argv:
                assert files["temporal_mode"] == "none", files
                assert files["temporal_source"] == "sweep", files
                assert run["temporal_mode"] == "none", run
            elif "--temporal" in argv:
                assert files["temporal_source"] == "sweep", files
                assert files.get("temporal_mode", "full") == "full", files
                assert run["temporal_source"] == "sweep", run
            else:
                # an unflagged run must look exactly like the tracked config
                assert "temporal_source" not in run or \
                    run["temporal_source"] == "keyframe", run
                assert run.get("temporal_mode", "full") == "full", run
                assert cfg["files"].get("temporal_source") == "keyframe", files
        try:
            bad = make_run_configs.main(["--run", os.path.join(tmp, "r4"),
                                         "--temporal", "pre"])
        except SystemExit as exc:   # argparse rejects the value itself
            bad = exc.code
        assert bad == 2, bad
        print("  ok: make_run_configs writes files.temporal_* and rejects a bad value")

        pipeline = os.path.join(REPO, "tools", "pipeline.sh")
        proc = subprocess.run(["bash", pipeline, "--dry-run",
                               "--root", FIXTURE, "--out", os.path.join(tmp, "out"),
                               "--temporal", "sweep", "--temporal-none",
                               "--python", sys.executable],
                              capture_output=True, text=True)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert "--temporal sweep" in proc.stdout, proc.stdout
        assert "--temporal-none" in proc.stdout, proc.stdout
        proc = subprocess.run(["bash", pipeline, "--dry-run",
                               "--root", FIXTURE, "--out", os.path.join(tmp, "out"),
                               "--temporal", "sweeps", "--python", sys.executable],
                              capture_output=True, text=True)
        assert proc.returncode == 2, (proc.returncode, proc.stderr)
        assert "keyframe or sweep" in proc.stderr, proc.stderr
        assert "--temporal" in open(pipeline).read()
        print("  ok: pipeline.sh forwards --temporal sweep / --temporal-none"
              " and rejects a bad value")


def check_real_data():
    """On v1.0-trainval the sweep really is ~50 ms back, not ~500 ms.

    The synthetic fixture proves the wiring; this proves the claim the option
    exists for.  Skips (exit 0) when no download is present, like the other
    real-data tests.
    """
    from test_real_data import find_dataset
    root = find_dataset()
    if root is None:
        print("  SKIP: no nuScenes v1.0-trainval found"
              " (set FOURDENOISE_NUSCENES=/path/to/nuScenes)")
        return
    index = lidar_sweep_index(root, "v1.0-trainval")
    assert index, "no LIDAR_TOP sweeps indexed in v1.0-trainval"
    sample_ts = {s["token"]: int(s["timestamp"]) for s in
                 load_real(root, "sample.json")}
    scene_ts = {}
    for row in load_real(root, "sample_data.json"):
        if row.get("is_key_frame") and row["filename"].startswith("samples/LIDAR_TOP/"):
            scene_ts.setdefault(row["sample_token"], int(row["timestamp"]))
    # scene.json's first sample has no sweep of its own
    scenes = load_real(root, "scene.json")
    for s in scenes[:8]:
        first = s["first_sample_token"]
        assert first not in index, \
            "a scene's first sample unexpectedly has a sweep: %s" % first
    deltas = []
    checked = 0
    for token, (ts, filename) in sorted(index.items()):
        if token not in sample_ts or checked >= 200:
            continue
        dt = sample_ts[token] - ts
        assert dt > 0, (token, dt)
        assert filename.startswith("sweeps/LIDAR_TOP/"), filename
        assert os.path.isfile(os.path.join(root, filename)), filename
        kd = scene_ts.get(token, sample_ts[token])
        assert dt < KEYFRAME_DT, (token, dt)
        deltas.append(dt)
        checked += 1
    deltas.sort()
    assert deltas, deltas
    assert deltas[-1] < KEYFRAME_DT, deltas[-1]
    print("  ok: %d real keyframes have sweeps, dt median %d us (max %d us) <<"
          " keyframe dt %d us  [root %s]"
          % (checked, deltas[len(deltas) // 2], deltas[-1], KEYFRAME_DT, root))


def load_real(root, name):
    with open(os.path.join(root, "v1.0-trainval", name)) as f:
        return json.load(f)


def main():
    print("temporal adjacency (sweep pre-frames, keyframe parity, none ablation)")
    make_fixture()
    ds = check_keyframe_default()
    sweep = check_sweep_mode()
    check_sweep_index_is_not_a_filename_guess(sweep)
    check_tensors_differ()
    check_snow_parity()
    check_plumbing()
    check_real_data()
    print("\nTEMPORAL SWEEPS OK")


if __name__ == "__main__":
    main()
