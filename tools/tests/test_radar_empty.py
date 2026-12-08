#!/usr/bin/env python3
"""The `--radar-empty` ablation: radar CHANNELS present, radar INFORMATION absent.

What this test defends
----------------------
`--radar-empty` exists to answer one question: is the gain measured for
`--radar` caused by radar returns, or merely by two extra input channels?  That
answer is only valid if the ablation differs from a real radar run in exactly
one thing -- the radar pixel values.  So this file checks three things.

1. The config the flag produces is byte-identical to a `--radar` run except for
   `sensor.radar_empty`: same 7-entry means/stds, same occupancy block,
   same arch sections, same `radar_mode`, and no `radar_end_dim`.  If the
   constants drifted, the empty-cell constant would differ between the two runs
   and the comparison would be meaningless.
2. The fill happens BEFORE normalisation, so the stored channels are the
   constant an EMPTY radar cell carries: with `sensor.radar_norm` that is
   `clip((0 - occupied_mean) / occupied_std, +/-clip)` of the occupied-only
   moments (~-1.1413 for rcs, ~+0.0268 for radial velocity), and without it the
   `(0 - mean) / std` of the full-image radar constants.  Never raw 0, and never
   0 after normalisation (which would mean "radar reads as the mean", a
   different ablation with a different meaning).
3. No radar archive is opened at all.  The point of skipping the read is speed,
   and a silent fallback that rasterises an empty-but-read radar would also hide
   a broken `radar_empty` flag from the log.

Plus the plumbing checks the other two radar flags get: mutual exclusion, the
`pipeline.sh` flag -> env -> `make_run_configs.py` route, and the docs.

Runs on the CPU stub (`tools/torchstub`) only, and its real-data half is guarded
so a machine without a nuScenes download just prints a skip line.
"""
import glob
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import yaml

import _common as C
from test_radar_pipeline import build_fixture, load_radar, radar_files

FAILED = []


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


def _np(tensor):
    """numpy view of a tensor; the CPU stub has no `.detach()`/`.cpu()`."""
    return np.asarray(tensor)


def _ds(parser):
    """The `NuScenes` instance behind a `Parser` wrapper.

    `Parser` is the dataloader wrapper; every radar attribute (`use_radar`,
    `radar_mode`, `radar_empty`, `radar_index`, the normalisation constants) lives
    on the dataset it builds, which is what `valid_dataset` is.
    """
    return parser.valid_dataset


def _find_root():
    """Locate a real nuScenes root, or None.

    `test_real_data.find_dataset()` only probes the `/mnt/<user>/<vol>/nuScenes`
    layout, so a flat root such as `/mnt/nuScenes` is invisible to it; those
    candidates are checked here so the real half actually runs here.
    """
    from test_real_data import find_dataset  # noqa: F401 - probed via _find_root
    root = find_dataset()
    if root:
        return root
    candidates = (os.environ.get("FOURDENOISE_NUSCENES"), "/mnt/nuScenes",
                  os.path.join(os.path.expanduser("~"), "data", "nuscenes"))
    for cand in candidates:
        if cand and os.path.isfile(os.path.join(cand, "v1.0-trainval",
                                                "sample_data.json")):
            return cand
    return None


TMP = os.path.join(C.WORK, "radar_empty")
CFG_EMPTY = os.path.join(C.WORK, "cfg_radar_empty")
CFG_RADAR = os.path.join(C.WORK, "cfg_radar")


def _run_configs(run, extra):
    res = subprocess.run([sys.executable,
                          os.path.join(C.REPO, "tools", "make_run_configs.py"),
                          "--run", run, "--version", "v1.0-mini", "--epochs", "1",
                          "--dataset-root", TMP] + list(extra),
                         cwd=C.REPO, capture_output=True, text=True)
    with open(os.path.join(run, "arch_cfg.yaml")) as fh:
        cfg = yaml.safe_load(fh)
    with open(os.path.join(run, "run.json")) as fh:
        summary = json.load(fh)
    return res, cfg, summary


def _without(mapping, drop):
    return {k: v for k, v in mapping.items() if k not in drop}


def _parser(root, sensor_extra, data_cfg="nuscenes-mini.yaml",
            train=("scene-0001",), valid=("scene-0002",), max_points=20000):
    """Parser over a VALID split (no random augmentation).

    The valid split is deliberate: the train split jitters/rotates every
    `__getitem__`, so two parsers would compare two different augmentations and
    never be byte-equal.  The scene list is a parameter because a real download
    only has some scenes extracted, and `max_points` because a real HDL-32E
    keyframe holds ~35k points while the synthetic fixture holds 20k.
    """
    C.chdir_semantic()
    with open(os.path.join(C.REPO, "config", "labels", data_cfg)) as fh:
        data = yaml.safe_load(fh)
    with open(os.path.join(C.REPO, "networks", "fourdenoisenet.yml")) as fh:
        arch = yaml.safe_load(fh)
    from dataset.nuscenes.parser import Parser
    sensor = dict(arch["dataset"]["sensor"])
    sensor.update(sensor_extra)
    return Parser(root=root, train_sequences=list(train),
                  valid_sequences=list(valid), test_sequences=[],
                  split="valid", labels=data["labels"],
                  color_map=data["color_map"], learning_map=data["learning_map"],
                  learning_map_inv=data["learning_map_inv"], sensor=sensor,
                  max_points=max_points, batch_size=1, workers=0,
                  gt=True, files=data["files"])


def _sensor_of(run_dir):
    with open(os.path.join(run_dir, "arch_cfg.yaml")) as fh:
        return yaml.safe_load(fh)["dataset"]["sensor"]


def _empty_constant(sensor, channel):
    """What a radar cell WITHOUT a return holds in a generated run.

    Derived from the config, never hardcoded, so a re-measured constant moves
    this assertion with it.  With `sensor.radar_norm` -- the occupancy mode the
    nuScenes profile ships -- the parser writes
    `clip((0 - occupied_mean) / occupied_std, +/-clip)` itself (rcs ~ -1.1413,
    radial velocity ~ +0.0268) and the channel's own constants are (0.0, 1.0),
    so the stack-wide pass is a no-op.  A config without the block falls back to
    the full-image pair, which is what older checkpoints saw.
    """
    idx = 5 + channel
    norm = sensor.get("radar_norm")
    if not norm:
        return (0.0 - float(sensor["img_means"][idx])) / float(
            sensor["img_stds"][idx])
    mean = float(norm["means"][channel])
    std = float(norm["stds"][channel])
    clip = float(norm.get("clip", 3.0))
    return max(-clip, min(clip, (0.0 - mean) / std))


# ---------------------------------------------------------------------------
# 1. config parity: the ablation must be a --radar run in every other respect.
# ---------------------------------------------------------------------------
def check_config_matches_radar_run():
    res_e, arch_e, meta_e = _run_configs(CFG_EMPTY, ["--radar-empty"])
    res_r, arch_r, meta_r = _run_configs(CFG_RADAR, ["--radar"])
    assert res_e.returncode == 0, res_e.stderr[-400:]
    assert res_r.returncode == 0, res_r.stderr[-400:]

    sensor_e, sensor_r = arch_e["dataset"]["sensor"], arch_r["dataset"]["sensor"]
    assert sensor_e["use_radar"] is True, "radar-empty must keep use_radar: true"
    assert sensor_e["radar_mode"] == "image", sensor_e["radar_mode"]
    assert sensor_e["radar_empty"] is True, "radar_empty never reached the arch cfg"
    assert "radar_end_dim" not in sensor_e, sensor_e
    assert len(sensor_e["img_means"]) == 7 and len(sensor_e["img_stds"]) == 7, \
        "the ablation must still carry 7 channels: {}".format(sensor_e["img_means"])

    # The comparison is only meaningful if BOTH runs normalise the radar channels
    # with the same measured constants.  --radar-empty must not invent its own.
    assert sensor_e["img_means"] == sensor_r["img_means"], \
        (sensor_e["img_means"], sensor_r["img_means"])
    assert sensor_e["img_stds"] == sensor_r["img_stds"], \
        (sensor_e["img_stds"], sensor_r["img_stds"])
    # Everything the sensor block holds apart from the ablation switch itself must
    # be identical, i.e. radar_empty is the ONLY difference.
    assert _without(sensor_e, ("radar_mode", "radar_empty")) == \
        _without(sensor_r, ("radar_mode", "radar_empty")), \
        "radar_empty changed something besides its own switch"
    assert _without(arch_e["dataset"], ("sensor",)) == \
        _without(arch_r["dataset"], ("sensor",))
    for section in arch_e:
        if section != "dataset":
            assert arch_e[section] == arch_r[section], \
                "arch section {} differs between --radar-empty and --radar".format(
                    section)
    assert set(arch_e) == set(arch_r), (set(arch_e), set(arch_r))

    assert meta_e["use_radar"] is True and meta_e["radar_mode"] == "image", meta_e
    assert meta_e["radar_empty"] is True, \
        "run.json hides the ablation, so compare_runs cannot tell them apart"
    assert meta_r["radar_empty"] is False, \
        "a --radar run must record radar_empty: false, not omit the field"


def check_config_reports_the_ablation():
    res, _, _ = _run_configs(CFG_EMPTY, ["--radar-empty"])
    assert "radar-empty ON: 7-channel input, radar channels zero-filled" \
        in res.stdout, res.stdout[-400:]
    assert "radar fusion ON" not in res.stdout, \
        "the ablation announces itself as real radar fusion"


def check_flags_are_mutually_exclusive():
    for extra in (["--radar", "--radar-empty"], ["--radar-end", "--radar-empty"]):
        res = subprocess.run([sys.executable,
                              os.path.join(C.REPO, "tools", "make_run_configs.py"),
                              "--run", os.path.join(C.WORK, "cfg_mutex"),
                              "--version", "v1.0-mini", "--epochs", "1",
                              "--dataset-root", TMP] + extra,
                             cwd=C.REPO, capture_output=True, text=True)
        assert res.returncode == 2 and "mutually exclusive" in res.stderr, \
            (extra, res.returncode, res.stderr[-400:])
        pipeline = os.path.join(C.REPO, "tools", "pipeline.sh")
        res = subprocess.run(["bash", pipeline, "--dry-run"] + extra
                             + ["--root", TMP, "--out", os.path.join(C.WORK, "x"),
                                "--python", sys.executable],
                             capture_output=True, text=True)
        assert res.returncode == 2 and "mutually exclusive" in res.stderr, \
            (extra, res.stderr[-400:])


def check_pipeline_dry_run_plumbs_the_flag():
    pipeline = os.path.join(C.REPO, "tools", "pipeline.sh")
    outdir = os.path.join(C.WORK, "pipe_empty")
    shutil.rmtree(outdir, ignore_errors=True)
    res = subprocess.run(["bash", pipeline, "--radar-empty", "--dry-run",
                          "--root", TMP, "--version", "v1.0-mini",
                          "--out", outdir,
                          "--epochs", "10", "--train-only",
                          "--python", sys.executable],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-400:]
    cfg_line = [line for line in res.stdout.splitlines()
                if "make_run_configs.py" in line]
    assert cfg_line, "the dry-run never showed the config step: {}".format(
        res.stdout[-400:])
    assert "--radar-empty" in cfg_line[0], cfg_line[0]
    assert "--radar " not in cfg_line[0] and "--radar-end" not in cfg_line[0], \
        "the ablation also asked for real fusion: {}".format(cfg_line[0])
    assert not os.path.isdir(outdir), \
        "--dry-run created an output directory"

    # the env form is what a scheduled run uses
    env = dict(os.environ, FOURDENOISE_RADAR_EMPTY="1")
    res = subprocess.run(["bash", pipeline, "--dry-run", "--root", TMP,
                          "--version", "v1.0-mini",
                          "--out", os.path.join(C.WORK, "pipe_empty_env"),
                          "--epochs", "10", "--train-only",
                          "--python", sys.executable],
                         capture_output=True, text=True, env=env)
    assert res.returncode == 0 and "--radar-empty" in res.stdout, res.stderr[-300:]

    help_res = subprocess.run(["bash", pipeline, "--help"],
                              capture_output=True, text=True)
    assert "--radar-empty" in help_res.stdout, "the ablation is undocumented"
    assert "FOURDENOISE_RADAR_EMPTY" in help_res.stdout, \
        "the env form of the ablation is undocumented"


# ---------------------------------------------------------------------------
# 2. the parser: raw zeros, and no radar file opened.
# ---------------------------------------------------------------------------
def check_parser_zero_fills_without_reading_radar():
    radar = load_radar()
    sensor = _sensor_of(CFG_EMPTY)
    parser = _parser(TMP, sensor)
    ds = _ds(parser)
    assert ds.use_radar is True and ds.radar_mode == "image"
    assert ds.radar_empty is True, "sensor.radar_empty was not read"
    assert ds.radar_index == {}, "the ablation still built a radar index"

    scene = "scene-0002"
    token = ds.sample_tokens[scene][0]
    assert ds._radar_merged_points(scene, token) == [], (
        "the ablation still merges radar points")
    rcs, vel = ds._radar_images(scene, token)
    assert rcs.shape == (ds.sensor_img_H, ds.sensor_img_W), rcs.shape
    assert rcs.dtype == np.float32 and vel.dtype == np.float32, (rcs.dtype,
                                                                 vel.dtype)
    # The ablation writes the EMPTY-CELL constant, not raw 0: that is the value a
    # real --radar run puts into the ~99.5% of cells with no return, which is the
    # whole point of the comparison.  Raw 0 would be a different ablation.
    for plane, ch, label in ((rcs, 0, "rcs"), (vel, 1, "radial velocity")):
        expected = _empty_constant(sensor, ch)
        assert np.allclose(plane, expected), \
            "{}: the fill is not the empty-cell constant {} (got {})".format(
                label, expected, np.unique(plane)[:3])

    # Nothing may be read even though the fixture ships real radar archives.
    archives = radar_files(TMP)
    assert archives, "fixture has no radar files; the no-read claim would be vacuous"
    original = radar.read_radar_file
    reads = []
    radar.read_radar_file = lambda path: (reads.append(path),
                                         original(path))[1]
    try:
        item = parser.valid_dataset[0]
    finally:
        radar.read_radar_file = original
    assert reads == [], "the ablation opened radar archives: {}".format(reads[:3])

    stack = _np(item[0])
    assert stack.shape[0] == 7, "expected 7 channels, got {}".format(stack.shape)
    means, stds = _np(ds.sensor_img_means), _np(ds.sensor_img_stds)
    assert stack.shape[1:] == (ds.sensor_img_H, ds.sensor_img_W), stack.shape
    for ch, label in ((5, "rcs"), (6, "radial velocity")):
        plane = stack[ch]
        flat = plane.reshape(-1)
        assert np.allclose(flat, flat[0]), \
            "{} is not constant: {} distinct values".format(label,
                                                            len(np.unique(flat)))
        expected = _empty_constant(sensor, ch - 5)
        assert np.allclose(plane, expected), \
            "{} normalises to {}, not the empty-cell constant {}".format(
                label, flat[0], expected)
        # The fill must be there BEFORE normalisation: with radar_norm the
        # channel constants are the identity pair, so the stored plane IS the
        # value the parser wrote, un-rescaled by a second pass.
        if sensor.get("radar_norm"):
            assert float(means[ch]) == 0.0 and float(stds[ch]) == 1.0, \
                "radar_norm is set but channel {} still carries ({}, {}), so " \
                "the parser's own scaling would be applied twice".format(
                    ch, float(means[ch]), float(stds[ch]))
        raw = plane * stds[ch] + means[ch]
        assert np.allclose(raw, expected), \
            "{} was filled after normalisation, so a --radar comparison " \
            "would not be fair".format(label)
    assert (stack[0] > 0).any(), \
        "no lidar was projected either -- the 7-channel claim would be vacuous"
    assert len(item) == 16, "image-mode item must stay 17-tuple-free: {}".format(
        len(item))


def check_parser_lidar_channels_match_radar_run():
    """The ablation must not shift the lidar channels by one."""
    sensor = _sensor_of(CFG_EMPTY)
    empty_parser = _parser(TMP, sensor)
    radar_parser = _parser(TMP, _without(sensor, ("radar_mode", "radar_empty")))
    radar_ds = _ds(radar_parser)
    empty_item = empty_parser.valid_dataset[0]
    radar_item = radar_parser.valid_dataset[0]

    empty_stack = _np(empty_item[0])
    radar_stack = _np(radar_item[0])
    assert radar_ds.radar_index, (
        "the --radar parser found no radar in the fixture; the comparison below "
        "would be vacuous")
    assert radar_stack.shape == empty_stack.shape, (radar_stack.shape,
                                                    empty_stack.shape)
    means, stds = _np(_ds(empty_parser).sensor_img_means), _np(
        _ds(empty_parser).sensor_img_stds)
    zero_norm = _empty_constant(_sensor_of(CFG_EMPTY), 0)
    assert not np.allclose(radar_stack[5], zero_norm), \
        "the --radar run's rcs channel equals the empty-cell constant: the " \
        "fixture has no radar returns, so the ablation proves nothing here"
    # Shared input geometry: the constant the ablation writes everywhere must be
    # the constant the real run writes into its empty cells, or the two runs
    # differ in more than the radar information.
    empty_sensor = _sensor_of(CFG_EMPTY)
    for ch, label in ((5, "rcs"), (6, "radial velocity")):
        assert np.allclose(empty_stack[ch], zero_norm if ch == 5 else
                           _empty_constant(empty_sensor, ch - 5)), \
            "the ablation does not hold the empty-cell constant for {}".format(
                label)
        values, counts = np.unique(radar_stack[ch], return_counts=True)
        background = float(values[int(np.argmax(counts))])
        assert np.isclose(background, _empty_constant(empty_sensor, ch - 5)), \
            "{}: the --radar run's background constant {} differs from the " \
            "ablation's {}; the two runs no longer share one input geometry".format(
                label, background, _empty_constant(empty_sensor, ch - 5))
    assert np.array_equal(empty_stack[:5], radar_stack[:5]), \
        "removing the radar DATA changed the lidar channels; index 4 must stay " \
        "the lidar intensity in both runs"
    assert np.array_equal(_np(empty_item[1]), _np(radar_item[1])), \
        "the pre-frame tensor differs between the runs"
    assert np.array_equal(_np(empty_item[2]), _np(radar_item[2])), \
        "the projection mask differs between the runs"
    assert np.array_equal(_np(empty_item[3]), _np(radar_item[3])), \
        "the projected labels differ between the runs"
    assert len(radar_item) == len(empty_item) == 16, \
        (len(empty_item), len(radar_item))


def check_end_mode_zeroes_the_dense_vector():
    """`radar_empty` in mode "end" zeroes the dense vector, still a 5-channel CNN."""
    parser = _parser(TMP, {"use_radar": True, "radar_mode": "end",
                           "radar_empty": True})
    ds = _ds(parser)
    assert ds.radar_mode == "end" and ds.radar_empty is True
    assert ds.radar_index == {}, "the ablation still built a radar index"
    item = parser.valid_dataset[0]
    assert len(item) == 17, "end mode must still carry the 17th field: {}".format(
        len(item))
    vector = _np(item[16])
    assert vector.shape == (load_radar().RADAR_END_DIM,), vector.shape
    assert not vector.any(), "the end-mode ablation still carries radar features"
    assert _np(item[0]).shape[0] == 5, \
        "end mode must leave the CNN input at 5 channels"


def check_ablation_requires_radar():
    """`radar_empty` without `use_radar` describes no tensor at all."""
    C.chdir_semantic()
    from dataset.nuscenes.parser import Parser
    with open(os.path.join(C.REPO, "config", "labels", "nuscenes-mini.yaml")) as fh:
        data = yaml.safe_load(fh)
    with open(os.path.join(C.REPO, "networks", "fourdenoisenet.yml")) as fh:
        arch = yaml.safe_load(fh)
    sensor = dict(arch["dataset"]["sensor"])
    sensor["radar_empty"] = True          # use_radar left false, 5 constants
    try:
        Parser(root=TMP, train_sequences=["scene-0001"], valid_sequences=[],
               test_sequences=[], split="train",
               labels=data["labels"], color_map=data["color_map"],
               learning_map=data["learning_map"],
               learning_map_inv=data["learning_map_inv"], sensor=sensor,
               max_points=20000, batch_size=1, workers=0, gt=True,
               files=data["files"])
    except ValueError as exc:
        assert "use_radar" in str(exc), str(exc)
    else:
        raise AssertionError("radar_empty without use_radar was accepted")


# ---------------------------------------------------------------------------
# 3. source-text guards: cheap, and they catch a flag wired to nothing.
# ---------------------------------------------------------------------------
def check_sources_carry_the_ablation():
    def _src(rel):
        with open(os.path.join(C.REPO, rel)) as fh:
            return fh.read()

    assert "--radar-empty" in _src("tools/pipeline.sh"), \
        "pipeline.sh has no --radar-empty case"
    assert "FOURDENOISE_RADAR_EMPTY" in _src("tools/pipeline.sh"), \
        "pipeline.sh never sets the ablation env"
    assert "radar_empty" in _src("tools/make_run_configs.py"), \
        "make_run_configs.py never writes radar_empty"
    assert "self.radar_empty" in _src(
        "networks/train/tasks/semantic/dataset/nuscenes/parser.py"), \
        "parser.py never reads the ablation switch"
    assert "radar-{}-empty" in _src(
        "networks/train/tasks/semantic/eval_checkpoint.py"), \
        "eval_checkpoint.py prints an ablation score as a radar result"


# ---------------------------------------------------------------------------
# 4. real data: the claim on a real keyframe, if one is available.
# ---------------------------------------------------------------------------
def check_real_keyframe_withholds_radar():
    from test_real_data import find_dataset  # noqa: F401 - probed via _find_root
    root = _find_root()
    if root is None:
        print("  SKIP: no nuScenes v1.0-trainval found")
        return
    version = "v1.0-trainval"
    C.chdir_semantic()
    from common.dataset_paths import build_index, load_json
    scene_rows = load_json(os.path.join(root, version, "scene.json"))
    scenes = [str(s["name"]) for s in scene_rows]
    # nuScenes sample files are named by LOG (`n008-2018-05-21-...`), not by
    # scene name, so the radar archives are matched through scene.json's `log`.
    log_of = {str(s["name"]): str(s.get("log", "")) for s in scene_rows}
    # One pass over the tables; then pick a scene actually extracted on disk.
    index = build_index(root, version, scenes, gt=True)
    scene = None
    for name in scenes:
        frames = index.get(name) or []
        if not frames:
            continue
        if not os.path.isfile(frames[0][2]) or not os.path.isfile(frames[0][3]):
            continue
        if not glob.glob(os.path.join(root, "samples", "RADAR_FRONT",
                                      log_of.get(name, "") + "*")):
            continue
        scene = name
        break
    if scene is None:
        print("  SKIP: no scene in {} has keyframes and radar on disk"
              .format(root))
        return
    del index  # the tables are gigabytes; drop them before building a Parser
    sensor = _sensor_of(CFG_EMPTY)
    parser = _parser(root, sensor, data_cfg="nuscenes-lidarseg.yaml",
                     train=(), valid=(scene,), max_points=100000)
    ds = _ds(parser)
    assert parser.valid_sequences == [scene], parser.valid_sequences
    assert ds.radar_empty is True and ds.radar_index == {}

    radar = load_radar()
    original = radar.read_radar_file
    reads = []
    radar.read_radar_file = lambda path: (reads.append(path), original(path))[1]
    try:
        item = parser.valid_dataset[0]
    finally:
        radar.read_radar_file = original
    assert reads == [], "the ablation read radar on real data: {}".format(reads[:3])

    stack = _np(item[0])
    assert stack.shape[0] == 7, "expected 7 channels, got {}".format(stack.shape)
    assert stack.shape[1:] == (ds.sensor_img_H, ds.sensor_img_W), (
        stack.shape)
    means, stds = _np(ds.sensor_img_means), _np(ds.sensor_img_stds)
    for ch, label in ((5, "rcs"), (6, "radial velocity")):
        plane = stack[ch]
        flat = plane.reshape(-1)
        assert np.allclose(flat, flat[0]), \
            "{} not constant on real data: {} distinct values".format(
                label, len(np.unique(flat)))
        expected = _empty_constant(sensor, ch - 5)
        assert np.allclose(plane, expected), \
            "{} = {} but the empty-cell constant = {}".format(label, flat[0],
                                                              expected)
        assert np.allclose(plane * stds[ch] + means[ch], expected), \
            "{} is not the pre-normalisation fill".format(label)
    assert (stack[0] > 0).any(), "real keyframe projected no lidar at all"
    print("  {}/{}: 7 channels; radar channels hold {:.4f} / {:.4f}, i.e. the "
          "empty-cell constant of the {}".format(
              os.path.basename(root), scene, float(stack[5, 0, 0]),
              float(stack[6, 0, 0]),
              "occupancy moments" if sensor.get("radar_norm")
              else "full-image radar constants"))


def main():
    if os.path.isdir(TMP):
        shutil.rmtree(TMP)
    build_fixture(TMP, frames=2)
    check("config equals the --radar run apart from radar_empty",
          check_config_matches_radar_run)
    check("config reports the ablation on its own line",
          check_config_reports_the_ablation)
    check("--radar-empty is mutually exclusive with --radar/--radar-end",
          check_flags_are_mutually_exclusive)
    check("pipeline.sh --radar-empty --dry-run plumbs the flag",
          check_pipeline_dry_run_plumbs_the_flag)
    check("parser zero-fills radar without reading radar files",
          check_parser_zero_fills_without_reading_radar)
    check("lidar channels identical to the --radar run",
          check_parser_lidar_channels_match_radar_run)
    check("end mode: radar_empty zeroes the dense vector",
          check_end_mode_zeroes_the_dense_vector)
    check("radar_empty without use_radar is refused", check_ablation_requires_radar)
    check("every layer mentions the ablation", check_sources_carry_the_ablation)
    check("real keyframe keeps 7 channels with withheld radar",
          check_real_keyframe_withholds_radar)
    print()
    if FAILED:
        print("RADAR-EMPTY TESTS FAILED ({}):".format(len(FAILED)))
        for name, detail in FAILED:
            print("  {}: {}".format(name, detail))
        return 1
    print("RADAR-EMPTY TESTS OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
