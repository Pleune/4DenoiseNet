#!/usr/bin/env python3
"""The `--radar-shuffle` ablation: radar CONTENT read, spatial truth destroyed.

What this test defends
----------------------
`radar_empty` can only prove that radar *channels* do the work; it cannot prove
the opposite -- that radar *information* does -- because its channels hold a
constant and the network can ignore them entirely.  `radar_shuffle` closes that
hole: real radar files are read, the tensor statistics are the real ones, but
every keyframe consumes the returns of a FAR-APART keyframe.  That answer is
only valid if the run differs from a plain `--radar` run in exactly one thing
-- WHICH radar archive feeds which keyframe.  So this file checks:

1. The config is byte-identical to `--radar` except for `sensor.radar_shuffle`
   (same 7 channels, same measured constants, same arch sections).
2. The permutation: a total map over the radar index, no fixed points, one
   cycle, identical across two parser instances (workers must agree).
3. The lookup actually follows the map: the archives opened for a keyframe are
   the mapped keyframe's files, never its own, and the merged points differ
   from the real pairing's.
4. Nothing else moves: lidar channels, pre-frame, mask, labels stay byte-equal
   to the plain `--radar` run.
5. Validation: shuffle needs `--radar`; it excludes `--radar-empty`/`--radar-end`;
   the parser rejects the sensor-level combinations pipeline cannot produce.
"""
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
    return np.asarray(tensor)


def _ds(parser):
    return parser.valid_dataset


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


def _parser(root, sensor_extra, train=("scene-0001",), valid=("scene-0002",),
            max_points=20000):
    """Parser over a VALID split (no random augmentation) -- see the identical
    helper in test_radar_empty.py for why valid and why max_points=20000."""
    C.chdir_semantic()
    with open(os.path.join(C.REPO, "config", "labels", "nuscenes-mini.yaml")) as fh:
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


def _radar_sensor(shuffle=False):
    """The sensor block of the generated --radar cfg (7 measured constants),
    optionally plus the shuffle switch.  The tracked fourdenoisenet.yml has
    only the 5 lidar constants, so parser checks must start from the cfg that
    `make_run_configs.py --radar` produced."""
    sensor = _sensor_of(CFG_RADAR)
    if shuffle:
        sensor["radar_shuffle"] = True
    return sensor


TMP = os.path.join(C.WORK, "radar_shuffle")
CFG_SHUF = os.path.join(C.WORK, "cfg_radar_shuffle")
CFG_RADAR = os.path.join(C.WORK, "cfg_radar_shuffle_base")


# ---------------------------------------------------------------------------
# 1. config parity: a --radar run in every respect but the pairing.
# ---------------------------------------------------------------------------
def check_config_matches_radar_run():
    res_s, arch_s, meta_s = _run_configs(CFG_SHUF, ["--radar", "--radar-shuffle"])
    res_r, arch_r, meta_r = _run_configs(CFG_RADAR, ["--radar"])
    assert res_s.returncode == 0, res_s.stderr[-400:]
    assert res_r.returncode == 0, res_r.stderr[-400:]

    sensor_s, sensor_r = arch_s["dataset"]["sensor"], arch_r["dataset"]["sensor"]
    assert sensor_s["use_radar"] is True, "shuffle must keep use_radar: true"
    assert sensor_s["radar_shuffle"] is True, \
        "radar_shuffle never reached the arch cfg"
    assert len(sensor_s["img_means"]) == 7 and len(sensor_s["img_stds"]) == 7
    assert sensor_s["img_means"] == sensor_r["img_means"]
    assert sensor_s["img_stds"] == sensor_r["img_stds"]
    assert _without(sensor_s, ("radar_shuffle",)) == \
        _without(sensor_r, ("radar_shuffle",)), \
        "radar_shuffle changed something besides its own switch"
    for section in arch_s:
        if section != "dataset":
            assert arch_s[section] == arch_r[section], \
                "arch section {} differs".format(section)

    assert meta_s["use_radar"] is True and meta_s["radar_shuffle"] is True
    assert meta_r["radar_shuffle"] is False, \
        "a --radar run must record radar_shuffle: false, not omit the field"


def check_config_reports_the_ablation():
    res, _, _ = _run_configs(CFG_SHUF, ["--radar", "--radar-shuffle"])
    assert "radar-shuffle ON" in res.stdout, res.stdout[-400:]
    assert "radar fusion ON" in res.stdout, \
        "shuffle is a real radar run; it must still announce the fusion"


def check_flags_are_validated():
    mrc = os.path.join(C.REPO, "tools", "make_run_configs.py")

    def _mrc(extra):
        return subprocess.run([sys.executable, mrc,
                               "--run", os.path.join(C.WORK, "cfg_shuf_mutex"),
                               "--version", "v1.0-mini", "--epochs", "1",
                               "--dataset-root", TMP] + extra,
                              cwd=C.REPO, capture_output=True, text=True)

    res = _mrc(["--radar-shuffle"])
    assert res.returncode == 2 and "requires --radar" in res.stderr, \
        ("bare shuffle", res.returncode, res.stderr[-300:])
    res = _mrc(["--radar", "--radar-shuffle", "--radar-empty"])
    assert res.returncode == 2 and "mutually exclusive" in res.stderr, \
        ("shuffle+empty", res.returncode, res.stderr[-300:])

    pipeline = os.path.join(C.REPO, "tools", "pipeline.sh")
    res = subprocess.run(["bash", pipeline, "--dry-run", "--radar-shuffle",
                          "--root", TMP, "--out", os.path.join(C.WORK, "x"),
                          "--python", sys.executable],
                         capture_output=True, text=True)
    assert res.returncode == 2 and "requires --radar" in res.stderr, \
        ("pipeline bare shuffle", res.returncode, res.stderr[-300:])
    res = subprocess.run(["bash", pipeline, "--dry-run",
                          "--radar", "--radar-shuffle", "--radar-end",
                          "--root", TMP, "--out", os.path.join(C.WORK, "x"),
                          "--python", sys.executable],
                         capture_output=True, text=True)
    assert res.returncode == 2 and "mutually exclusive" in res.stderr, \
        ("pipeline shuffle+end", res.returncode, res.stderr[-300:])


def check_pipeline_dry_run_plumbs_the_flag():
    pipeline = os.path.join(C.REPO, "tools", "pipeline.sh")
    outdir = os.path.join(C.WORK, "pipe_shuffle")
    shutil.rmtree(outdir, ignore_errors=True)
    res = subprocess.run(["bash", pipeline, "--radar", "--radar-shuffle",
                          "--dry-run", "--root", TMP, "--version", "v1.0-mini",
                          "--out", outdir, "--epochs", "10", "--train-only",
                          "--python", sys.executable],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-400:]
    cfg_line = [line for line in res.stdout.splitlines()
                if "make_run_configs.py" in line]
    assert cfg_line and "--radar-shuffle" in cfg_line[0] \
        and "--radar" in cfg_line[0], cfg_line
    assert "--radar-empty" not in cfg_line[0] and "--radar-end" not in cfg_line[0]

    env = dict(os.environ, FOURDENOISE_RADAR="1", FOURDENOISE_RADAR_SHUFFLE="1")
    res = subprocess.run(["bash", pipeline, "--dry-run", "--root", TMP,
                          "--version", "v1.0-mini",
                          "--out", os.path.join(C.WORK, "pipe_shuffle_env"),
                          "--epochs", "10", "--train-only",
                          "--python", sys.executable],
                         capture_output=True, text=True, env=env)
    assert res.returncode == 0 and "--radar-shuffle" in res.stdout, \
        res.stderr[-300:]

    help_res = subprocess.run(["bash", pipeline, "--help"],
                              capture_output=True, text=True)
    assert "--radar-shuffle" in help_res.stdout, "the ablation is undocumented"
    assert "FOURDENOISE_RADAR_SHUFFLE" in help_res.stdout, \
        "the env form is undocumented"


# ---------------------------------------------------------------------------
# 2. the permutation itself.
# ---------------------------------------------------------------------------
def check_map_is_a_fixed_point_free_cycle_and_deterministic():
    radar_parser = _parser(TMP, _radar_sensor(False))
    shuf_parser = _parser(TMP, _radar_sensor(True))
    ds = _ds(shuf_parser)
    keys = sorted(_ds(radar_parser).radar_index.keys())
    assert len(keys) >= 2, "fixture radar index too small: {}".format(keys)

    mapping = ds._radar_shuffle_map
    assert set(mapping) == set(keys), "the map must cover the whole index"
    assert sorted(mapping.values()) == keys, "the map must be a permutation"
    assert all(v != k for k, v in mapping.items()), \
        "a fixed point would feed a keyframe its own radar"
    # one cycle: walking the map visits every key before returning
    seen, cur = set(), keys[0]
    while cur not in seen:
        seen.add(cur)
        cur = mapping[cur]
    assert len(seen) == len(keys) and cur == keys[0], \
        "the permutation is not a single cycle: {} of {} keys reached".format(
            len(seen), len(keys))

    # workers are separate processes: the map must be reproducible, not rng-based
    again = _ds(_parser(TMP, _radar_sensor(True)))
    assert again._radar_shuffle_map == mapping, \
        "two parsers disagree on the permutation -- train workers would split"


def check_lookup_follows_the_map():
    radar = load_radar()
    radar_parser = _parser(TMP, _radar_sensor(False))
    shuf_parser = _parser(TMP, _radar_sensor(True))
    shuf_ds, real_ds = _ds(shuf_parser), _ds(radar_parser)
    assert shuf_ds.radar_shuffle is True, "sensor.radar_shuffle was not read"
    assert shuf_ds.radar_index, "the shuffle still skips reading radar"

    scene = "scene-0002"
    token = shuf_ds.sample_tokens[scene][0]
    own = shuf_ds.radar_index[(scene, token)]
    mapped = shuf_ds.radar_index[shuf_ds._radar_shuffle_map[(scene, token)]]
    assert {e["path"] for e in mapped} != {e["path"] for e in own}, \
        "the permutation paired this keyframe with its own radar"

    opened = []
    original = radar.read_radar_file
    radar.read_radar_file = lambda path: (opened.append(path),
                                          original(path))[1]
    try:
        merged = shuf_ds._radar_merged_points(scene, token)
    finally:
        radar.read_radar_file = original
    expected = {e["path"] for e in mapped}
    own_paths = {e["path"] for e in own}
    assert set(opened) == expected, \
        "the lookup opened {}, expected the mapped archives {}".format(
            sorted(opened)[:3], sorted(expected)[:3])
    assert not set(opened) & own_paths, "it opened the keyframe's own radar"

    assert merged, "the shuffled pairing produced no points at all"
    real = real_ds._radar_merged_points(scene, token)
    assert real, "the real pairing produced no points; the comparison is vacuous"
    assert np.concatenate(merged) is not None
    m1 = np.concatenate(merged)
    m2 = np.concatenate(real)
    assert not np.array_equal(m1, m2), \
        "shuffled and real radar are byte-identical -- the fixture's " \
        "keyframes share content, so this test proves nothing"


def check_only_the_radar_channels_move():
    radar_parser = _parser(TMP, _radar_sensor(False))
    shuf_parser = _parser(TMP, _radar_sensor(True))
    shuf_item = shuf_parser.valid_dataset[0]
    real_item = radar_parser.valid_dataset[0]
    s_stack, r_stack = _np(shuf_item[0]), _np(real_item[0])
    assert s_stack.shape == r_stack.shape == (7, _ds(shuf_parser).sensor_img_H,
                                              _ds(shuf_parser).sensor_img_W)
    assert np.array_equal(s_stack[:5], r_stack[:5]), \
        "shuffling radar moved the lidar channels"
    assert np.array_equal(_np(shuf_item[1]), _np(real_item[1]))
    assert np.array_equal(_np(shuf_item[2]), _np(real_item[2]))
    assert np.array_equal(_np(shuf_item[3]), _np(real_item[3]))
    assert not np.array_equal(s_stack[5], r_stack[5]), \
        "the rcs channel is unchanged -- the permutation feeds the same content"
    assert len(shuf_item) == len(real_item) == 16


def check_deterministic_across_items():
    """Two shuffle parsers must produce byte-equal valid items (no rng)."""
    a = _parser(TMP, _radar_sensor(True))
    b = _parser(TMP, _radar_sensor(True))
    assert np.array_equal(_np(a.valid_dataset[0][0]), _np(b.valid_dataset[0][0]))


def check_parser_rejects_bad_sensor_combos():
    C.chdir_semantic()
    from dataset.nuscenes.parser import Parser
    with open(os.path.join(C.REPO, "config", "labels", "nuscenes-mini.yaml")) as fh:
        data = yaml.safe_load(fh)
    with open(os.path.join(C.REPO, "networks", "fourdenoisenet.yml")) as fh:
        arch = yaml.safe_load(fh)

    def _try(sensor_extra, needle):
        sensor = _sensor_of(CFG_RADAR) if sensor_extra.get("use_radar") \
            else dict(arch["dataset"]["sensor"])
        sensor.update(sensor_extra)
        try:
            Parser(root=TMP, train_sequences=["scene-0001"], valid_sequences=[],
                   test_sequences=[], split="train", labels=data["labels"],
                   color_map=data["color_map"], learning_map=data["learning_map"],
                   learning_map_inv=data["learning_map_inv"], sensor=sensor,
                   max_points=20000, batch_size=1, workers=0, gt=True,
                   files=data["files"])
        except ValueError as exc:
            assert needle in str(exc), str(exc)
        else:
            raise AssertionError("accepted: {}".format(sensor_extra))

    _try({"radar_shuffle": True}, "use_radar")
    _try({"use_radar": True, "radar_empty": True, "radar_shuffle": True},
         "mutually exclusive")
    _try({"use_radar": True, "radar_mode": "end", "radar_shuffle": True}, "image")


# ---------------------------------------------------------------------------
# 3. source-text guards.
# ---------------------------------------------------------------------------
def check_sources_carry_the_ablation():
    def _src(rel):
        with open(os.path.join(C.REPO, rel)) as fh:
            return fh.read()

    parser_src = _src("networks/train/tasks/semantic/dataset/nuscenes/parser.py")
    assert "_radar_shuffle_map.get(key, key)" in parser_src, \
        "the parser lookup no longer follows the map"
    assert 'sensor.get("radar_shuffle"' in parser_src, \
        "the parser no longer reads the sensor flag"
    assert "radar-{}-shuffle" in _src(
        "networks/train/tasks/semantic/eval_checkpoint.py"), \
        "eval prints no shuffle mode -- an ablation could be read as a radar run"


def main():
    build_fixture(TMP)
    assert radar_files(TMP), "fixture ships no radar archives"
    check("config matches --radar run", check_config_matches_radar_run)
    check("config reports the ablation", check_config_reports_the_ablation)
    check("flags validated", check_flags_are_validated)
    check("pipeline plumbs the flag", check_pipeline_dry_run_plumbs_the_flag)
    check("map is a fixed-point-free single cycle",
          check_map_is_a_fixed_point_free_cycle_and_deterministic)
    check("lookup follows the map", check_lookup_follows_the_map)
    check("only the radar channels move", check_only_the_radar_channels_move)
    check("deterministic across parsers", check_deterministic_across_items)
    check("parser rejects bad combos", check_parser_rejects_bad_sensor_combos)
    check("sources carry the ablation", check_sources_carry_the_ablation)
    if FAILED:
        print("radar_shuffle FAILED ({}):".format(len(FAILED)))
        for name, msg in FAILED:
            print("  - {}: {}".format(name, msg))
        sys.exit(1)
    print("radar_shuffle: all checks passed")


if __name__ == "__main__":
    main()
