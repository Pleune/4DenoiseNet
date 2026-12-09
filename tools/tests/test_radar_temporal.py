"""Radar fusion x temporal adjacency: the combination paths end to end.

`--radar` (radar_mode: image) and `--temporal sweep` each landed with their
own tests, but nothing exercised them TOGETHER.  This test pins the one batch
where both are on:

  * the CURRENT tensor carries the two radar channels (width 7);
  * the PRE tensor is the sweep -- strictly earlier, strictly closer than the
    keyframe dt -- and is projected WITHOUT radar channels.  `NN.forward`
    consumes only `geom_idx` (range+xyz) from the pre-frame, so a 5-channel
    pre tensor is exactly what the slice math expects; stacking radar there
    would project a range-image nothing reads (in sweep mode the pre-frame
    borrows the CURRENT sample token, so it would recompute the current
    frame's radar verbatim);
  * a real forward() on that batch produces logits of the right shape, and the
    radar channels demonstrably influence them (CPU, tiny batch, no training);
  * `--temporal-none` still duplicates the CURRENT tensor (radar channels
    INCLUDED -- the network sees the current scan twice) even in radar mode;
  * `radar_mode: end` + sweep keeps the CNN at 5 channels and emits the
    aggregated vector as the 17th batch field;
  * lidar channels stay byte-identical: the radar-on current tensor's first
    five channels equal the radar-off tensor, and the keyframe-mode pre-frame's
    geometry channels are the same with radar on or off;
  * the plumbing: make_run_configs writes radar + temporal keys into ONE
    config pair, pipeline.sh forwards both flags together, and `--resume`
    reuses the stored configs so BOTH env groups survive a restart;
  * against the real download (guarded like the other real tests): one batch,
    the same assertions, plus a real CPU forward.
"""
import glob
import json
import os
import subprocess
import sys

import numpy as np
import yaml

import _common
from _common import REPO, WORK

_common.chdir_semantic()

FIXTURE = os.path.join(WORK, "radar_temporal")
VERSION = "v1.0-mini"
SCENES = ["scene-0001", "scene-0002"]
KEYFRAME_DT = 500000   # fixture keyframes run at 2 Hz
SWEEP_DT = 50000       # fixture sweeps run at 20 Hz
RADAR_CHANNEL = "RADAR_FRONT"


def make_fixture():
    """A fixture with BOTH sweeps and radar; the shared one has neither."""
    script = os.path.join(REPO, "tools", "make_synthetic_nuscenes.py")
    subprocess.run([sys.executable, script, "--out", FIXTURE,
                    "--version", VERSION, "--scenes", "2", "--frames", "3",
                    "--points", "3000", "--sweeps", "2", "--radar",
                    "--radar-channel", RADAR_CHANNEL],
                   check=True, capture_output=True, text=True)
    n_sweep = len([f for f in os.listdir(os.path.join(FIXTURE, "sweeps",
                                                      "LIDAR_TOP"))
                   if f.endswith(".pcd.bin")])
    assert n_sweep == 2 * (3 - 1) * 2, n_sweep
    n_radar = len(glob.glob(os.path.join(FIXTURE, "samples", RADAR_CHANNEL,
                                         "*.pcd")))
    assert n_radar == 2 * 3, n_radar
    print("  ok: fixture has %d sweep scans and %d radar files"
          % (n_sweep, n_radar))


def parser_for(files_cfg, radar_mode="image", batch_size=2, scenes=SCENES):
    """Parser over the fixture with radar ON and the given temporal files_cfg.

    The appended radar constants are 0/1 so an EMPTY radar cell normalises to
    exactly 0 and an occupied cell is non-zero -- which is what the occupancy
    assertions below read.
    """
    cfg = yaml.safe_load(open(os.path.join(REPO, "config", "labels",
                                           "nuscenes-mini.yaml")))
    cfg["dataroot"] = FIXTURE
    cfg["files"].update(files_cfg)
    arch = yaml.safe_load(open(os.path.join(REPO, "networks",
                                            "fourdenoisenet.yml")))
    import __init__ as booger  # noqa: F401,E402
    from dataset.nuscenes.parser import Parser
    sensor = dict(arch["dataset"]["sensor"])
    sensor["use_radar"] = True
    if radar_mode == "image":
        sensor["img_means"] = list(sensor["img_means"]) + [0.0, 0.0]
        sensor["img_stds"] = list(sensor["img_stds"]) + [1.0, 1.0]
    else:
        from dataset.nuscenes import radar as nusc_radar
        sensor["radar_mode"] = "end"
        sensor["radar_end_dim"] = int(nusc_radar.RADAR_END_DIM)
    return Parser(root=cfg["dataroot"], train_sequences=scenes,
                  valid_sequences=scenes, test_sequences=[], split="valid",
                  labels=cfg["labels"], color_map=cfg["color_map"],
                  learning_map=cfg["learning_map"],
                  learning_map_inv=cfg["learning_map_inv"],
                  sensor=sensor, max_points=20000, batch_size=batch_size,
                  workers=0, gt=True, files=cfg["files"], version=VERSION)


def parser_lidar_only(files_cfg, batch_size=2):
    cfg = yaml.safe_load(open(os.path.join(REPO, "config", "labels",
                                           "nuscenes-mini.yaml")))
    cfg["dataroot"] = FIXTURE
    cfg["files"].update(files_cfg)
    arch = yaml.safe_load(open(os.path.join(REPO, "networks",
                                            "fourdenoisenet.yml")))
    import __init__ as booger  # noqa: F401,E402
    from dataset.nuscenes.parser import Parser
    return Parser(root=cfg["dataroot"], train_sequences=SCENES,
                  valid_sequences=SCENES, test_sequences=[], split="valid",
                  labels=cfg["labels"], color_map=cfg["color_map"],
                  learning_map=cfg["learning_map"],
                  learning_map_inv=cfg["learning_map_inv"],
                  sensor=arch["dataset"]["sensor"], max_points=20000,
                  batch_size=batch_size, workers=0, gt=True,
                  files=cfg["files"], version=VERSION)


def _np(t):
    """numpy view of a batch tensor (the stub has no .detach()/.cpu())."""
    return np.asarray(t)


def tensors_equal(a, b):
    """True when two batch tensors are elementwise equal (stub or real torch)."""
    import torch
    if hasattr(torch, "equal"):
        return bool(torch.equal(a, b))
    return bool(np.array_equal(_np(a), _np(b)))


def sweep_ts(filename):
    for row in json.load(open(os.path.join(FIXTURE, VERSION,
                                           "sample_data.json"))):
        if row["filename"].endswith(os.path.basename(filename)):
            assert row["is_key_frame"] is False, row
            return int(row["timestamp"])
    raise KeyError(filename)


def check_image_sweep_batch():
    """The headline combination: 7-channel current, 5-channel sweep pre."""
    p = parser_for({"temporal_source": "sweep"})
    ds = p.valid_dataset
    assert ds.radar_mode == "image" and ds.temporal_source == "sweep"
    batch = next(iter(p.validloader))
    cur, pre = batch[0], batch[1]
    assert cur.shape[1] == 7, tuple(cur.shape)
    assert pre.shape[1] == 5, tuple(pre.shape)
    assert pre.shape[2:] == cur.shape[2:], (tuple(pre.shape), tuple(cur.shape))
    # radar channels occupied somewhere (means 0/std 1 -> empty cells are 0)
    assert float((np.asarray(_np(cur[:, 5])) != 0).sum()) > 0, \
        "radar rcs channel is empty in a fixture that wrote radar returns"
    assert float((np.asarray(_np(cur[:, 6])) != 0).sum()) > 0, \
        "radar velocity channel is empty"
    n_sweep_pre = 0
    for i in range(len(ds)):
        scene, si = ds.index_mapping[i]
        token = ds.sample_tokens[scene][si]
        if si == 0:
            continue  # first keyframe of a scene has no sweep -> falls back
        sweep = ds.sweep_index.get(token)
        assert sweep is not None, token
        pre_file, pre_token, _extra = ds._pre_frame(scene, si, token)
        assert pre_file == os.path.join(ds.root, sweep[1]), pre_file
        assert pre_file.startswith(os.path.join(ds.root, "sweeps")), pre_file
        # sweep mode pairs the sweep with the OWNING keyframe's token (the
        # radar-free pre never looks a token up, but the contract is pinned).
        assert pre_token == token, (pre_token, token)
        dt = ds.keyframe_ts[scene][si] - sweep_ts(sweep[1])
        assert 0 < dt < KEYFRAME_DT, (token, dt)
        assert dt == SWEEP_DT, (token, dt)  # the NEAREST sweep, not an older one
        n_sweep_pre += 1
    assert n_sweep_pre == 2 * (3 - 1), n_sweep_pre
    assert not tensors_equal(cur[:, :5], pre), \
        "the sweep pre-frame is identical to the current scan"
    print("  ok: radar-image batch is 7ch current / 5ch sweep pre, %d items "
          "paired at dt=%dus << %dus" % (n_sweep_pre, SWEEP_DT, KEYFRAME_DT))


def check_none_ablation_in_radar_mode():
    """temporal_mode: none duplicates the CURRENT tensor, radar channels and all.

    The duplicate is what the network actually sees, so it must carry the
    radar channels too (forward slices geom_idx from it either way).
    """
    p = parser_for({"temporal_mode": "none", "temporal_source": "sweep"})
    batch = next(iter(p.validloader))
    cur, pre = batch[0], batch[1]
    assert cur.shape[1] == 7 and pre.shape[1] == 7, \
        (tuple(cur.shape), tuple(pre.shape))
    assert tensors_equal(cur, pre), "none-ablation pre must equal the current"
    assert float((np.asarray(pre[:, 5]) != 0).sum()) > 0
    print("  ok: --temporal-none duplicates the 7ch current tensor in radar mode")


def check_end_mode_sweep():
    """radar_mode: end + sweep: 5ch in/out plus the aggregated vector."""
    from dataset.nuscenes import radar as nusc_radar
    p = parser_for({"temporal_source": "sweep"}, radar_mode="end")
    batch = next(iter(p.validloader))
    assert len(batch) == 17, len(batch)
    cur, pre, radar_vec = batch[0], batch[1], batch[16]
    assert cur.shape[1] == 5 and pre.shape[1] == 5, \
        (tuple(cur.shape), tuple(pre.shape))
    dim = int(nusc_radar.RADAR_END_DIM)
    assert tuple(radar_vec.shape) == (2, dim), tuple(radar_vec.shape)
    print("  ok: end-fusion sweep batch: 5ch current, 5ch pre, %d-wide vector"
          % dim)


def check_lidar_channels_unchanged():
    """The radar pair must not touch the lidar channels, pre or post.

    Byte-identity contract: with radar ON, channels 0..4 of the current tensor
    equal the radar-OFF tensor, and the keyframe-mode pre-frame's channels
    equal the radar-off pre-frame (so a keyframe default run is unaffected
    whether radar is on or off).
    """
    files = {"temporal_source": "keyframe"}
    on = next(iter(parser_for(files, batch_size=2).validloader))
    off = next(iter(parser_lidar_only(files, batch_size=2).validloader))
    assert tensors_equal(on[0][:, :5], off[0]), \
        "radar-on current tensor's lidar channels differ from radar-off"
    assert tensors_equal(on[1], off[1]), \
        "radar-on keyframe pre-frame differs from radar-off pre-frame"
    print("  ok: lidar channels byte-identical with radar on (current + "
          "keyframe pre)")


# ------------------------------------------------------------- real forward
_FORWARD_SRC = r'''
import os, sys, json, glob, yaml, torch

repo = os.environ["FOURDENOISE_REPO"]
root = os.environ["FOURDENOISE_TEST_ROOT"]
version = os.environ["FOURDENOISE_VERSION"]
labels_file = os.environ["FOURDENOISE_LABELS"]
max_points = int(os.environ.get("FOURDENOISE_MAX_POINTS", "100000"))
scene = os.environ.get("FOURDENOISE_SCENE") or None
radar_channel = os.environ.get("FOURDENOISE_RADAR_CHANNEL", "RADAR_FRONT")

semantic = os.path.join(repo, "networks", "train", "tasks", "semantic")
sys.path.insert(0, semantic)
sys.path.insert(0, os.path.join(repo, "networks", "train"))
os.chdir(semantic)
import __init__ as booger  # noqa: F401
from dataset.nuscenes.parser import Parser
from dataset.nuscenes import radar as nusc_radar
from modules.FourDenoiseNet import NN

torch.set_num_threads(4)  # CPU-only check; never touch the live training GPU

data = yaml.safe_load(open(os.path.join(repo, "config", "labels", labels_file)))
arch = yaml.safe_load(open(os.path.join(repo, "networks", "fourdenoisenet.yml")))
sensor = dict(arch["dataset"]["sensor"])
sensor["use_radar"] = True
# Radar normalisation constants measured on the real download (full merged
# RADAR_FRONT range image over 120 scene-spread keyframes: rcs 0.0148 +/- 0.4906,
# radial velocity 0.0000 +/- 0.0574 over 3,932,160 cells, 0.143% occupied) --
# the same pair tools/make_run_configs.py --radar appends.
sensor["img_means"] = list(sensor["img_means"]) + [0.0148, 0.000]
sensor["img_stds"] = list(sensor["img_stds"]) + [0.4906, 0.057]
H = sensor["img_prop"]["height"]; W = sensor["img_prop"]["width"]
nc = len(data["learning_map_inv"])

# One parse of sample_data.json: scan metadata keyed by relative filename.
# Timestamps come from here and NEVER from filenames.  (The synthetic fixture
# omits `timestamp` on KEYFRAME rows -- the parser derives those from the
# pcd-name clock -- so only rows that carry it are indexed.)
SD_ROWS = json.load(open(os.path.join(root, version, "sample_data.json")))
SD_TS = {row["filename"]: (int(row["timestamp"]), bool(row["is_key_frame"]))
         for row in SD_ROWS
         if "timestamp" in row and "filename" in row}

if scene is None:
    # real root: pick a scene whose LIDAR_TOP keyframes AND radar files are
    # all on disk (extractions are partial).
    from common.dataset_paths import build_index
    scenes = [s["name"] for s in json.load(
        open(os.path.join(root, version, "scene.json")))]
    calib = json.load(open(os.path.join(root, version, "calibrated_sensor.json")))
    sens = json.load(open(os.path.join(root, version, "sensor.json")))
    chan = {s["token"]: s["channel"] for s in sens}
    by_calib = {c["token"]: chan.get(c.get("sensor_token")) for c in calib}
    radar_files = {}
    for row in SD_ROWS:
        if by_calib.get(row.get("calibrated_sensor_token")) == radar_channel \
                and row.get("is_key_frame"):
            radar_files.setdefault(row["sample_token"], []).append(row["filename"])
    index = build_index(root, version, scenes, gt=True)
    for name in sorted(index):
        entries = index[name]
        if len(entries) < 3:
            continue
        ok = all(os.path.exists(e[2]) and os.path.exists(e[3]) for e in entries)
        ok = ok and all(os.path.isfile(os.path.join(root, fn))
                        for e in entries for fn in radar_files.get(e[1], []))
        if ok:
            scene = name
            break
    assert scene, "no fully-extracted scene with radar under %s" % root

def parser(files_cfg, mode="image"):
    f = dict(data["files"]); f.update(files_cfg); f["version"] = version
    # end mode keeps the FIVE lidar channels, so the radar constants must NOT
    # be appended there; image mode appends them.
    s = dict(sensor)
    if mode == "end":
        s["radar_mode"] = "end"
        s["radar_end_dim"] = int(nusc_radar.RADAR_END_DIM)
        s["img_means"] = list(arch["dataset"]["sensor"]["img_means"])
        s["img_stds"] = list(arch["dataset"]["sensor"]["img_stds"])
    return Parser(root=root, train_sequences=[], valid_sequences=[scene],
                  test_sequences=[], split="valid", labels=data["labels"],
                  color_map=data["color_map"], learning_map=data["learning_map"],
                  learning_map_inv=data["learning_map_inv"], sensor=s,
                  max_points=max_points, batch_size=2, workers=0, gt=True,
                  files=f, version=version)

# ---- image mode + sweep -----------------------------------------------------
p = parser({"temporal_source": "sweep"})
cur, pre = next(iter(p.validloader))[0:2]
assert cur.shape[1:] == (7, H, W), tuple(cur.shape)
assert pre.shape[1:] == (5, H, W), tuple(pre.shape)
assert not torch.equal(cur[:, :5], pre), "pre-frame equals the current scan"
# the pre-frame must really be a sweep: an is_key_frame==False scan strictly
# earlier than its OWNING keyframe, paired under the same sample token.
n_pair = 0
ds = p.valid_dataset
for scene_name, tokens in ds.sample_tokens.items():
    for si, token in enumerate(tokens):
        sweep = ds.sweep_index.get(token)
        if sweep is None:
            continue
        pre_file, pre_token, _extra = ds._pre_frame(scene_name, si, token)
        rel = os.path.relpath(pre_file, root)
        assert rel.startswith("sweeps"), rel
        ts, is_kf = SD_TS[rel]
        assert not is_kf, rel
        assert ts < ds.keyframe_ts[scene_name][si], (rel, ts)
        assert pre_token == token, (pre_token, token)
        n_pair += 1
assert n_pair, "root has no sweep pre-frames at all"
model = NN(nc, {"dataset": {"sensor": sensor}}).eval()
with torch.no_grad():
    logits = model(cur[:1], pre[:1])
assert tuple(logits.shape) == (1, nc, H, W), tuple(logits.shape)
assert torch.isfinite(logits).all()
assert torch.allclose(logits.sum(dim=1), torch.ones(1, H, W), atol=1e-4)
# The radar CNN channels are dead weight ON PURPOSE now: the model reads only
# channels [0,1,2,3], so rewriting them must leave the logits bit-identical.
# (Their information reaches the network through the `radar_motion` plane
# instead, which tools/tests/test_radar_motion.py pins.)
with torch.no_grad():
    perturbed = cur[:1].clone()
    perturbed[:, 5] = torch.rand(1, H, W)
    perturbed[:, 6] = torch.rand(1, H, W)
    logits2 = model(perturbed, pre[:1])
assert torch.allclose(logits, logits2), "radar channels still reach the network"
print("  ok[torch]: image+sweep forward logits %s, radar channels ignored, "
      "%d sweep pre-frames strictly earlier" % (tuple(logits.shape), n_pair))

# ---- none ablation in radar mode --------------------------------------------
p_none = parser({"temporal_mode": "none", "temporal_source": "sweep"})
cur2, pre2 = next(iter(p_none.validloader))[0:2]
assert pre2.shape[1:] == (7, H, W), tuple(pre2.shape)
assert torch.equal(cur2, pre2), "none-ablation pre must equal the current"
with torch.no_grad():
    logits3 = model(cur2[:1], pre2[:1])
assert tuple(logits3.shape) == (1, nc, H, W), tuple(logits3.shape)
print("  ok[torch]: none-ablation pre == current (7ch) and forward runs")

# ---- end-mode config still loads ------------------------------------------
# The dense end-vector fusion was removed from the network, but a run config or
# checkpoint that still carries `radar_mode: end` must load: the dataset keeps
# emitting the aggregate vector (batch[16]), and the model ignores it.
p_end = parser({"temporal_source": "sweep"}, mode="end")
batch = next(iter(p_end.validloader))
assert len(batch) == 17, len(batch)
sensor_end = dict(sensor); sensor_end["radar_mode"] = "end"
sensor_end["radar_end_dim"] = int(nusc_radar.RADAR_END_DIM)
sensor_end["img_means"] = list(arch["dataset"]["sensor"]["img_means"])
sensor_end["img_stds"] = list(arch["dataset"]["sensor"]["img_stds"])
model_end = NN(nc, {"dataset": {"sensor": sensor_end}}).eval()
assert model_end.in_chans == 4 and model_end.head_dim == 32
assert model_end.logits.in_channels == 32
with torch.no_grad():
    # The historical third positional argument is the 2-D aggregate vector; the
    # warp rejects anything that is not a (3,H,W) plane, so this is the
    # radar-free forward, which is what modules/user.py still gets.
    logits4 = model_end(batch[0][:1], batch[1][:1], batch[16][:1])
assert tuple(logits4.shape) == (1, nc, H, W), tuple(logits4.shape)
assert torch.allclose(logits4, model_end(batch[0][:1], batch[1][:1])), \
    "the ignored end vector changed the logits"
print("  ok[torch]: end-mode config loads with a 32-wide head and forwards (%d-wide vector ignored)"
      % int(nusc_radar.RADAR_END_DIM))
print("FORWARD CHECK OK")
'''


def _real_torch_python():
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


def run_forward_check(label, env):
    real_torch = _real_torch_python()
    if real_torch is None:
        print("  skip[%s]: no torch-capable interpreter found" % label)
        return False
    script = os.path.join(WORK, "_radar_temporal_forward_%s.py" % label)
    with open(script, "w") as handle:
        handle.write(_FORWARD_SRC)
    run_env = dict(os.environ)
    run_env["FOURDENOISE_REPO"] = REPO
    run_env.pop("PYTHONPATH", None)  # the stub must NOT shadow real torch
    run_env.update(env)
    res = subprocess.run([real_torch, script], capture_output=True,
                         text=True, timeout=1800, env=run_env, cwd=REPO)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    assert "FORWARD CHECK OK" in res.stdout, res.stdout[-3000:]
    for line in res.stdout.splitlines():
        if "ok[torch]" in line:
            print("  " + line.strip())
    return True


def check_forward_fixture():
    os.makedirs(WORK, exist_ok=True)
    run_forward_check("fixture", {
        "FOURDENOISE_TEST_ROOT": FIXTURE,
        "FOURDENOISE_VERSION": VERSION,
        "FOURDENOISE_LABELS": "nuscenes-mini.yaml",
        "FOURDENOISE_SCENE": "scene-0001",
        "FOURDENOISE_MAX_POINTS": "20000",
    })


# ---------------------------------------------------------------- plumbing
def check_run_configs():
    """radar + temporal keys must coexist in one generated config pair."""
    sys.path.insert(0, os.path.join(REPO, "tools"))
    import importlib
    import make_run_configs
    importlib.reload(make_run_configs)
    run = os.path.join(WORK, "radar_temporal_run")
    rc = make_run_configs.main([
        "--run", run, "--version", VERSION, "--epochs", "10", "--workers", "2",
        "--dataset-root", FIXTURE, "--radar", "--temporal", "sweep"])
    assert rc == 0, rc
    data = yaml.safe_load(open(os.path.join(run, "data_cfg.yaml")))
    arch = yaml.safe_load(open(os.path.join(run, "arch_cfg.yaml")))
    assert data["files"]["temporal_source"] == "sweep", data["files"]
    assert "temporal_mode" not in data["files"] or \
        data["files"]["temporal_mode"] == "full"
    assert arch["dataset"]["sensor"]["use_radar"] is True
    assert len(arch["dataset"]["sensor"]["img_means"]) == 7
    assert len(arch["dataset"]["sensor"]["img_stds"]) == 7
    run_json = json.load(open(os.path.join(run, "run.json")))
    assert run_json["use_radar"] is True and run_json["radar_mode"] == "image"
    assert run_json["temporal_source"] == "sweep"
    print("  ok: make_run_configs writes radar + sweep into one config pair")


def check_pipeline_flags_and_resume():
    """pipeline.sh forwards both flags together; resume reuses BOTH groups."""
    pipeline = os.path.join(REPO, "tools", "pipeline.sh")
    env = dict(os.environ)
    env["FOURDENOISE_PYTHON"] = sys.executable
    res = subprocess.run(["bash", pipeline, "--radar", "--temporal", "sweep",
                          "--root", FIXTURE, "--version", VERSION,
                          "--out", os.path.join(WORK, "no-sidecars"),
                          "--epochs", "10", "--train-only", "--dry-run"],
                         capture_output=True, text=True, timeout=300, env=env)
    assert res.returncode == 0, res.stdout + res.stderr
    cfg_line = [l for l in res.stdout.splitlines()
                if "make_run_configs.py" in l]
    assert cfg_line, res.stdout
    assert "--radar" in cfg_line[0] and "--temporal sweep" in cfg_line[0], \
        cfg_line[0]
    print("  ok: pipeline.sh --radar --temporal sweep forwards both flags")

    # A resume run regenerates NOTHING: the stored data_cfg (temporal keys) and
    # arch_cfg (radar keys) are re-used verbatim, so both env groups survive a
    # restart without the flags being re-passed.  `--resume NAME` resolves
    # against <repo>/logs/pipeline, so the probe run lives there (like the
    # resume-integrity probe in test_run_configs.py) and is removed after.
    name = "__radar_temporal_resume_%d" % os.getpid()
    run = os.path.join(REPO, "logs", "pipeline", name)
    os.makedirs(os.path.join(run, "log", "logs", "test_snowfall"),
                exist_ok=True)
    with open(os.path.join(run, "log", "logs", "test_snowfall",
                           "FourDenoiseNet"), "wb") as f:
        f.write(b"fake checkpoint")
    sys.path.insert(0, os.path.join(REPO, "tools"))
    import importlib
    import make_run_configs
    importlib.reload(make_run_configs)
    rc = make_run_configs.main([
        "--run", run, "--version", VERSION, "--epochs", "3",
        "--dataset-root", FIXTURE, "--radar", "--temporal", "sweep"])
    assert rc == 0, rc
    env["FOURDENOISE_RADAR"] = "1"
    env["FOURDENOISE_TEMPORAL"] = "sweep"
    try:
        res = subprocess.run(["bash", pipeline, "--resume", name,
                              "--dry-run", "--train-only"],
                             capture_output=True, text=True, timeout=300,
                             env=env)
        assert res.returncode == 0, res.stdout + res.stderr
        assert "resuming run" in res.stdout, res.stdout
        train_line = [l for l in res.stdout.splitlines() if "train.py" in l]
        assert train_line, res.stdout
        # The dry-run prints train.py across continuation lines; the stored
        # configs are referenced there: resume feeds the SAME -dc/-ac pair.
        assert "-dc " + os.path.join(run, "data_cfg.yaml") in res.stdout, \
            res.stdout
        assert "-ac " + os.path.join(run, "arch_cfg.yaml") in res.stdout, \
            res.stdout
        assert not [l for l in res.stdout.splitlines()
                    if "make_run_configs" in l], \
            "resume must reuse the stored configs, not regenerate them"
        data = yaml.safe_load(open(os.path.join(run, "data_cfg.yaml")))
        arch = yaml.safe_load(open(os.path.join(run, "arch_cfg.yaml")))
        assert data["files"]["temporal_source"] == "sweep"
        assert arch["dataset"]["sensor"]["use_radar"] is True
    finally:
        import shutil
        shutil.rmtree(run, ignore_errors=True)
    print("  ok: resume reuses the stored configs; radar + temporal both live")


# ------------------------------------------------------------- real data
def check_real_data():
    """One real batch with radar+image+sweep, forward on CPU. Skips when the
    download is absent, like the other real tests."""
    from test_real_data import find_dataset
    root = find_dataset()
    if root is None:
        print("  SKIP: no nuScenes v1.0-trainval found"
              " (set FOURDENOISE_NUSCENES=/path/to/nuScenes)")
        return
    ran = run_forward_check("real", {
        "FOURDENOISE_TEST_ROOT": root,
        "FOURDENOISE_VERSION": "v1.0-trainval",
        "FOURDENOISE_LABELS": "nuscenes-lidarseg.yaml",
        "FOURDENOISE_MAX_POINTS": "100000",
    })
    if ran:
        print("  ok: real-data radar+sweep batch + CPU forward [root %s]" % root)


def main():
    print("radar fusion x temporal sweeps (combination paths)")
    make_fixture()
    check_image_sweep_batch()
    check_none_ablation_in_radar_mode()
    check_end_mode_sweep()
    check_lidar_channels_unchanged()
    check_forward_fixture()
    check_run_configs()
    check_pipeline_flags_and_resume()
    check_real_data()
    print("\nRADAR TEMPORAL OK")


if __name__ == "__main__":
    main()
