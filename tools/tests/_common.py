"""Shared setup for the nuScenes migration test suite.

Everything here is test-only scaffolding.  Real torch is not required: the
numpy-backed stub in `tools/torchstub` is prepended to `sys.path`.

The synthetic dataset and the config fixtures live under a temp directory so a
test run never touches the repo's real config files.
"""
import json
import os
import sys

import numpy as np
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STUB = os.path.join(REPO, "tools", "torchstub")
TRAIN = os.path.join(REPO, "networks", "train")
SEMANTIC = os.path.join(TRAIN, "tasks", "semantic")
WORK = os.environ.get("FOURDENOISE_TESTDIR", "/tmp/fourdenoise_nusc_tests")
SYNTH = os.path.join(WORK, "synth")
PREDS = os.path.join(WORK, "preds")

# `dataset/nuscenes/parser.py` and `evaluate_iou.py` do `import __init__ as
# booger`, so the semantic task directory must be the working directory.
for p in (STUB, TRAIN, SEMANTIC):
    if p not in sys.path:
        sys.path.insert(0, p)


def synth_cfg(split=None, dataroot=SYNTH, base="nuscenes-mini.yaml", name=None):
    """Write a data config with `dataroot`/`split` overridden; return its path."""
    os.makedirs(WORK, exist_ok=True)
    src = os.path.join(REPO, "config", "labels", base)
    cfg = yaml.safe_load(open(src))
    cfg["dataroot"] = dataroot
    if split is not None:
        cfg["split"] = dict(split)
    out = os.path.join(WORK, name or ("cfg_%s.yaml" % base))
    with open(out, "w") as f:
        yaml.safe_dump(cfg, f)
    return out


def chdir_semantic():
    os.chdir(SEMANTIC)


def run_script(script, args, timeout=600):
    """Run a repo script as a subprocess with the stub on PYTHONPATH."""
    import subprocess
    env = dict(os.environ)
    env["PYTHONPATH"] = STUB + os.pathsep + TRAIN + os.pathsep + env.get(
        "PYTHONPATH", "")
    return subprocess.run([sys.executable, os.path.join(SEMANTIC, script)] + args,
                          capture_output=True, text=True, env=env, cwd=SEMANTIC,
                          timeout=timeout)


def write_predictions(cfg, pred_root, split="valid", mode="oracle", flip=0.2):
    """Write infer.py-format int32 predictions for every scan in `split`.

    mode: "oracle" (copy the GT ids), "all_clean", "all_noise", "inverted".
    """
    from common.dataset_paths import Layout
    layout = Layout(cfg["dataroot"], cfg)
    inv = {int(k): int(v) for k, v in cfg["learning_map_inv"].items()}
    # raw id -> xentropy id, so "is this point clean GT?" is answered by the same
    # LUT the training code uses (nuScenes clean GT is raw 24, not raw 1).
    lut = np.zeros(256, dtype=np.int64)
    for raw, xent in cfg["learning_map"].items():
        lut[int(raw) % 256] = int(xent)
    written = []
    # Seed ONCE, outside the per-scan loop: re-seeding inside would give every
    # scan the identical flip pattern (harmless for the modes here, but wrong
    # for the oracle+flip mode the encoding test uses).
    rng = np.random.default_rng(0)
    for scene in cfg["split"].get(split, []):
        # entries: (timestamp, sample_token, scan_path, label_path).  Prediction
        # files are keyed by the SCAN STEM (Layout.scan_token), which is not the
        # sample token on real nuScenes, so derive the key from the scan path.
        entries = layout.scene_entries(scene)
        if not entries:
            continue
        layout.create_prediction_dir(pred_root, scene)
        for _ts, token, scan_path, label_path in entries:
            gt = np.fromfile(label_path, dtype=np.uint8)
            clean_gt = lut[gt] == 1
            if mode == "oracle":
                raw = gt
            elif mode == "all_clean":
                raw = np.full(gt.shape, inv[1], dtype=np.int64)
            elif mode == "all_noise":
                raw = np.full(gt.shape, inv[2], dtype=np.int64)
            elif mode == "inverted":
                raw = np.where(clean_gt, inv[2], inv[1]).astype(np.int64)
            else:
                raise ValueError(mode)
            if mode == "oracle" and flip:
                sel = clean_gt & (rng.random(gt.shape) < flip)
                raw = np.where(sel, inv[2], gt).astype(np.int64)
            path = os.path.join(layout.prediction_dir(pred_root, scene),
                                layout.scan_token(scan_path) + ".label")
            raw.astype(np.int32).tofile(path)
            written.append(path)
    return written


def weather_of(cfg, scene):
    """Scene description -> weather bucket, using the repo's own matcher."""
    from common.dataset_paths import weather_key
    with open(os.path.join(cfg["dataroot"], cfg["version"], "scene.json")) as f:
        descs = {s["name"]: s.get("description", "") for s in json.load(f)}
    return weather_key(descs.get(scene, ""), cfg.get("weather"))
