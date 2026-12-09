#!/usr/bin/env python3
"""Warm-start equivalence: the warp model must reproduce the radar-channel model.

The run we want to continue from (the radar-empty 360-epoch run) trained a
network whose first convolution had SIX input channels -- geometry plus the two
radar channels -- and those radar channels were fed a constant.  The new network
has FOUR input channels and gets its radar information from a velocity plane
instead, so its checkpoint cannot be loaded verbatim: `KNNBlock.range_weight`
is (6, 32, 3, 3) in the file and (4, 32, 3, 3) in the model.

`load_pretrained_compat` slices the leading dimension.  That is only correct
because the extra rows multiplied zeros, so this test proves the claim rather
than asserting it: it loads the REAL checkpoint into the OLD class from git HEAD
and into the NEW class, feeds both the same batch with zero radar channels, and
requires the logits to agree to 1e-4.  If a future edit renames a parameter,
re-orders channels, or changes the head, this test is the one that notices --
the failure mode is a warm start that silently re-initializes weights.

Needs real torch and the real checkpoint; skips (exit 0) when either is
missing, so a numpy-only interpreter still passes the suite.
"""
import glob
import importlib.util
import os
import subprocess
import sys

import _common as C

CKPT = os.path.join(C.REPO, "logs", "pipeline", "2026-12-08-171726-empty360",
                    "log", "logs", "2026-12-08-17:28snowfall", "FourDenoiseNet")
OLD_SRC = "networks/train/tasks/semantic/modules/FourDenoiseNet.py"
TMP = os.path.join(C.WORK, "warm_start")

_COMPAT_SRC = '''
import importlib.util
import os
import sys

repo = os.environ["FOURDENOISE_REPO"]
sem = os.path.join(repo, "networks", "train", "tasks", "semantic")
sys.path.insert(0, sem)
sys.path.insert(0, os.path.join(repo, "networks", "train"))
os.chdir(sem)
import torch
import yaml
import __init__ as booger  # noqa: F401
from modules.FourDenoiseNet import NN as NEW_NN
from modules.FourDenoiseNet import load_pretrained_compat, _compat_summary

torch.set_grad_enabled(False)
torch.manual_seed(0)

# The class the checkpoint was trained with, straight out of git HEAD.  It is
# loaded as a separate module so the working-tree version cannot shadow it.
old_path = os.environ["FOURDENOISE_OLD_MODULE"]
spec = importlib.util.spec_from_file_location("old_fourdenoisenet", old_path)
old_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old_mod)

params = yaml.safe_load(open(os.path.join(repo, "networks", "fourdenoisenet.yml")))
sensor = params["dataset"]["sensor"]
# The empty run stacked one (rcs, velocity) pair, so its KNN saw six channels.
sensor["use_radar"] = True
sensor["radar_mode"] = "image"
sensor["radar_channels"] = ["RADAR_FRONT"]
sensor.setdefault("img_means", [0.0] * 5)
sensor.setdefault("img_stds", [1.0] * 5)
sensor["img_means"] = list(sensor["img_means"])[:5] + [0.0, 1.0]
sensor["img_stds"] = list(sensor["img_stds"])[:5] + [1.0, 1.0]

nclasses = 3
ckpt = torch.load(os.environ["FOURDENOISE_CKPT"], map_location="cpu",
                  weights_only=False)
state = ckpt["state_dict"]

old_model = old_mod.NN(nclasses, params).eval()
old_model.load_state_dict(state, strict=True)   # proves the file matches HEAD
assert old_model.in_chans == 6, old_model.in_chans

new_model = NEW_NN(nclasses, params).eval()
assert new_model.in_chans == 4, new_model.in_chans
report = load_pretrained_compat(new_model, ckpt)
print("compat:", _compat_summary(report))

sliced = [entry for entry in report["sliced"] if "KNNBlock.range_weight" in entry]
assert sliced, "the six-channel KNN weight was not sliced: {}".format(report["sliced"])
assert "(6, 32, 3, 3) -> (4, 32, 3, 3)" in sliced[0], sliced[0]
fresh = sorted(report["missing"])
assert fresh == ["motion_warp.gate.bias", "motion_warp.gate.weight"], fresh
assert not report["unexpected"], report["unexpected"]
assert not report["skipped"], report["skipped"]
# `KNN_conv` multiplies `range_weight.view(out, -1)` against a CHANNEL-MAJOR
# gather, so the equivalent 4-channel weight keeps the output-row mapping and
# drops the trailing channel-major columns -- a plain `[:4]` slice would
# re-pair rows with channels and change the function.
want = state["KNNBlock.range_weight"].reshape(32, -1)[:, :4 * 9].reshape(4, 32, 3, 3)
assert torch.equal(new_model.KNNBlock.range_weight.data, want), \
    "the KNN weight remap is not the channel-major slice"
assert float(new_model.motion_warp.gate.weight.abs().max()) == 0.0
assert float(new_model.motion_warp.gate.bias.abs().max()) == 0.0

# Same batch, radar channels zero: the channels the old model saw but that
# contributed nothing, and the channels the new model ignores entirely.
H, W = 64, 1920
x = torch.zeros(1, 10, H, W)
x[:, 0] = torch.rand(1, 1, H, W) * 55.0 + 1.0            # range
x[:, 1] = (torch.rand(1, 1, H, W) - 0.5) * 60.0          # x
x[:, 2] = (torch.rand(1, 1, H, W) - 0.5) * 60.0          # y
x[:, 3] = (torch.rand(1, 1, H, W) - 0.5) * 4.0           # z
x[:, 4] = torch.rand(1, 1, H, W)                         # intensity (ignored)
x[:, 5:] = 0.0                                           # radar: all zero
pre_x = x.clone()

old_logits = old_model(x, pre_x)
new_logits = new_model(x, pre_x)
assert old_logits.shape == new_logits.shape, (old_logits.shape, new_logits.shape)
max_diff = float((old_logits - new_logits).abs().max())
assert max_diff <= 1e-4, "warm start changed the function: max |diff| = {}".format(max_diff)
assert torch.allclose(old_logits, new_logits, atol=1e-4), max_diff
print("allclose atol=1e-4  max|diff| = {:.3e}".format(max_diff))

# And a zero motion plane leaves the warm-started model exactly where it was --
# the gate is what makes the warp free at step 0.
same = new_model(x, pre_x, motion=torch.zeros(1, 3, H, W))
assert torch.equal(same, new_logits), "zero plane moved the logits"

# A plane with a live gate DOES move them, so the branch is wired, not inert.
new_model.motion_warp.gate.weight.data.fill_(1.0)
plane = torch.zeros(1, 3, H, W)
plane[:, 2] = 1.0
plane[:, 1] = -0.01
moved = new_model(x, pre_x, motion=plane)
assert not torch.allclose(moved, new_logits), "the motion plane reaches nothing"
assert torch.isfinite(moved).all()
print("COMPAT CHECK OK")
'''


def _torch_python():
    """A real-torch interpreter, or None (mirrors test_radar_pipeline)."""
    candidates = []
    for var in ("FOURDENOISE_TORCH_PYTHON", "FOURDENOISE_PYTHON"):
        if os.environ.get(var):
            candidates.append(os.environ[var])
    for pattern in ("*-4denoisenet-xpu-env/bin/python3", "*-python3*-env/bin/python3"):
        candidates += sorted(glob.glob(os.path.join("/nix/store", pattern)))
    for py in candidates:
        if not py or not os.path.exists(py):
            continue
        try:
            probe = subprocess.run([py, "-c", "import torch, yaml"],
                                   capture_output=True, timeout=120)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if probe.returncode == 0:
            return py
    return None


def _old_module_path():
    # Newest commit whose OLD_SRC blob still had the radar-channel model
    # (HEAD is the warp commit itself, which removed radar_idx).
    revs = subprocess.run(["git", "log", "--format=%H", "--", OLD_SRC],
                          cwd=C.REPO, capture_output=True, text=True,
                          timeout=120).stdout.split()
    res = None
    for rev in revs:
        r = subprocess.run(["git", "show", rev + ":" + OLD_SRC], cwd=C.REPO,
                           capture_output=True, text=True, timeout=120)
        if r.returncode == 0 and "self.radar_idx" in r.stdout:
            res = r
            break
    assert res is not None, \
        "no commit touching {} still contains self.radar_idx".format(OLD_SRC)
    os.makedirs(TMP, exist_ok=True)
    path = os.path.join(TMP, "old_fourdenoisenet.py")
    with open(path, "w") as fh:
        fh.write(res.stdout)
    return path


def main():
    if not os.path.isfile(CKPT):
        print("skip[warm-start]: checkpoint {} is not present".format(CKPT))
        return 0
    py = _torch_python()
    if py is None:
        print("skip[warm-start]: no real-torch interpreter found")
        return 0
    old_path = _old_module_path()
    res = subprocess.run([py, "-c", _COMPAT_SRC], cwd=C.REPO, capture_output=True,
                         text=True, timeout=1800,
                         env=dict(os.environ, FOURDENOISE_REPO=C.REPO,
                                  FOURDENOISE_CKPT=CKPT,
                                  FOURDENOISE_OLD_MODULE=old_path,
                                  MPLBACKEND="Agg"))
    out = res.stdout + res.stderr
    if res.returncode != 0 or "COMPAT CHECK OK" not in res.stdout:
        print(out[-4000:])
        return 1
    for line in res.stdout.strip().splitlines():
        print("  " + line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
