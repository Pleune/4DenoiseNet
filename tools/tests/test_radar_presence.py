#!/usr/bin/env python3
"""W2: the radar-presence noise prior (zero-initialized logit bias).

What this test defends
----------------------
``RadarPresenceBias`` turns the motion plane's ``valid`` channel (ch2: 1.0
measured, 0.5 beam-filled, 0.0 nothing) into a per-class logit offset, pooled
over a wide kernel so one scatterer nudges the whole blob it sits in.  The arm
is only worth measuring if four properties hold, and all four break silently:

1. **Step 0 is the un-biased function.**  The 1x1 conv's weight AND bias are
   zero-initialized, so a fresh module adds exactly ``0``.  If either were
   default-initialized, warm-starting a radar-free checkpoint would shift every
   logit and the baseline comparison would be meaningless.
2. **The bias is driven by radar presence, not by a constant.**  With nonzero
   weights the added term must follow the pooled valid map: zero where no beam
   measured anything, class-dependent where one did.  A bias that only added a
   per-class constant would be a learnable prior over class frequencies and
   would say nothing about radar.
3. **A baseline run is untouched.**  ``NN`` gets a ``presence`` attribute only
   when the config asks for it, so the baseline state dict stays exactly what a
   radar-free checkpoint holds and its forward is bit-identical.
4. **The config actually produces the arm.**  ``--radar-presence`` must write
   ``radar_presence`` and the plane the bias pools; a bias with no plane in the
   batch is a no-op that reports a clean number for the wrong experiment.
5. **The bias arm alone does not warp.**  A --radar-presence run still receives
   the dataset motion plane, so ``radar_warp: false`` must remove the warp
   module entirely: scores move only through the presence bias.  Runs with no
   ``radar_warp`` key keep the warp (default true), so every pre-existing
   checkpoint loads unchanged.

Plus ``--seed``: it must be accepted, must reject a non-integer, and must seed
BEFORE the model is constructed (otherwise the head initialization -- and with
it the comparison between two arms -- is not reproducible).

The torch halves need real torch and are SKIPPED, not failed, when no torch
interpreter is discoverable (same convention as ``test_radar_motion``).
"""
import glob
import json
import os
import subprocess
import sys

import yaml

import _common as C
from test_run_configs import run_configs, _make_sidecar_tree

FAILED = []

SEM = os.path.join(C.REPO, "networks", "train", "tasks", "semantic")
TRAIN = os.path.join(SEM, "train.py")

# Small grid: the bias is a 1x1 conv, so nothing here needs the real 64x1920
# raster, and the NN halves stay cheap.
NC, H, W = 6, 32, 64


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


def _torch_python():
    """A real-torch interpreter, or None (mirrors test_radar_motion)."""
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


# The in-process interpreter resolves `torch` to tools/torchstub (numpy-backed),
# whose nn has no Conv2d/max_pool2d, so every torch assertion runs in a child
# with the real interpreter -- same trick as test_radar_motion's warp half.
_PRE = '''
import os
import sys

repo = os.environ["FOURDENOISE_REPO"]
sys.path.insert(0, os.path.join(repo, "networks", "train", "tasks", "semantic"))
sys.path.insert(0, os.path.join(repo, "networks", "train"))
os.chdir(os.path.join(repo, "networks", "train", "tasks", "semantic"))
import torch
import torch.nn.functional as F
import __init__ as booger  # noqa: F401  (namespace the module's imports expect)
from modules.FourDenoiseNet import NN, RadarPresenceBias, RadarMotionWarp, load_pretrained_compat

torch.manual_seed(0)
NC, H, W = %d, %d, %d
''' % (NC, H, W)


def torch_run(body):
    """Run `body` on a real-torch interpreter and require its sentinel."""
    py = _torch_python()
    if py is None:
        return None
    res = subprocess.run([py, "-c", _PRE + body], cwd=C.REPO,
                         capture_output=True, text=True, timeout=900,
                         env=dict(os.environ, FOURDENOISE_REPO=C.REPO,
                                  MPLBACKEND="Agg"))
    assert res.returncode == 0, (res.stdout[-2000:] + res.stderr[-3000:])
    assert "PRESENCE OK" in res.stdout, res.stdout[-500:] + res.stderr[-1500:]
    return res.stdout


# A footprint of radar returns on an otherwise empty valid map, so "no radar
# here" and "radar here" are both present in the same forward.
_PATCH_VALID = '''
motion = torch.zeros(2, 3, H, W)
motion[0, 2, 8:16, 8:16] = 1.0
motion[1, 2] = 0.0
'''


def check_identity_at_init():
    out = torch_run('''
scores = torch.randn(2, NC, H, W)
bias = RadarPresenceBias(NC).eval()
assert sorted(bias.state_dict()) == ["conv.bias", "conv.weight"], \\
    sorted(bias.state_dict())
assert tuple(bias.conv.weight.shape) == (NC, 1, 1, 1), \\
    tuple(bias.conv.weight.shape)
assert int(bias.conv.weight.abs().sum()) == 0, "conv weight must be zero-init"
assert int(bias.conv.bias.abs().sum()) == 0, "conv bias must be zero-init"
''' + _PATCH_VALID + '''
g = F.max_pool2d(motion[:, 2:3, ...], kernel_size=9, stride=1, padding=4)
assert g.max() == 1.0, "the pooled valid map must carry the radar footprint"
out = bias(scores, motion)
assert out.shape == scores.shape, tuple(out.shape)
assert torch.equal(out, scores), "a fresh bias must be the exact identity"
assert bias.pool_kernel == 9, bias.pool_kernel
print("PRESENCE OK")
''')
    if out is None:
        print("  skip[identity]: no real-torch interpreter found")


def check_nonzero_bias_moves_scores():
    out = torch_run('''
scores = torch.randn(2, NC, H, W)
bias = RadarPresenceBias(NC).eval()
bias.conv.weight.data.normal_(0.0, 1.0)
''' + _PATCH_VALID + '''
out = bias(scores, motion)
delta = out - scores
assert delta.shape == scores.shape, tuple(delta.shape)
assert not torch.equal(out, scores), "nonzero weights must move the scores"
g = F.max_pool2d(motion[:, 2:3, ...], kernel_size=9, stride=1, padding=4)
assert torch.allclose(delta, bias.conv(g), atol=1e-6), \\
    "the offset must be conv(max_pool(valid))"
# Nothing measured in batch item 1 => the prior contributes NOTHING there.
assert float(delta[1].abs().max()) == 0.0, float(delta[1].abs().max())
# Inside item 0's footprint it is nonzero, and far from it it is zero again:
# the bias tracks radar presence rather than a global constant.
inside = float(delta[0, :, 12, 12].abs().max())
outside = float(delta[0, :, H - 1, W - 1].abs().max())
assert inside > 0.0, inside
assert outside == 0.0, outside
assert float(delta[0, :, 12, 12].std()) > 0.0, \\
    "each class needs its own offset"
print("PRESENCE OK")
''')
    if out is None:
        print("  skip[bias]: no real-torch interpreter found")


def check_nn_without_presence_untouched():
    out = torch_run('''
params = {"dataset": {"sensor": {"use_radar": True, "radar_mode": "image"}}}
model = NN(NC, params).eval()
assert not hasattr(model, "presence"), \\
    "a baseline NN must have no presence attribute at all"
x = torch.rand(1, 7, H, W)
pre = torch.rand(1, 7, H, W)
plain = model(x, pre)
motion = torch.zeros(1, 3, H, W)
motion[0, 2, 8:16, 8:16] = 1.0
with_plane = model(x, pre, motion=motion)
assert plain.shape == with_plane.shape, (tuple(plain.shape), tuple(with_plane.shape))
assert torch.equal(plain, with_plane), \\
    "forward must be unchanged when the run has no presence prior"
assert sorted(k for k in model.state_dict() if k.startswith("presence.")) == []
print("PRESENCE OK")
''')
    if out is None:
        print("  skip[baseline-nn]: no real-torch interpreter found")


def check_nn_with_presence_applies_bias():
    out = torch_run('''
params = {"radar_presence": True,
          "dataset": {"sensor": {"use_radar": True, "radar_mode": "image"}}}
model = NN(NC, params).eval()
assert hasattr(model, "presence"), "radar_presence: true must build the bias"
assert int(model.presence.conv.weight.abs().sum()) == 0
x = torch.rand(1, 7, H, W)
pre = torch.rand(1, 7, H, W)
motion = torch.zeros(1, 3, H, W)
motion[0, 2, 8:16, 8:16] = 1.0
plain = model(x, pre)
started = model(x, pre, motion=motion)
assert torch.equal(started, plain), \\
    "step 0 of the presence arm must equal the un-biased forward"
model.presence.conv.weight.data.normal_(0.0, 1.0)
biased = model(x, pre, motion=motion)
assert biased.shape == plain.shape
assert not torch.allclose(biased, plain), "the trained bias must reach the scores"
# Scores are softmax output, so the footprint is where the change lives; a
# pixel with no radar underneath must still match the un-biased forward.
same = torch.allclose(biased[0, :, H - 1, W - 1], plain[0, :, H - 1, W - 1])
assert same, "no radar at that pixel => no bias there"
assert torch.equal(model(x, pre), plain), "motion=None must skip the bias"
print("PRESENCE OK")
''')
    if out is None:
        print("  skip[presence-nn]: no real-torch interpreter found")


def check_warm_start_without_presence_keys():
    out = torch_run('''
base = {"dataset": {"sensor": {"use_radar": True, "radar_mode": "image"}}}
old = NN(NC, base).eval()
ckpt = {"state_dict": {k: torch.full_like(v, 0.3)
                       for k, v in old.state_dict().items()}}
assert not any(k.startswith("presence.") for k in ckpt["state_dict"])
model = NN(NC, dict(base, radar_presence=True)).eval()
report = load_pretrained_compat(model, ckpt, verbose=False)
missing = sorted(k for k in report["missing"] if k.startswith("presence."))
assert missing == ["presence.conv.bias", "presence.conv.weight"], missing
assert not [k for k in report["skipped"] if k.startswith("presence.")], \\
    report["skipped"]
assert not report["unexpected"], report["unexpected"]
assert torch.equal(model.presence.conv.weight,
                  torch.zeros_like(model.presence.conv.weight)), \\
    "the bias must stay at its zero initialization"
assert torch.equal(model.presence.conv.bias, torch.zeros(NC))
assert torch.allclose(model.logits.weight, torch.full_like(model.logits.weight, 0.3)), \\
    "the checkpoint's own weights must still load"
print("PRESENCE OK")
''')
    if out is None:
        print("  skip[warm-start]: no real-torch interpreter found")


def _load(run):
    cfg = yaml.safe_load(open(os.path.join(run, "data_cfg.yaml")))
    arch = yaml.safe_load(open(os.path.join(run, "arch_cfg.yaml")))
    meta = json.load(open(os.path.join(run, "run.json")))
    return cfg, arch, meta


def check_radar_warp_gate():
    """`radar_warp: false` removes the warp; the default keeps it untouched."""
    out = torch_run('''
base = {"dataset": {"sensor": {"use_radar": True, "radar_mode": "image"}}}
x = torch.rand(1, 7, H, W)
pre = torch.rand(1, 7, H, W)
# A LIVE plane: nonzero offsets under a fully valid footprint.  With the warp
# present and a learned gate this is exactly what silently confounds a
# bias-only run, so the identity assertions below actually bite.
motion = torch.zeros(1, 3, H, W)
motion[0, 1, 8:16, 8:16] = 0.1
motion[0, 2, 8:16, 8:16] = 1.0
bias_only = NN(NC, dict(base, radar_warp=False)).eval()
assert bias_only.motion_warp is None, "radar_warp: false must not build the warp"
with torch.no_grad():
    assert torch.equal(bias_only(x, pre, motion=motion), bias_only(x, pre)), \\
        "a warp-free NN must ignore the plane entirely"
# Presence ON + warp OFF: step 0 stays identity, then the scores move ONLY
# through the bias, and equal the gate-0 warp + presence forward exactly.
wp = NN(NC, dict(base, radar_warp=False, radar_presence=True)).eval()
assert wp.motion_warp is None
with torch.no_grad():
    flat = wp(x, pre)
    assert torch.equal(wp(x, pre, motion=motion), flat), \\
        "zero-init bias must be identity even with a live plane"
    wp.presence.conv.weight.data.normal_(0.0, 1.0)
    biased = wp(x, pre, motion=motion)
    assert not torch.allclose(biased, flat), "presence must move the scores"
    assert torch.allclose(biased[0, :, H - 1, W - 1], flat[0, :, H - 1, W - 1]), \\
        "pixels with no radar must be unchanged"
comb = NN(NC, dict(base, radar_presence=True)).eval()
with torch.no_grad():
    comb.load_state_dict(wp.state_dict(), strict=False)
    assert float(comb.motion_warp.gate.weight.abs().max()) == 0.0
    assert torch.equal(comb(x, pre, motion=motion), biased), \\
        "warp-off scores must equal the gate-0 warp + presence forward"
# Default (no `radar_warp` key) keeps the module and loads an old checkpoint
# with ZERO missing/unexpected keys, so pre-W2 runs are bit-identical.
default = NN(NC, base).eval()
assert isinstance(default.motion_warp, RadarMotionWarp), \\
    "the default must keep the warp"
assert "radar_warp" not in default.state_dict()
ckpt = {"state_dict": {k: torch.full_like(v, 0.3)
                       for k, v in default.state_dict().items()}}
report = load_pretrained_compat(default, ckpt, verbose=False)
assert not report["missing"] and not report["unexpected"] and not report["skipped"], \\
    report
assert torch.allclose(default.motion_warp.gate.weight,
                      torch.full_like(default.motion_warp.gate.weight, 0.3)), \\
    "the checkpoint's warp weights must load"
print("PRESENCE OK")
''')
    if out is None:
        print("  skip[warp-gate]: no real-torch interpreter found")


def check_presence_config(tmpdir):
    """--radar-presence emits exactly the three keys of the bias arm."""
    snow = os.path.join(tmpdir, "snow-p")
    _make_sidecar_tree(snow, {"scene-0001": 2})
    run = os.path.join(tmpdir, "run-presence")
    proc = run_configs(["--run", run, "--snowfall-dir", snow,
                        "--version", "v1.0-trainval", "--epochs", "3",
                        "--workers", "5", "--dataset-root", tmpdir,
                        "--radar-presence"])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    cfg, arch, meta = _load(run)
    assert cfg["radar_motion"] is True, cfg.get("radar_motion")
    assert arch["radar_presence"] is True, arch.get("radar_presence")
    assert arch["radar_motion"] is False, arch.get("radar_motion")
    # The bias-only arm must NOT also activate the warp: the plane exists (the
    # bias pools it), but the warp would silently confound the arm.
    assert arch["radar_warp"] is False, arch.get("radar_warp")
    # The bias pools the plane's valid channel, so the plane has to exist --
    # without this the arm trains a module that never sees an input.
    sensor = arch["dataset"]["sensor"]
    assert sensor["radar_motion"] is True, sensor.get("radar_motion")
    assert sensor["use_radar"] is True, sensor.get("use_radar")
    assert meta["radar_presence"] is True and meta["radar_motion"] is False, meta
    print("      data_cfg.radar_motion=%s arch.radar_presence=%s "
          "arch.radar_motion=%s sensor.radar_motion=%s"
          % (cfg["radar_motion"], arch["radar_presence"],
             arch["radar_motion"], sensor["radar_motion"]))


def check_baseline_config_has_none_of_them(tmpdir):
    """A fresh dir: reusing one would pass for the wrong reason."""
    snow = os.path.join(tmpdir, "snow-b")
    _make_sidecar_tree(snow, {"scene-0001": 2})
    run = os.path.join(tmpdir, "run-baseline")
    proc = run_configs(["--run", run, "--snowfall-dir", snow,
                        "--version", "v1.0-trainval", "--epochs", "3",
                        "--workers", "5", "--dataset-root", tmpdir])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    cfg, arch, meta = _load(run)
    assert "radar_motion" not in cfg, cfg.get("radar_motion")
    assert "radar_presence" not in arch, arch.get("radar_presence")
    assert "radar_motion" not in arch, arch.get("radar_motion")
    # No key at all: NN's default-true path keeps pre-existing checkpoints.
    assert "radar_warp" not in arch, arch.get("radar_warp")
    assert meta["radar_presence"] is False, meta


def check_radar_motion_flag_is_unchanged(tmpdir):
    """--radar-motion still means the warp arm and nothing else."""
    snow = os.path.join(tmpdir, "snow-m")
    _make_sidecar_tree(snow, {"scene-0001": 2})
    run = os.path.join(tmpdir, "run-motion")
    proc = run_configs(["--run", run, "--snowfall-dir", snow,
                        "--version", "v1.0-trainval", "--epochs", "3",
                        "--workers", "5", "--dataset-root", tmpdir,
                        "--radar-motion"])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    cfg, arch, meta = _load(run)
    assert arch["dataset"]["sensor"]["radar_motion"] is True
    assert "radar_presence" not in arch, arch.get("radar_presence")
    assert "radar_motion" not in arch, arch.get("radar_motion")
    assert "radar_motion" not in cfg, cfg.get("radar_motion")
    assert arch["radar_warp"] is True, arch.get("radar_warp")
    assert meta["radar_motion"] is True and meta["radar_presence"] is False, meta


def check_presence_combined_with_motion(tmpdir):
    """Both flags: the plane is shared, and the arm keys say so."""
    snow = os.path.join(tmpdir, "snow-both")
    _make_sidecar_tree(snow, {"scene-0001": 2})
    run = os.path.join(tmpdir, "run-both")
    proc = run_configs(["--run", run, "--snowfall-dir", snow,
                        "--version", "v1.0-trainval", "--epochs", "3",
                        "--workers", "5", "--dataset-root", tmpdir,
                        "--radar-presence", "--radar-motion"])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    cfg, arch, meta = _load(run)
    assert cfg["radar_motion"] is True, cfg.get("radar_motion")
    assert arch["radar_presence"] is True, arch.get("radar_presence")
    # Combined, the arch key describes the run honestly: the warp arm is on too.
    assert arch["radar_motion"] is True, arch.get("radar_motion")
    assert arch["radar_warp"] is True, arch.get("radar_warp")
    assert arch["dataset"]["sensor"]["radar_motion"] is True
    assert meta["radar_presence"] is True and meta["radar_motion"] is True, meta


def check_presence_refuses_radar_end(tmpdir):
    """--radar-end emits no plane, so pooling one is an operator error."""
    snow = os.path.join(tmpdir, "snow-e")
    _make_sidecar_tree(snow, {"scene-0001": 2})
    run = os.path.join(tmpdir, "run-end")
    proc = run_configs(["--run", run, "--snowfall-dir", snow,
                        "--version", "v1.0-trainval", "--dataset-root", tmpdir,
                        "--radar-presence", "--radar-end"])
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert "mutually exclusive" in proc.stderr, proc.stderr[-400:]
    assert not os.path.isfile(os.path.join(run, "arch_cfg.yaml")), \
        "a refused combination must write nothing"


def _train_proc(py, extra):
    """Invoke train.py's argparse without ever reaching the training loop."""
    return subprocess.run([py, TRAIN, "--dataset", "/nonexistent",
                           "--arch_cfg", "/nonexistent.yaml"] + extra,
                          capture_output=True, text=True, timeout=600,
                          cwd=SEM,
                          env=dict(os.environ, FOURDENOISE_REPO=C.REPO,
                                   PYTHONPATH=os.path.join(C.REPO, "networks",
                                                            "train")))


def check_seed_flag(py):
    proc = _train_proc(py, ["--help"])
    assert proc.returncode == 0, proc.stdout[-500:] + proc.stderr[-1500:]
    assert "--seed" in proc.stdout, proc.stdout[-800:]
    bad = _train_proc(py, ["--seed", "abc"])
    assert bad.returncode == 2, "a non-integer --seed must be refused"
    assert "invalid int value" in bad.stderr, bad.stderr[-400:]


def check_seed_before_model():
    src = open(TRAIN).read()
    for call in ("random.seed(FLAGS.seed)", "torch.manual_seed(FLAGS.seed)"):
        assert call in src, "missing {}".format(call)
        assert src.index(call) < src.index("params = NN(nclasses, ARCH)"), \
            "{} must run before the model is constructed".format(call)
    assert "numpy_module = globals().get(\"np\")" in src, \
        "numpy is seeded only when the star-import actually provides it"


def main():
    print("radar-presence bias: identity, config arm, warm start, --seed")
    py = _torch_python()
    check("identity at init", check_identity_at_init)
    check("nonzero bias moves the scores", check_nonzero_bias_moves_scores)
    check("NN without radar_presence is untouched",
          check_nn_without_presence_untouched)
    check("NN with radar_presence applies the bias",
          check_nn_with_presence_applies_bias)
    check("warm start keeps the bias at init",
          check_warm_start_without_presence_keys)
    check("radar_warp gates the warp module", check_radar_warp_gate)
    with __import__("tempfile").TemporaryDirectory(prefix="presence_") as tmpdir:
        check("--radar-presence emits the arm",
              lambda: check_presence_config(tmpdir))
        check("baseline emits none of the three keys",
              lambda: check_baseline_config_has_none_of_them(tmpdir))
        check("--radar-motion is unchanged",
              lambda: check_radar_motion_flag_is_unchanged(tmpdir))
        check("--radar-presence combines with --radar-motion",
              lambda: check_presence_combined_with_motion(tmpdir))
        check("--radar-presence refuses --radar-end",
              lambda: check_presence_refuses_radar_end(tmpdir))
    if py is None:
        print("  skip[--seed]: no real-torch interpreter for train.py's imports")
    else:
        check("--seed parses and rejects a non-integer", lambda: check_seed_flag(py))
    check("seeding precedes model construction", check_seed_before_model)
    if FAILED:
        print("\nRADAR PRESENCE FAILED ({} check(s))".format(len(FAILED)))
        for name, detail in FAILED:
            print("  - {}: {}".format(name, detail))
        return 1
    print("\nRADAR PRESENCE OK")


if __name__ == "__main__":
    sys.exit(main())
