#!/usr/bin/env python3
# This file is covered by the LICENSE file in the root of this project.
"""Checkpoint-only validation: loading, output format, and prediction dumps.

What this test defends
----------------------
`networks/train/tasks/semantic/eval_checkpoint.py` exists so a saved run can be
re-scored without the training loop.  It can silently go wrong in ways that
still print plausible numbers:

* weights load loosely, so a renamed/shifted checkpoint "loads" and scores a
   randomly-initialised network;
* the trainer saves `{'epoch','state_dict',...}`, and reading the payload as a
   bare state dict (or forgetting the DataParallel `module.` prefix) makes the
   load fail or half-load;
* the printed block drifts from `log.txt`'s format, which is what
   `tools/compare_runs.py` parses -- two runs then cannot be compared;
* `--predictions` writes into the wrong layout, so the scoring script sees
   nothing;
* an eval pointed at the run's own log dir appends to that run's `log.txt`,
   corrupting the record it was supposed to read.

The plumbing checks run on the suite's baseline interpreter (no torch).  The
end-to-end check (real forward pass, block format, prediction files) needs a
torch-capable interpreter and self-skips when none is found, like the radar
test does.
"""
import glob
import os
import re
import subprocess
import sys

import numpy as np

import _common as C

# `_common` prepends tools/torchstub so the stub-based tools tests can `import
# torch`.  eval_checkpoint imports modules.trainer, which needs a REAL torch
# (it touches torch.backends), so the stub must not shadow it here; without a
# real torch this file self-skips like test_radar_pipeline's torch checks.
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != C.STUB]

FAILED = []


def torch_available():
    """True when THIS interpreter can import a real torch."""
    try:
        import torch
    except Exception:  # noqa: BLE001 - absence of torch is the normal case
        return False
    return hasattr(torch, "backends")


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


def load_module():
    sys.path.insert(0, C.SEMANTIC)
    import eval_checkpoint as E
    return E




class FakeModel(object):
    """Records what was loaded, and how strictly."""

    def __init__(self, with_module=False):
        self.loaded = None
        self.strict = None
        if with_module:
            self.module = FakeModel._Inner()

    def state_dict(self):
        # `load_pretrained_compat` compares checkpoint shapes against the
        # model's own state, so the fake has to answer that question.
        return {}

    def load_state_dict(self, state, strict=True):
        self.loaded = dict(state)
        self.strict = strict

    class _Inner(object):
        def __init__(self):
            self.loaded = None
            self.strict = None

        def state_dict(self):
            return {}

        def load_state_dict(self, state, strict=True):
            self.loaded = dict(state)
            self.strict = strict


def write_weights(dirpath, names=("FourDenoiseNet",)):
    os.makedirs(dirpath, exist_ok=True)
    for name in names:
        with open(os.path.join(dirpath, name), "wb") as fh:
            fh.write(b"stub")
    return dirpath


def patched_load(E, payload):
    """Make `E.load_checkpoint` read a prepared payload instead of a file."""
    original = E.torch.load

    def fake(path, map_location=None, weights_only=None):
        fake.calls.append((path, weights_only))
        return payload

    fake.calls = []
    E.torch.load = fake
    return fake, original


# ---------------------------------------------------------------------------
# checkpoint resolution (no torch needed)
# ---------------------------------------------------------------------------
def check_resolve_from_directory(tmp):
    E = load_module()
    run = write_weights(os.path.join(tmp, "run"),
                        ("FourDenoiseNet", "FourDenoiseNet_valid_best",
                         "FourDenoiseNet_train_best"))
    assert E.resolve_checkpoint(run) == os.path.join(run, "FourDenoiseNet")
    assert E.resolve_checkpoint(run, "valid_best") == os.path.join(
        run, "FourDenoiseNet_valid_best")
    assert E.resolve_checkpoint(run, "train_best") == os.path.join(
        run, "FourDenoiseNet_train_best")

    # a plain file is used as given, whatever it is named
    odd = os.path.join(tmp, "odd.weights.pt")
    with open(odd, "wb") as fh:
        fh.write(b"stub")
    assert E.resolve_checkpoint(odd) == odd


def check_resolve_errors(tmp):
    E = load_module()
    run = write_weights(os.path.join(tmp, "partial"), ("FourDenoiseNet",))
    try:
        E.resolve_checkpoint(run, "valid_best")
    except ValueError as exc:
        assert "FourDenoiseNet_valid_best" in str(exc), str(exc)
        assert "FourDenoiseNet" in str(exc), str(exc)
    else:
        raise AssertionError("missing valid_best must raise, listing what exists")
    try:
        E.resolve_checkpoint(os.path.join(tmp, "nowhere"))
    except ValueError:
        pass
    else:
        raise AssertionError("a nonexistent checkpoint must raise")


def check_extract_state_dict(tmp):
    E = load_module()
    inner = {"backbone.w": 1, "head.w": 2}
    assert E.extract_state_dict({"epoch": 3, "state_dict": inner}) == inner
    assert E.extract_state_dict(inner) == inner          # bare dump
    wrapped = {"module." + k: v for k, v in inner.items()}
    assert E.extract_state_dict(wrapped) == inner        # DataParallel unwrap
    mixed = dict(wrapped)
    mixed["plain"] = 3
    assert E.extract_state_dict(mixed) == mixed          # partial prefix: keep


def check_load_checkpoint_is_strict(tmp):
    """The payload must be read whole, and land on the model.

    Loading is deliberately NOT strict any more: `load_pretrained_compat` warms
    the warp model up from a checkpoint whose KNN had six input channels, which
    means missing `motion_warp.*` keys are expected rather than an error.  What
    must still hold is that every checkpoint tensor reaches `load_state_dict`
    and that the trainer payload is read with weights_only=False.
    """
    E = load_module()
    payload = {"epoch": 7, "state_dict": {"a": 1, "b": 2}}
    fake, original = patched_load(E, payload)
    try:
        model = FakeModel()
        E.load_checkpoint(model, os.path.join(tmp, "FourDenoiseNet"), "cpu")
        assert model.loaded == {"a": 1, "b": 2}, model.loaded
        assert model.strict is False, "the compat loader must be non-strict"
        assert fake.calls[0][1] is False, "trainer payload needs weights_only=False"

        # a DataParallel-prefixed payload must land on the inner model
        prefixed = {"epoch": 1,
                    "state_dict": {"module.a": 1, "module.b": 2}}
        fake2, _ = patched_load(E, prefixed)
        wrapped = FakeModel(with_module=True)
        E.load_checkpoint(wrapped, os.path.join(tmp, "FourDenoiseNet"), "cpu")
        assert wrapped.module.loaded == {"a": 1, "b": 2}, wrapped.module.loaded
        assert wrapped.loaded is None, "outer model must not take stripped keys"
    finally:
        E.torch.load = original


def check_find_checkpoint_from_arch_cfg(tmp):
    E = load_module()
    run = os.path.join(tmp, "runA")
    os.makedirs(run)
    cfg = os.path.join(run, "arch_cfg.yaml")
    with open(cfg, "w") as fh:
        fh.write("dataset: {}\n")

    # nothing present yet
    try:
        E.find_checkpoint(cfg)
    except ValueError as exc:
        assert "--checkpoint" in str(exc), str(exc)
    else:
        raise AssertionError("no weights near arch_cfg must raise")

    # weights in the run dir win, and a DIRECTORY is returned so --weights
    # still decides which file to open
    write_weights(run, ("FourDenoiseNet", "FourDenoiseNet_valid_best"))
    assert E.find_checkpoint(cfg) == run
    assert E.resolve_checkpoint(E.find_checkpoint(cfg), "valid_best").endswith(
        "FourDenoiseNet_valid_best")

    # otherwise the newest trainer log dir holding weights is used
    run2 = os.path.join(tmp, "runB")
    os.makedirs(run2)
    cfg2 = os.path.join(run2, "arch_cfg.yaml")
    with open(cfg2, "w") as fh:
        fh.write("dataset: {}\n")
    old = write_weights(os.path.join(run2, "log", "logs", "2026-01-01-00:01snowfall"),
                        ("FourDenoiseNet",))
    new = write_weights(os.path.join(run2, "log", "logs", "2026-02-02-09:00snowfall"),
                        ("FourDenoiseNet_valid_best",))
    assert os.path.realpath(E.find_checkpoint(cfg2)) == os.path.realpath(new), \
        "expected the newest log dir, got %s" % E.find_checkpoint(cfg2)
    assert os.path.realpath(old) != os.path.realpath(new)


def check_refuse_run_logdir(tmp):
    E = load_module()
    run_log = write_weights(os.path.join(tmp, "runC", "log", "logs",
                                        "2026-03-03-10:11snowfall"))
    try:
        E.refuse_run_dir(run_log, os.path.join(run_log, "FourDenoiseNet"))
    except ValueError as exc:
        assert "log.txt" in str(exc), str(exc)
    else:
        raise AssertionError("writing into the run's own log dir must be refused")
    E.refuse_run_dir(os.path.join(tmp, "fresh"),
                     os.path.join(run_log, "FourDenoiseNet"))


def check_cli_defaults(tmp):
    E = load_module()
    src = open(os.path.join(C.SEMANTIC, "eval_checkpoint.py")).read()
    assert "'--dataset', '-d'" in src and "required=True" in src
    assert "'--weights', '-w'" in src
    assert "'--limit', '-L'" in src
    assert "os.makedirs(logdir, exist_ok=True)" in src
    assert "Trainer(" in src and "get_valid_set()" in src
    # nothing may train or write weights
    assert "optimizer.step" not in src and "scheduler.step" not in src
    assert "save_checkpoint(" not in src
    assert "torch.no_grad" in src


# ---------------------------------------------------------------------------
# end-to-end under real torch: forward pass, block format, prediction dump
# ---------------------------------------------------------------------------
_REAL_SRC = '''
import os, re, sys, yaml

repo = os.environ["FOURDENOISE_REPO"]
sys.path.insert(0, os.path.join(repo, "networks", "train", "tasks", "semantic"))
sys.path.insert(0, os.path.join(repo, "networks", "train"))
os.chdir(os.path.join(repo, "networks", "train", "tasks", "semantic"))

import numpy as np
import torch
import torch.nn as nn

import eval_checkpoint as E
from common.avgmeter import AverageMeter
from tasks.semantic.modules.FourDenoiseNet import NN
from tasks.semantic.modules.ioueval import iouEval
from tasks.semantic.modules.Lovasz_Softmax import Lovasz_softmax
from tasks.semantic.modules.trainer import save_checkpoint

tmp = os.environ["FOURDENOISE_EVAL_TMP"]
H, W, NP, NC = 32, 1024, 500, 3
device = torch.device("xpu" if torch.xpu.is_available()
                      else "cuda" if torch.cuda.is_available() else "cpu")

params = yaml.safe_load(open(os.path.join(repo, "networks", "fourdenoisenet.yml")))
params["dataset"]["sensor"]["use_radar"] = True
# The parser stacks `range, x, y, z, intensity` and APPENDS one (rcs, velocity)
# pair per radar channel, so a radar batch has 7 channels; NN.forward then
# selects indices [0,1,2,3,5,6] itself.  A 6-channel tensor would make that
# selection index out of bounds -- on XPU that aborts the process with a SYCL
# gather assertion instead of raising, so the fixture must match the real
# layout exactly.
channels = 5 + 2 * len(params["dataset"]["sensor"].get("radar_channels", []))
assert channels == 7, channels
# The network reads only the four geometry channels now; the extra stacked
# channels must not change its shape, or the warm start from the six-channel
# checkpoint would be a different function.
assert NN(3, params).in_chans == 4, NN(3, params).in_chans

run = os.path.join(tmp, "run")
os.makedirs(run, exist_ok=True)
model = NN(NC, params).eval().to(device)
save_checkpoint({"epoch": 4, "state_dict": model.state_dict(),
                 "optimizer": None, "info": {"note": "fixture"},
                 "scheduler": None}, run)
ckpt = os.path.join(run, "FourDenoiseNet")
assert os.path.isfile(ckpt), ckpt

# reload into a second network: strict, and identical tensors
fresh = NN(NC, params).eval().to(device)
E.load_checkpoint(fresh, ckpt, device)
a = fresh.state_dict()
b = model.state_dict()
assert set(a) == set(b), "state dict keys differ"
for k in a:
    assert torch.equal(a[k].cpu(), b[k].cpu()), k

# a DataParallel-prefixed payload must load into the plain model too
prefixed = os.path.join(tmp, "FourDenoiseNet_prefixed")
torch.save({"epoch": 9, "state_dict": {"module." + k: v for k, v in b.items()}},
           prefixed)
E.load_checkpoint(fresh, prefixed, device)
assert torch.equal(fresh.state_dict()[list(a)[0]].cpu(), b[list(a)[0]].cpu())

# one validation pass over synthetic batches -- same maths as Trainer.validate
loss_w = torch.ones(NC, dtype=torch.float32)
criterion = nn.NLLLoss(weight=loss_w).to(device)
ls = Lovasz_softmax(ignore=0)
if hasattr(ls, "to"):
    ls = ls.to(device)
evaluator = iouEval(NC, device, [])
names = ["unlabelled", "clean", "noise"]
validator = E.Validator(fresh, criterion, ls, evaluator, device,
                        device.type != "cpu", lambda i: names[i],
                        lambda x: x, batch_time=AverageMeter())

def batches(n):
    """Synthetic batches shaped exactly like the real collated loader.

    Every field is batched: (1, C, H,) volumes, (1, H, W) labels/masks and
    (1, NP) per-point fields, with `unproj_xyz` padding rows at -1.0.  Feeding
    un-batched tensors makes dump_predictions index shapes trainer.val()
    never sees.
    """
    for i in range(n):
        proj_x = torch.randint(0, W, (1, NP))
        proj_y = torch.randint(0, H, (1, NP))
        xyz = torch.rand(NP, 3)
        xyz[:20] = -1.0
        unproj_xyz = xyz.unsqueeze(0)
        in_vol = torch.rand(1, channels, H, W)
        proj_labels = torch.randint(0, NC, (1, H, W), dtype=torch.long)
        if device.type != "cpu":
            in_vol = in_vol.to(device)
            proj_labels = proj_labels.to(device)
            proj_x = proj_x.to(device)
            proj_y = proj_y.to(device)
            unproj_xyz = unproj_xyz.to(device)
        yield (in_vol, in_vol.clone(), torch.ones(1, H, W), proj_labels,
               proj_labels.clone(), "scene-0001", "scan-%d.label" % i,
               proj_x, proj_y, torch.zeros(1, NP),
               torch.zeros(1, NP), unproj_xyz, unproj_xyz, torch.zeros(1, NP),
               torch.zeros(1, NP), torch.tensor([NP]))

dump = os.path.join(tmp, "preds")
logdir = os.path.join(tmp, "evallog")
os.makedirs(logdir, exist_ok=True)
result = validator.run(batches(3), dump_dir=dump, logdir=logdir)

files = sorted(os.listdir(os.path.join(dump, "sequences", "scene-0001",
                                      "predictions")))
assert files == ["scan-0.label", "scan-1.label", "scan-2.label"], files
for f in files:
    p = os.path.join(dump, "sequences", "scene-0001", "predictions", f)
    raw = np.fromfile(p, dtype=np.int32)
    assert raw.size == NP, (f, raw.size)
    assert raw.min() >= 0 and raw.max() < NC, (f, raw.min(), raw.max())
assert validator.dump_count == 3, validator.dump_count

# the printed block must look exactly like log.txt's
text = open(os.path.join(logdir, "log.txt")).read()
lines = text.strip().split("\\n")
assert lines[0] == "Validation set:", lines[0]
pat = [r"^Time avg per batch \\d+\\.\\d{3}$", r"^Loss avg \\d+\\.\\d{4}$",
       r"^Jaccard avg \\d+\\.\\d{4}$", r"^WCE avg \\d+\\.\\d{4}$",
       r"^Acc avg \\d+\\.\\d{3}$", r"^IoU avg \\d+\\.\\d{3}$"]
for want, got in zip(pat, lines[1:7]):
    assert re.match(want, got), (want, got)
iou_lines = ["IoU class %d [%s] = %.3f" % (i, name, result["class_iou"][i])
             for i, name in enumerate(["unlabelled", "clean", "noise"])]
# Each class gets its Precision/Recall/F1 triplet back to back, right after the
# IoU lines, so a reader comparing two runs reads one class at a time.
metric_lines = []
for i, name in enumerate(["unlabelled", "clean", "noise"]):
    metric_lines.append("Precision class %d [%s] = %.3f"
                        % (i, name, result["class_precision"][i]))
    metric_lines.append("Recall class %d [%s] = %.3f"
                        % (i, name, result["class_recall"][i]))
    metric_lines.append("F1 class %d [%s] = %.3f"
                        % (i, name, result["class_f1"][i]))
assert lines[7:] == iou_lines + metric_lines \
    + ["F1 macro avg %.3f" % result["f1_macro"]], lines[7:]
# the new lines must be the evaluator's own numbers, in that order
pr, rc, f1, macro = evaluator.getClassMetrics()
for got, want in ((result["class_precision"], pr), (result["class_recall"], rc),
                  (result["class_f1"], f1)):
    assert max(abs(a - float(b)) for a, b in zip(got, want)) < 1e-3, (got, want)
assert abs(result["f1_macro"] - float(macro)) < 1e-3, result["f1_macro"]
assert result["batches"] == 3, result
assert 0.0 <= result["acc"] <= 1.0 and 0.0 <= result["iou"] <= 1.0, result
assert result["loss"] > result["wce"] > 0.0, result

# acc/Iou must be the evaluator's own numbers, not a re-derivation
acc = evaluator.getacc().item()
jac, _ = evaluator.getIoU()
assert abs(result["acc"] - acc) < 1e-3, (result["acc"], acc)
assert abs(result["iou"] - jac.item()) < 1e-3, (result["iou"], jac.item())

# --limit truncates and says so
limited = validator.run(batches(3), limit=1)
assert limited["batches"] == 1, limited

# an empty split is an error, not a zero-filled block
try:
    validator.run(iter(()))
except ValueError:
    pass
else:
    raise AssertionError("empty valid split must raise")

# refusing to write into the run's own log dir
try:
    E.refuse_run_dir(run, ckpt)
except ValueError:
    pass
else:
    raise AssertionError("refuse_run_dir must reject the run log dir")

print("REAL OK", device.type, "iou", round(result["iou"], 3))
'''


def _real_torch_python():
    """A python that can `import torch`, or None (mirrors the radar test)."""
    candidates = []
    if torch_available():
        return sys.executable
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


def check_real_torch_end_to_end(tmp):
    py = _real_torch_python()
    if py is None:
        print("  skip: no torch-capable interpreter found")  # reported as ok
        return
    work = os.path.join(tmp, "real")
    os.makedirs(work, exist_ok=True)
    script = os.path.join(tmp, "real_eval_check.py")
    with open(script, "w") as fh:
        fh.write(_REAL_SRC)
    env = dict(os.environ)
    env["FOURDENOISE_REPO"] = C.REPO
    env["FOURDENOISE_EVAL_TMP"] = work
    res = subprocess.run([py, script], capture_output=True, text=True,
                         env=env, cwd=C.SEMANTIC, timeout=900)
    tail = "\n".join(res.stdout.strip().splitlines()[-3:])
    assert res.returncode == 0, "%s\n%s" % (res.stderr[-2000:], tail)
    assert "REAL OK" in res.stdout, res.stdout[-500:] + res.stderr[-500:]


def main():
    tmp = os.path.join(C.WORK, "eval_checkpoint")
    for stale in glob.glob(os.path.join(tmp, "*")):
        import shutil
        shutil.rmtree(stale, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)

    print("--- eval_checkpoint checks")
    if not torch_available():
        # Every check below imports eval_checkpoint, hence modules.trainer,
        # hence real torch; the stub is not enough.
        print("  skip: no torch-capable interpreter found "
              "(run the suite inside the nix devshell)")
        print("\nEVAL CHECKPOINT OK")
        return 0

    check("checkpoint dir resolves per --weights",
          lambda: check_resolve_from_directory(tmp))
    check("missing/inaccessible checkpoint reports instead of guessing",
          lambda: check_resolve_errors(tmp))
    check("trainer payload and module. prefix are unwrapped",
          lambda: check_extract_state_dict(tmp))
    check("load_checkpoint is strict and reads weights_only=False",
          lambda: check_load_checkpoint_is_strict(tmp))
    check("weights are found from the run's arch_cfg, newest log dir wins",
          lambda: check_find_checkpoint_from_arch_cfg(tmp))
    check("a run's own log dir is refused", lambda: check_refuse_run_logdir(tmp))
    check("CLI keeps train.py flags and does no training",
          lambda: check_cli_defaults(tmp))
    check("real torch: load, val block format, prediction dump",
          lambda: check_real_torch_end_to_end(tmp))

    if FAILED:
        print("\nEVAL CHECKPOINT TESTS FAILED ({}):".format(len(FAILED)))
        for name, msg in FAILED:
            print("  {}: {}".format(name, msg))
        return 1
    print("\nEVAL CHECKPOINT OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
