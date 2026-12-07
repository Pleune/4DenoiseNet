#!/usr/bin/env python3
# This file is covered by the LICENSE file in the root of this package's repo.
"""Per-epoch checkpoints are durable, and `--resume` restores a run exactly.

What this test defends
----------------------
The trainer writes four kinds of checkpoint -- `last` (`FourDenoiseNet`),
`_train_best`, `_valid_best`, and the durable per-epoch
`FourDenoiseNet_epoch_<N>` -- all with the same payload
``{epoch, state_dict, optimizer, info, scheduler}``.  Resume is only correct
if every part of that payload round-trips:

* a dropped ``scheduler`` or ``optimizer`` state silently restarts the LR
  schedule and throws away SGD momentum, so a "resumed" run quietly diverges
  from the uninterrupted one;
* ``epoch`` off by one re-runs an epoch or skips one;
* ``strict=True`` loading is what catches renamed weights -- a loose load
  would silently keep random init;
* the ``epoch + 1 >= max_epochs`` guard in train.py must exist so a finished
  run re-invoked by pipeline.sh exits instead of training forever.

The plumbing checks need only the baseline interpreter.  The tensor checks need
a real torch (NOT tools/torchstub -- this file never imports `_common`) and
self-skip when torch or the trainer's deps (cv2, matplotlib) are missing, like
the other torch-backed tests.  Everything runs on CPU with a tiny module; no
dataset, no real network, no GPU.
"""
import os
import sys
import shutil
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN = os.path.join(REPO, "networks", "train")
SEMANTIC = os.path.join(TRAIN, "tasks", "semantic")

TRAINER = os.path.join(SEMANTIC, "modules", "trainer.py")
TRAIN_PY = os.path.join(SEMANTIC, "train.py")
PIPELINE = os.path.join(REPO, "tools", "pipeline.sh")


def read(path):
    with open(path, "r") as fh:
        return fh.read()


# ---------------------------------------------------------------- plumbing
# Static guarantees, checked before torch is even probed: the per-epoch save,
# the shared loader, the resume flag, the exhausted-checkpoint guard, and the
# pipeline passthrough must all be present.
def plumbing():
    trainer = read(TRAINER)
    assert "def load_resume_checkpoint" in trainer, \
        "trainer.py lost the shared resume loader"
    assert 'suffix="_epoch_" + str(epoch)' in trainer, \
        "trainer.py no longer writes FourDenoiseNet_epoch_<N> per epoch"
    train = read(TRAIN_PY)
    assert "'--resume', '-r'" in train, "train.py lost the --resume flag"
    assert "ckpt_epoch + 1 >= max_epochs" in train, \
        "train.py lost the exhausted-checkpoint guard"
    pipeline = read(PIPELINE)
    assert 'RESUME_ARGS=(--resume "$RESUME_CKPT")' in pipeline, \
        "pipeline.sh no longer forwards --resume to train.py"
    print("plumbing: per-epoch save, resume loader, --resume flag, "
          "exhausted guard, pipeline passthrough -- all present")


plumbing()

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
except ImportError as exc:                                  # pragma: no cover
    print("skip[checkpoint-resume]: torch unavailable (%s)" % exc)
    sys.exit(0)

for p in (TRAIN, SEMANTIC):
    if p not in sys.path:
        sys.path.insert(0, p)
os.chdir(SEMANTIC)

import __init__ as booger                                   # noqa: F401  (task registration)
try:
    from modules.trainer import save_checkpoint, load_resume_checkpoint
except ImportError as exc:                                  # pragma: no cover
    print("skip[checkpoint-resume]: trainer unavailable (%s)" % exc)
    sys.exit(0)

torch.manual_seed(0)
IN_DIM, HID, CLASSES = 4, 3, 2
CKPT_EPOCH = 7
MAX_EPOCHS = 10                                             # stand-in for ARCH["train"]["max_epochs"]
INFO = {"train_iou": 0.42, "valid_iou": 0.37, "val_loss": 0.5}


def fresh(seed):
    """A tiny model + optimizer + scheduler, stepped a couple of times.

    `StepLR` stands in for the trainer's warmupLR: the loader calls plain
    ``scheduler.load_state_dict``, which is inherited from _LRScheduler and so
    scheduler-agnostic -- warmupLR's round-trip is already exercised by the
    old `-p` pretrained path.
    """
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(IN_DIM, HID), nn.ReLU(), nn.Linear(HID, CLASSES))
    opt = optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    sched = optim.lr_scheduler.StepLR(opt, step_size=2, gamma=0.5)
    for _ in range(3):
        opt.zero_grad()
        loss = model(torch.randn(2, IN_DIM)).sum()
        loss.backward()
        opt.step()
        sched.step()
    return model, opt, sched


def tensors_of(state):
    return {k: v for k, v in state.items() if isinstance(v, torch.Tensor)}


model, opt, sched = fresh(1)
state = {
    "epoch": CKPT_EPOCH,
    "state_dict": model.state_dict(),
    "optimizer": opt.state_dict(),
    "info": dict(INFO),
    "scheduler": sched.state_dict(),
}

tmp = tempfile.mkdtemp(prefix="4dn_ckpt_resume_")
try:
    # ---- the per-epoch file written by save_checkpoint ---------------------
    save_checkpoint(state, tmp, suffix="_epoch_" + str(CKPT_EPOCH))
    ckpt_path = os.path.join(tmp, "FourDenoiseNet_epoch_%d" % CKPT_EPOCH)
    assert os.path.isfile(ckpt_path), \
        "save_checkpoint did not write FourDenoiseNet_epoch_%d" % CKPT_EPOCH
    assert os.path.isfile(os.path.join(tmp, "FourDenoiseNet")) is False, \
        "per-epoch save must not clobber the `last` file"

    back = torch.load(ckpt_path, map_location=lambda s, l: s, weights_only=False)
    assert set(back.keys()) == {"epoch", "state_dict", "optimizer", "info", "scheduler"}, \
        "per-epoch payload drifted from {epoch,state_dict,optimizer,info,scheduler}: %s" % sorted(back.keys())
    assert int(back["epoch"]) == CKPT_EPOCH, "epoch not round-tripped"
    assert back["info"] == INFO, "info not round-tripped: %r" % (back["info"],)

    # ---- the `last` name (suffix "") round-trips too -----------------------
    # `--resume` accepts any of the four suffixes, so the bare name must carry
    # the identical payload shape.
    save_checkpoint(state, tmp)
    last_path = os.path.join(tmp, "FourDenoiseNet")
    last = torch.load(last_path, map_location=lambda s, l: s, weights_only=False)
    assert set(last.keys()) == set(back.keys()), "`last` payload differs from per-epoch payload"

    # ---- a file without the payload is rejected, not half-loaded -----------
    bogus_path = os.path.join(tmp, "FourDenoiseNet_epoch_99")
    torch.save({"state_dict": model.state_dict()}, bogus_path)
    try:
        load_resume_checkpoint(bogus_path, model, opt, sched)
        raise AssertionError("loader accepted a file with no epoch/optimizer/scheduler")
    except KeyError as exc:
        assert "epoch" in str(exc) and "optimizer" in str(exc) and "scheduler" in str(exc), \
            "KeyError should list every missing key, got: %s" % exc
    print("payload: per-epoch + last round-trip, bogus file rejected with a "
          "key-listing KeyError")

    # ---- resume into a DIFFERENT (polluted) training state -----------------
    model2, opt2, sched2 = fresh(999)
    assert not torch.equal(model2[0].weight, model[0].weight), \
        "test setup error: the polluted model is not actually different"

    epoch, info = load_resume_checkpoint(ckpt_path, model2, opt2, sched2)
    assert epoch == CKPT_EPOCH, "loader returned epoch %r, expected %d" % (epoch, CKPT_EPOCH)
    assert epoch + 1 == CKPT_EPOCH + 1, "the loop must continue at epoch+1"
    assert epoch + 1 < MAX_EPOCHS, "sanity: the guard in train.py uses this arithmetic"
    assert info == INFO, "info not restored: %r" % (info,)

    restored = tensors_of(model2.state_dict())
    original = tensors_of(back["state_dict"])
    assert restored.keys() == original.keys(), "parameter names drifted"
    for k in original:
        assert torch.equal(restored[k], original[k]), "weight %s not restored exactly" % k

    # Optimizer: momentum buffers must come back, and the LR schedule position
    # (StepLR has advanced twice -> lr == 0.1 * 0.5**1... step_size=2 with 3
    # steps -> stepped once) must survive.
    sd_saved, sd_now = back["optimizer"], opt2.state_dict()
    assert sd_saved["param_groups"][0]["lr"] == sd_now["param_groups"][0]["lr"], \
        "optimizer lr not restored (%r vs %r)" % (sd_saved["param_groups"][0]["lr"], sd_now["param_groups"][0]["lr"])
    assert sd_saved["param_groups"][0]["momentum"] == sd_now["param_groups"][0]["momentum"], \
        "optimizer momentum not restored"
    saved_state, now_state = sd_saved["state"], sd_now["state"]
    assert saved_state.keys() == now_state.keys(), "optimizer param state coverage differs"
    for k in saved_state:
        # SGD keeps `momentum_buffer` (Adam would say exp_avg/exp_avg_sq);
        # compare every tensor-valued entry so the check is optimizer-agnostic.
        buffers = [f for f, v in saved_state[k].items() if isinstance(v, torch.Tensor)]
        assert buffers, "optimizer state for param %s holds no tensors -- momentum was never built" % k
        for field in buffers:
            assert torch.equal(saved_state[k][field], now_state[k][field]), \
                "momentum buffer %s/%s not restored exactly" % (k, field)

    # Scheduler: StepLR's whole state must be back exactly -- notably
    # `last_epoch`, which is where the warmup/decay schedule stands.
    sd_sched, sd_sched_now = back["scheduler"], sched2.state_dict()
    assert sd_sched.keys() == sd_sched_now.keys(), "scheduler state keys differ"
    for k in sd_sched:
        a, b = sd_sched[k], sd_sched_now[k]
        if isinstance(a, torch.Tensor):
            assert torch.equal(a, b), "scheduler tensor %s not restored" % k
        else:
            assert a == b, "scheduler field %s not restored (%r vs %r)" % (k, a, b)
    assert sd_sched_now["last_epoch"] == sd_sched["last_epoch"] == 3, \
        "scheduler step position lost"

    # A resumed step continues the ORIGINAL trajectory, not the polluted one:
    # feed the same batch through restored and freshly-stepped-from-polluted
    # groups is not possible without re-running; instead assert the restored
    # lr equals the saved schedule position (already done) and that one more
    # sched.step() advances both identically.
    sched2.step()
    sched.step()
    assert sched2.state_dict()["last_epoch"] == sched.state_dict()["last_epoch"], \
        "schedule positions diverge after a common step"

    print("resume: epoch=%d restored (loop would start at %d), weights exact, "
          "SGD momentum exact, StepLR state exact, info restored"
          % (epoch, epoch + 1))
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("OK checkpoint-resume: per-epoch checkpoint round-trips and --resume "
      "restores model/optimizer/scheduler/info exactly (CPU, tiny module)")
