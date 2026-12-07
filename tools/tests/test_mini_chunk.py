#!/usr/bin/env python3
"""Mini-epoch mode: fixed-size train chunks per epoch + a fixed val subset.

The subsetting math lives in three PURE stdlib functions in
networks/train/tasks/semantic/modules/trainer.py --
``mini_epoch_slices(epoch, train_size, chunk)``, ``valid_slice(size, limit)``,
``mini_chunk_log_line(start, end, total)``.  trainer.py imports cv2/torch at
module scope, which the bare test interpreter may not have, so this file
extracts just those functions with ast and drives them against a FakeDataset
of 25 items -- no torch, no DataLoader machinery, and NEVER any real
mann/nuScenes data.

Asserted behaviour:
* train_size=25, chunk=10 -> epochs [0,10), [10,20), [20,25), then WRAP to
  [0,10) (chunk index = epoch % ceil(25/10)).
* the validation slice is the fixed first M items, identical every epoch.
* the per-epoch log.txt line is exactly `mini chunk [a,b)/total`.

Plus wiring checks that need no GPU or dataset:
* tools/make_run_configs.py writes files.epoch_chunk_size / epoch_valid_size
  (and run.json mini_chunk/mini_valid) only when the flags are >0, and
  rejects negatives with exit 2.
* tools/pipeline.sh prints the mode header and forwards the flags in its
  --dry-run command line; defaults stay off; a non-numeric value exits 2.
"""
import ast
import json
import os
import subprocess
import sys
import tempfile

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import REPO  # noqa: E402

TRAINER = os.path.join(REPO, "networks", "train", "tasks", "semantic",
                       "modules", "trainer.py")
CONFIGS = os.path.join(REPO, "tools", "make_run_configs.py")
PIPELINE = os.path.join(REPO, "tools", "pipeline.sh")


def extract(name):
    """Pull one module-level function out of trainer.py WITHOUT importing it.

    The mini helpers are pure stdlib (that is a documented contract in
    trainer.py), so compiling just their AST node into an empty namespace is
    enough -- and it keeps this test runnable on the numpy-only interpreter.
    """
    tree = ast.parse(open(TRAINER).read())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            ns = {}
            exec(compile(ast.Module(body=[node], type_ignores=[]),
                         TRAINER, "exec"), ns)
            return ns[name]
    raise AssertionError("trainer.py has no module-level function %s" % name)


mini_epoch_slices = extract("mini_epoch_slices")
valid_slice = extract("valid_slice")
mini_chunk_log_line = extract("mini_chunk_log_line")


class FakeDataset:
    """25 items standing in for a keyframe split; item i is just i."""

    def __init__(self, size):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        return index


def check_chunk_math():
    ds = FakeDataset(25)
    chunk = 10  # ceil(25/10) = 3 chunks, so epoch 3 must wrap back to 0
    expected = [(0, 10), (10, 20), (20, 25),   # the three disjoint chunks
                (0, 10), (10, 20), (20, 25)]   # ... and the cyclic wrap
    for epoch, want in enumerate(expected):
        got = mini_epoch_slices(epoch, len(ds), chunk)
        assert got == want, "epoch %d -> %s, expected %s" % (epoch, got, want)
        items = [ds[i] for i in range(got[0], got[1])]
        assert items == list(range(want[0], want[1])), \
            "epoch %d items %s != %s" % (epoch, items, list(range(*want)))
    # exact-fit and oversized chunks never subset (whole split every epoch)
    assert mini_epoch_slices(0, 25, 25) == (0, 25)
    assert mini_epoch_slices(3, 25, 25) == (0, 25)
    assert mini_epoch_slices(2, 25, 100) == (0, 25)
    # mode off and degenerate sizes are safe
    assert mini_epoch_slices(0, 25, 0) == (0, 25)
    assert mini_epoch_slices(4, 25, -1) == (0, 25)
    assert mini_epoch_slices(0, 0, 10) == (0, 0)
    print("chunk math: 25 items / chunk 10 -> [0,10) [10,20) [20,25) then "
          "wraps to [0,10); off/oversized/empty keep the full split")


def check_valid_slice():
    ds = FakeDataset(25)
    # Epoch-INDEPENDENT by design (no epoch argument on purpose): the same
    # first-5 items every epoch, so validation curves are comparable.
    for _ in range(6):
        got = valid_slice(len(ds), 5)
        assert got == (0, 5), got
        assert [ds[i] for i in range(got[0], got[1])] == [0, 1, 2, 3, 4]
    assert valid_slice(25, 1000) == (0, 25)   # limit beyond split clamps
    assert valid_slice(25, 0) == (0, 25)      # off
    assert valid_slice(25, -3) == (0, 25)     # negative counts as off
    assert valid_slice(0, 5) == (0, 0)
    print("valid subset: fixed first-5 every epoch; off/oversized/empty safe")


def check_log_line():
    assert mini_chunk_log_line(0, 10, 25) == "mini chunk [0,10)/25"
    assert mini_chunk_log_line(20, 25, 25) == "mini chunk [20,25)/25"
    print("log line: exactly `mini chunk [a,b)/total`")


def check_trainer_wiring():
    """Static contract: the trainer actually uses the helpers per epoch."""
    src = open(TRAINER).read()
    assert "self.mini_chunk = int(" in src and "self.mini_valid = int(" in src, \
        "trainer must read files.epoch_chunk_size/epoch_valid_size"
    assert "def _mini_train_loader(self, epoch)" in src
    assert "def _mini_valid_loader(self)" in src
    assert "torch.utils.data.Subset" in src
    # The parser getters stay the DEFAULT branch of both call sites (off mode
    # is literally the original call, and tools/tests/
    # test_mantruckscenes_trainer_path.py pins those literals); the mini
    # loaders only replace them when they return something.
    assert "mini_loader, mini_line = self._mini_train_loader(epoch)" in src
    assert ("train_loader=self.parser.get_train_set() "
            "if mini_loader is None else mini_loader") in src
    assert "mini_val = self._mini_valid_loader()" in src
    assert ("val_loader=self.parser.get_valid_set() "
            "if mini_val is None else mini_val") in src
    assert "save_to_log(self.log, 'log.txt', mini_line)" in src
    # Scheduler math must stay anchored to the FULL loader, so a short chunk
    # cannot break warmup and the schedule never resets per chunk.
    anchor = src.index("steps_per_epoch = self.parser.get_train_size()")
    assert "self.mini_chunk" not in src[anchor:anchor + 400], \
        "warmup/decay step counts must not be recomputed per chunk"
    print("trainer wiring: per-epoch subset loaders, log line written, "
          "scheduler anchored to the full train size")


def check_configs(tmpdir):
    """make_run_configs.py writes the keys only when asked (>0)."""
    def gen(run, extra):
        proc = subprocess.run(
            [sys.executable, CONFIGS, "--run", run, "--dataset",
             "mantruckscenes", "--dataset-root", tmpdir] + extra,
            capture_output=True, text=True, cwd=REPO)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        return yaml.safe_load(open(os.path.join(run, "data_cfg.yaml"))), \
            json.load(open(os.path.join(run, "run.json")))

    cfg, run_json = gen(os.path.join(tmpdir, "run-off"), [])
    assert "epoch_chunk_size" not in cfg["files"], "off run must not gain keys"
    assert "epoch_valid_size" not in cfg["files"]
    assert "mini_chunk" not in run_json and "mini_valid" not in run_json

    cfg, run_json = gen(os.path.join(tmpdir, "run-on"),
                        ["--mini-chunk", "1000", "--mini-valid", "1000"])
    assert cfg["files"]["epoch_chunk_size"] == 1000, cfg["files"]
    assert cfg["files"]["epoch_valid_size"] == 1000
    assert cfg["version"] == cfg["files"]["version"]  # version rule intact
    assert run_json["mini_chunk"] == 1000
    assert run_json["mini_valid"] == 1000

    bad = subprocess.run([sys.executable, CONFIGS, "--run",
                          os.path.join(tmpdir, "run-bad"),
                          "--dataset", "mantruckscenes", "--mini-chunk", "-5"],
                         capture_output=True, text=True, cwd=REPO)
    assert bad.returncode == 2, "negative --mini-chunk must exit 2"
    print("make_run_configs: files.epoch_chunk_size/epoch_valid_size written "
          "only when > 0, mirrored in run.json, negatives exit 2")


def check_pipeline(tmpdir):
    """pipeline.sh: header + passthrough in dry-run; defaults off; bad value
    rejected before any work."""
    common = ["bash", PIPELINE, "--dataset", "mantruckscenes", "--train-only",
              "--epochs", "2", "--root", tmpdir,
              "--out", os.path.join(tmpdir, "snow"), "--dry-run"]
    proc = subprocess.run(common + ["--mini-chunk", "1000",
                                    "--mini-valid", "1000"],
                          capture_output=True, text=True, cwd=REPO)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert ("mini-epoch mode ON: 1000-kf chunks, fixed 1000-kf validation"
            in proc.stdout), proc.stdout
    assert "--mini-chunk 1000 --mini-valid 1000" in proc.stdout, proc.stdout

    proc = subprocess.run(common, capture_output=True, text=True, cwd=REPO)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "mini-epoch mode" not in proc.stdout, "default must stay off"
    assert "--mini-chunk" not in proc.stdout

    proc = subprocess.run(["bash", PIPELINE, "--train-only",
                           "--mini-chunk", "x", "--dry-run"],
                          capture_output=True, text=True, cwd=REPO)
    assert proc.returncode == 2, "non-numeric --mini-chunk must exit 2"
    print("pipeline.sh: mode header printed, flags forwarded to "
          "make_run_configs.py, defaults off, bad value exits 2")


def main():
    with tempfile.TemporaryDirectory() as tmpdir:
        check_chunk_math()
        check_valid_slice()
        check_log_line()
        check_trainer_wiring()
        check_configs(tmpdir)
        check_pipeline(tmpdir)
    print("OK: mini-epoch chunk/valid slicing, log format, config keys and "
          "pipeline passthrough all verified (CPU, no real data)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
