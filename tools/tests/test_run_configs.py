#!/usr/bin/env python3
"""The run-config generator, the resume check, and the GPU entry point.

These are the pieces an unattended/restarted run depends on, and each of them
had a real failure before it was a test:

1. ``tools/make_run_configs.py`` must set BOTH version keys.  ``Layout`` prefers
   ``files.version`` while ``train.py`` takes ``version=`` separately, and a
   disagreement trains on one split and infers on another, silently.
2. It must narrow the split to the scenes that HAVE sidecars.  Training a
   snowfall run on a mostly-unaugmented split reports plausible numbers for the
   wrong task, which is worse than failing.
3. ``tools/make_snowfall_nuscenes.py``'s resume check must reject a TRUNCATED
   pair.  "Both files exist" was the old test, and a SIGKILL mid-write leaves
   exactly that -- so the old check would train on a half-written label file.
4. ``tools/pipeline.sh`` must build its argparse flags as separate words.  A
   ``${arr[@]/#/--scenes }`` substitution yields one word containing a space and
   made the driver refuse to write any config at all.

Everything here runs on the numpy-only interpreter (plus pyyaml).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import REPO, SYNTH  # noqa: E402

sys.path.insert(0, os.path.join(REPO, "tools"))
import make_snowfall_nuscenes as converter  # noqa: E402
import make_run_configs  # noqa: E402

PY = sys.executable
CONFIGS = os.path.join(REPO, "tools", "make_run_configs.py")


def _make_sidecar_tree(root, scenes):
    """Minimal complete sidecar pairs, no simulator needed."""
    pairs = []
    for scene, count in scenes.items():
        directory = os.path.join(root, "snowfall", scene)
        os.makedirs(directory, exist_ok=True)
        for index in range(count):
            token = "%s%02d" % (scene.replace("-", ""), index)
            sidecar = os.path.join(directory, token + ".snow.npz")
            np.savez_compressed(
                sidecar, idx=np.arange(10, dtype=np.int32),
                label=np.zeros(10, dtype=np.uint8),
                intensity=np.zeros(10, dtype=np.uint8),
                xyz=np.zeros((0, 3), dtype=np.float32), n_input=np.int64(10),
                source_checksum=np.uint64(0))
            with open(os.path.join(directory, token + ".snow.labels.bin"), "wb") as fh:
                fh.write(b"\x01" * 10)
            pairs.append((scene, token))
    return pairs


def run_configs(args, **kwargs):
    """Run tools/make_run_configs.py with the current interpreter and capture it."""
    return subprocess.run([PY, CONFIGS] + args, capture_output=True, text=True,
                          cwd=REPO, **kwargs)


def check_configs_set_both_versions(tmpdir):
    snow = os.path.join(tmpdir, "snow")
    _make_sidecar_tree(snow, {"scene-0001": 3})
    run = os.path.join(tmpdir, "run")
    out = run_configs(["--run", run, "--snowfall-dir", snow,
                       "--version", "v1.0-trainval", "--epochs", "3",
                       "--workers", "5", "--dataset-root", tmpdir])
    cfg = yaml.safe_load(open(os.path.join(run, "data_cfg.yaml")))
    arch = yaml.safe_load(open(os.path.join(run, "arch_cfg.yaml")))
    assert cfg["version"] == cfg["files"]["version"] == "v1.0-trainval", cfg["version"]
    assert cfg["files"]["snowfall_dir"] == snow
    assert arch["train"]["max_epochs"] == 3 and arch["train"]["workers"] == 5
    print("  ok: both version keys agree and the epoch/worker overrides land")


def check_split_narrowed_to_converted_scenes(tmpdir):
    snow = os.path.join(tmpdir, "snow")
    _make_sidecar_tree(snow, {"scene-0001": 3, "scene-0002": 2})
    run = os.path.join(tmpdir, "run")
    proc = run_configs(["--run", run, "--snowfall-dir", snow])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    cfg = yaml.safe_load(open(os.path.join(run, "data_cfg.yaml")))
    # A full-split config would leave nearly every keyframe unaugmented, so the
    # generator must have replaced it with exactly the converted scenes.
    assert cfg["split"]["train"] == ["scene-0001", "scene-0002"], cfg["split"]
    assert cfg["split"]["valid"] == cfg["split"]["train"]
    meta = json.load(open(os.path.join(run, "run.json")))
    assert meta["n_scenes"] == 2 and meta["keyframes"] == 5, meta
    print("  ok: the split is narrowed to converted scenes (%s)" % cfg["split"]["train"])


def check_empty_snowfall_dir_refused(tmpdir):
    snow = os.path.join(tmpdir, "empty")
    os.makedirs(os.path.join(snow, "snowfall", "scene-0001"), exist_ok=True)
    # A FRESH dir: reusing an earlier one would find that test's configs and
    # the assertion below would pass for the wrong reason.
    run = os.path.join(tmpdir, "run-empty")
    proc = run_configs(["--run", run, "--snowfall-dir", snow])
    assert proc.returncode == 2, "an empty sidecar tree must be refused"
    assert not os.path.isfile(os.path.join(run, "data_cfg.yaml")), \
        "no config may be written when there is nothing to train on"
    print("  ok: an empty sidecar tree is refused instead of training plain data")


def check_lone_sidecar_is_not_complete(tmpdir):
    """A half-written pair must not count as converted."""
    snow = os.path.join(tmpdir, "snow")
    _make_sidecar_tree(snow, {"scene-0001": 1})
    scene, token = "scene-0001", "scene000100"
    assert converter.complete_pair(snow, scene, token)
    labels = os.path.join(snow, "snowfall", scene, token + ".snow.labels.bin")
    original = open(labels, "rb").read()

    # 1. truncated label file (what a kill in the middle of the write leaves).
    with open(labels, "wb") as fh:
        fh.write(original[: len(original) // 2])
    assert not converter.complete_pair(snow, scene, token), \
        "a truncated label file was accepted as a finished keyframe"
    with open(labels, "wb") as fh:
        fh.write(original)
    assert converter.complete_pair(snow, scene, token)

    # 2. truncated sidecar (zip central directory is gone).
    sidecar = os.path.join(snow, "snowfall", scene, token + ".snow.npz")
    blob = open(sidecar, "rb").read()
    leftover = os.path.join(tmpdir, "truncated.npz")
    with open(leftover, "wb") as fh:
        fh.write(blob[: len(blob) // 2])
    os.replace(leftover, sidecar)
    assert not converter.complete_pair(snow, scene, token), \
        "a truncated sidecar was accepted as a finished keyframe"

    # 3. a lone sidecar with no label file at all.
    np.savez_compressed(sidecar, idx=np.array([0], np.int32),
                        label=np.zeros(1, np.uint8), intensity=np.zeros(1, np.uint8),
                        xyz=np.zeros((0, 3), np.float32), n_input=np.int64(1))
    assert not converter.complete_pair(snow, scene, token)
    print("  ok: truncated / half-written pairs are detected on resume")


def check_atomic_publish_leaves_no_tmp(tmpdir):
    """The writer must rename into place, never leave .tmp behind on success.

    Also guards the naming rule that actually bit us: `np.savez_compressed`
    APPENDS ".npz" unless the name already ends in it, so a temporary sibling
    named `x.snow.npz.tmp` is written as `x.snow.npz.tmp.npz` and the following
    rename fails.  Asserting only that an `os.replace` call exists is not enough
    -- the earlier version of this check passed while EVERY keyframe failed.
    """
    src = open(os.path.join(REPO, "tools", "make_snowfall_nuscenes.py")).read()
    assert 'os.replace(tmp_sidecar, sidecar_path)' in src, \
        "the sidecar write must be published with an atomic rename"
    assert 'os.replace(tmp_labels, labels_path)' in src, \
        "the label write must be published with an atomic rename"
    assert '_tmp_sidecar_path(sidecar_path)' in src, \
        "the sidecar temporary must come from _tmp_sidecar_path()"
    # Exercise the helper rather than grepping for it: it must keep the .npz
    # extension so np.savez_compressed does not append a second one.
    sidecar, _labels = converter.output_paths(tmpdir, "scene-0001", "abc123")
    tmp_sidecar = converter._tmp_sidecar_path(sidecar)
    assert tmp_sidecar.endswith(".npz"), \
        f"temporary sidecar must end in .npz, got {tmp_sidecar}"
    assert tmp_sidecar != sidecar, "the temporary must differ from the target"
    # And prove the publish really lands, end to end.
    np.savez_compressed(tmp_sidecar, idx=np.arange(3))
    assert not os.path.isfile(sidecar), \
        "np.savez_compressed wrote somewhere other than the temporary"
    os.replace(tmp_sidecar, sidecar)
    assert os.path.isfile(sidecar), "the rename did not produce the sidecar"
    assert not os.path.isfile(tmp_sidecar), "the temporary survived the rename"
    with np.load(sidecar) as handle:
        assert list(handle["idx"]) == [0, 1, 2]
    print("  ok: sidecar + label are published atomically and .tmp is cleaned up")


def check_pipeline_splits_flags_and_is_inert(tmpdir):
    """`--scenes` must arrive as separate argv words, and --dry-run must be safe."""
    script = os.path.join(REPO, "tools", "pipeline.sh")
    assert os.path.isfile(script), script
    # The bug was in the pilot-scene plumbing: ${PILOT_SCENES[@]/#/--scenes }
    # yields ONE word containing a space, so argparse saw a single unknown
    # option and refused to write the config.  Strip comments first -- the
    # driver documents the broken form on purpose.
    src = open(script).read()
    code = "\n".join(line.split("#", 1)[0] for line in src.splitlines())
    assert "${PILOT_SCENES[@]/#" not in code, \
        "the flag-substitution form collapses into one argument"
    assert "cfg_args+=(--scenes" in code, "flags must be built as an array"
    # No environment creation and no baked-in interpreter: the caller supplies
    # the python, and the script only checks for it.
    assert "nix develop" not in code, \
        "pipeline.sh must not create environments; the caller does that"
    assert "--python" in code, "the interpreter must be an argument"

    # `--list` must work with no dataset root and no dependencies.
    proc = subprocess.run(["bash", script, "--list"], capture_output=True,
                          text=True, cwd=REPO)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    # A dry run must print the real commands, create nothing, and not require
    # torch (it must not even probe for it before printing).
    proc = subprocess.run(["bash", script, "--dry-run", "--root", tmpdir,
                           "--out", os.path.join(tmpdir, "snowfall"),
                           "--scene", "scene-0001", "--python", sys.executable],
                          capture_output=True, text=True, cwd=REPO)
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out
    assert "make_snowfall_nuscenes.py" in out, out
    assert "--scene scene-0001" in out, \
        "repeated --scene flags must be separate words (got: %s)" % out
    assert "make_run_configs.py" in out, out
    assert not os.path.exists(os.path.join(tmpdir, "snowfall", "snowfall")), \
        "a dry run must not write sidecars"
    print("  ok: pipeline.sh builds separate flags and --dry-run is inert")


def check_resume_refuses_a_changed_class_space(tmpdir):
    """Resuming across a head-width change must fail loudly, not deep in torch.

    A checkpoint carries the head width it was trained with, and the head is
    sized from len(learning_map_inv).  The 4-wide -> 3-wide merge makes every
    pre-merge checkpoint unusable, and the failure mode without this guard is a
    shape mismatch inside load_state_dict after the dataset has been loaded.
    """
    script = os.path.join(REPO, "tools", "pipeline.sh")
    # `--resume NAME` resolves against <repo>/logs/pipeline, so the probe run has
    # to live there; it is removed again below.
    name = "__resume_probe_%d" % os.getpid()
    run = os.path.join(REPO, "logs", "pipeline", name)
    logdir = os.path.join(run, "log", "logs", "xsnowfall")
    os.makedirs(logdir)
    try:
        _write_probe_run(run, logdir, tmpdir)
        proc = subprocess.run(["bash", script, "--resume", name,
                               "--dry-run", "--python", sys.executable],
                              capture_output=True, text=True, cwd=REPO)
        out = proc.stdout + proc.stderr
        assert proc.returncode != 0, \
            "resuming a 4-wide checkpoint against a 3-wide config must be refused"
        assert "class space changed" in out, out
        assert "4-wide" in out and "3 classes" in out, out
    finally:
        shutil.rmtree(run, ignore_errors=True)
    print("  ok: resume refuses a checkpoint from a different class space")


def _write_probe_run(run, logdir, tmpdir):
    """A minimal run dir: a 4-channel checkpoint, a 3-wide data config."""
    import zipfile
    pkl = (b"\x80\x04\x95\x00\x00\x00\x00\x00\x00\x00\x00\x8c\x05torch"
           b"\x94\x8c\x06Tensor\x94\x93\x94\x8c\rlogits.weight\x94"
           b"\x85\x94QK\x00(K\x04K K\x01K\x01t\x94")
    with zipfile.ZipFile(os.path.join(logdir, "FourDenoiseNet"), "w") as z:
        z.writestr("archive/data.pkl", pkl)
    with open(os.path.join(run, "run.json"), "w") as f:
        f.write('{"dataset_root": "%s", "epochs": 1, "version": "v1.0-trainval"}'
                % tmpdir)
    with open(os.path.join(run, "data_cfg.yaml"), "w") as f:
        f.write("learning_map_inv:\n  0: 255\n  1: 1\n  2: 0\n")
    with open(os.path.join(run, "arch_cfg.yaml"), "w") as f:
        f.write("dataset:\n  name: nuscenes\n")


def main():
    print("run configs, resume integrity, GPU entry point")
    if not os.path.isfile(CONFIGS):
        print("    SKIP: tools/make_run_configs.py not found")
        return
    with tempfile.TemporaryDirectory(prefix="run_configs_") as tmpdir:
        check_configs_set_both_versions(tmpdir)
        check_split_narrowed_to_converted_scenes(tmpdir)
        check_empty_snowfall_dir_refused(tmpdir)
        check_lone_sidecar_is_not_complete(tmpdir)
        check_atomic_publish_leaves_no_tmp(tmpdir)
        check_pipeline_splits_flags_and_is_inert(tmpdir)
        check_resume_refuses_a_changed_class_space(tmpdir)
    print("\nRUN CONFIGS OK")


if __name__ == "__main__":
    main()
