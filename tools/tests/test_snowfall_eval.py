#!/usr/bin/env python3
"""Evaluation must be able to score against SYNTHETIC snowfall ground truth.

``evaluate_iou.py`` reads ground truth through ``Layout.label_files()``, which
resolves the plain lidarseg ``.bin`` files -- and those contain NO snow (raw 32
never occurs in real nuScenes).  So a snow-trained prediction would have been
scored against CLEAN labels: no exception, plausible-looking numbers, and a
snow class that can never score above zero.  The opt-in ``--snowfall-dir`` flag
fixes that by loading BOTH clouds from the sidecar's augmented (point-dropped)
form and the labels from ``.snow.labels.bin``.

This test is the permanent guard for that behaviour.  It builds sidecars with
the same helpers ``test_snowfall_dataset.py`` uses, writes ORACLE predictions
(copy the augmented labels) and asserts:

1. with ``--snowfall-dir`` the snow class scores 1.000 -- the augmented ground
   truth really reaches the evaluator;
2. WITHOUT it the same run fails LOUDLY (the prediction was made on the
   augmented cloud, so its point count no longer matches the raw scan) instead
   of silently reporting a wrong snow score of 0.000.

It deliberately does NOT run the simulator (a sidecar is just an npz), so it
runs in the numpy-only interpreter.
"""
import os
import sys
import tempfile

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_snowfall_dataset as dataset_test  # noqa: E402
from _common import REPO, SYNTH, run_script, synth_cfg  # noqa: E402
from test_snowfall_dataset import build_sidecars  # noqa: E402

# Importing test_snowfall_dataset put the stub/train/semantic dirs on sys.path
# and chdir'd into the semantic task dir, which evaluate_iou.py also needs.
from common.dataset_paths import Layout  # noqa: E402

SC = dataset_test.sc  # the sidecar reader under test


def _mini_cfg():
    cfg = yaml.safe_load(open(os.path.join(REPO, "config", "labels",
                                           "nuscenes-mini.yaml")))
    cfg["dataroot"] = SYNTH
    return cfg


def write_oracle_predictions(root, version, scene, out_root, snow_dir):
    """Write each keyframe's AUGMENTED labels as a prediction file.

    This is the upper bound the evaluator should reach: the prediction is
    exactly the ground truth it will be compared against.  Prediction files are
    named by the scan stem, which is what ``evaluate_iou.py`` looks up.
    """
    layout = Layout(root, _mini_cfg())
    layout.create_prediction_dir(out_root, scene)
    written = []
    for _ts, token, scan_path, _label_path in layout.scene_entries(scene):
        _sc_path, labels_path = SC.mirror_paths(snow_dir, scene, token)
        labels = np.fromfile(labels_path, dtype=np.uint8)
        path = os.path.join(layout.prediction_dir(out_root, scene),
                            layout.scan_token(scan_path) + ".label")
        labels.astype(np.int32).tofile(path)
        written.append(path)
    return written


def _class_ious(out):
    """{class name: IoU} from evaluate_iou.py's per-class report lines.

    The spreadsheet row that follows is bare numbers with no header, so the
    named lines are the only way to know which column is snow.
    """
    rows = {}
    for line in out.splitlines():
        if line.startswith("IoU class "):
            name = line.split("[", 1)[1].split("]", 1)[0].strip()
            rows[name] = float(line.rsplit("=", 1)[1])
    if not rows:
        raise AssertionError("no per-class IoU lines in:\n" + out[-2000:])
    return rows


def main():
    print("snowfall evaluation wiring")
    assert os.path.isdir(SYNTH), (
        "synthetic fixture missing at %s -- run tools/tests/run_all.py first" % SYNTH)
    version = "v1.0-mini"
    scene = "scene-0001"
    with tempfile.TemporaryDirectory(prefix="snowfall_eval_") as tmpdir:
        snow_dir = os.path.join(tmpdir, "snow")
        # EVERY keyframe of the scene needs a sidecar: evaluate_iou.py mixes
        # augmented and plain keyframes within one scene, and an oracle
        # prediction written on the augmented cloud would then be compared
        # against the raw scan for the keyframes that lack one.
        sidecars = build_sidecars(SYNTH, version, scene, snow_dir, limit=64, seed=11)
        assert sidecars, "no sidecars built"
        n_entries = len(Layout(SYNTH, _mini_cfg()).scene_entries(scene))
        assert len(sidecars) == n_entries, (len(sidecars), n_entries)

        cfg_path = synth_cfg(split={"train": [], "valid": [scene], "test": []},
                             dataroot=SYNTH, base="nuscenes-mini.yaml",
                             name="cfg_snow_eval.yaml")
        cfg = yaml.safe_load(open(cfg_path))
        cfg["files"]["snowfall_dir"] = snow_dir
        with open(cfg_path, "w") as f:
            yaml.safe_dump(cfg, f)

        pred_root = os.path.join(tmpdir, "preds")
        written = write_oracle_predictions(SYNTH, version, scene, pred_root,
                                           snow_dir)
        assert written, "no oracle predictions written"
        print("  built %d sidecars, %d oracle predictions"
              % (len(sidecars), len(written)))

        # ---- 1. with --snowfall-dir: the snow class must reach the evaluator --
        proc = run_script("evaluate_iou.py",
                          ["-d", SYNTH, "-dc", cfg_path, "-p", pred_root,
                           "-s", "valid", "--snowfall-dir", snow_dir],
                          timeout=900)
        assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
        row = _class_ious(proc.stdout)
        print("  snowfall row: %s" % {k: round(v, 3) for k, v in row.items()})
        snow_keys = [k for k in row if "snow" in k.lower()]
        assert snow_keys, "no snow column in the report: %s" % list(row)
        snow_iou = max(row[k] for k in snow_keys)
        assert abs(snow_iou - 1.0) < 1e-6, (
            "an ORACLE prediction scored snow IoU %.4f -- the augmented ground "
            "truth is not reaching the evaluator" % snow_iou)
        assert "SYNTHETIC snowfall ground truth" in proc.stdout, \
            "report() did not disclose that synthetic GT was used"
        print("  ok: --snowfall-dir scores oracle snow IoU %.3f" % snow_iou)

        # ---- 2. without it: must fail loudly, not silently score 0 -----------
        proc = run_script("evaluate_iou.py",
                          ["-d", SYNTH, "-dc", cfg_path, "-p", pred_root,
                           "-s", "valid"], timeout=900)
        combined = proc.stderr + proc.stdout
        assert proc.returncode != 0, (
            "without --snowfall-dir the augmented prediction silently scored:\n"
            + proc.stdout[-1500:])
        assert "--snowfall-dir" in combined, (
            "the failure did not tell the user to pass --snowfall-dir:\n"
            + combined[-1500:])
        print("  ok: without --snowfall-dir the run fails with an actionable hint")
    print("\nSNOWFALL EVAL OK")


if __name__ == "__main__":
    main()
