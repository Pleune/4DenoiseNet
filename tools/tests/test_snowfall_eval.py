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

1. with ``--snowfall-dir`` the merged noise class scores 1.000 AND the
   per-source breakdown attributes those positives to the SYNTHETIC SNOW
   source (not to real lidarseg void) -- i.e. the augmented ground truth really
   reaches the evaluator, and merged-head predictions can still be split by
   source;
2. WITHOUT it the same run fails LOUDLY (the prediction was made on the
   augmented cloud, so its point count no longer matches the raw scan) instead
   of silently reporting a wrong score of 0.000.

NOTE the default config MERGES synthetic snow into the real-void class (see
config/labels/nuscenes-lidarseg.yaml), so there is deliberately no 'snow' row
in the PRIMARY report any more; the snow/void separation lives in the
breakdown block this test also pins.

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
    """{class name: IoU} from the OVERALL report block only.

    `evaluate_iou.py` prints the per-weather breakdown AFTER the overall block
    and reuses the identical `IoU class ...` lines, so a scan of the whole
    output would return whichever block came last.  Stop at the breakdown.
    """
    rows = {}
    for line in out.splitlines():
        if "per-weather breakdown" in line or "per-source breakdown" in line:
            break
        if line.startswith("IoU class "):
            name = line.split("[", 1)[1].split("]", 1)[0].strip()
            rows[name] = float(line.rsplit("=", 1)[1])
    if not rows:
        raise AssertionError("no per-class IoU lines in:\n" + out[-2000:])
    return rows


def _breakdown(out):
    """{'noise (void)': {...}, 'snow (sim)': {...}} from the breakdown block."""
    rows = {}
    inside = False
    for line in out.splitlines():
        if "per-source breakdown" in line:
            inside = True
            continue
        if inside and ("per-weather breakdown" in line
                       or line.startswith("below can be")):
            break
        s = line.strip()
        if inside and (s.startswith("noise (") or s.startswith("snow (")):
            name = s.split("support", 1)[0].strip()
            fields = {}
            rest = s.split("support", 1)[1]
            fields["support"] = int(rest.split()[0])
            if "recall" in rest:
                fields["recall"] = float(rest.split("recall", 1)[1].split()[0])
            rows[name] = fields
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
        # the merged positive class -- there is no separate 'snow' class any more
        assert "noise" in row, "no positive class in the report: %s" % list(row)
        assert abs(row["noise"] - 1.0) < 1e-6, (
            "an ORACLE prediction scored noise IoU %.4f -- the augmented ground "
            "truth is not reaching the evaluator" % row["noise"])
        assert "SYNTHETIC snowfall ground truth" in proc.stdout, \
            "report() did not disclose that synthetic GT was used"

        # The breakdown is what keeps the merge honest.  A single merged
        # 'noise' IoU says nothing about WHERE the positives come from; an
        # oracle prediction on augmented data must attribute them to synthetic
        # snow, and whatever real lidarseg void the fixture also carries must be
        # reported as its OWN source rather than silently folded in.
        bd = _breakdown(proc.stdout)
        print("  breakdown: %s" % bd)
        assert "snow (sim)" in bd and "noise (void)" in bd, bd
        assert bd["snow (sim)"]["support"] > 0, bd
        assert abs(bd["snow (sim)"]["recall"] - 1.0) < 1e-6, bd
        # The split must actually SPLIT.  The synthetic fixture's lidarseg DOES
        # carry real raw-0 void (~5% of points), so BOTH sources must have
        # non-zero support and neither may absorb the other.  A weaker
        # 'void < merged support' check passes when void collapses to 0, which
        # is exactly the failure mode this is meant to catch (measured: it did).
        assert bd["noise (void)"]["support"] > 0, (
            "real lidarseg void has no support in the breakdown -- it was folded "
            "into the snow source instead of being reported separately: %s" % bd)
        assert bd["snow (sim)"]["support"] > bd["noise (void)"]["support"], bd
        print("  ok: --snowfall-dir scores oracle noise IoU %.3f, all of it "
              "attributed to synthetic snow" % row["noise"])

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
