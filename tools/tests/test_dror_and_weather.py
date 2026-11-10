"""End-to-end tests for DROR_infer.py and evaluate_iou.py's --weather filter.

Two things in the repo are only observable by actually RUNNING the scripts:

  * DROR_infer.py writes raw-id `<token>.label` predictions whose values are the
    config-resolved positive/negative classes (0/1 for nuScenes, 1/0 for
    snowy-KITTI) and which evaluate_iou.py can consume;
  * evaluate_iou.py's --weather filter actually restricts the scene list (it
    used to be printed but ignored, so snow-only numbers were really
    whole-split numbers).
"""
import os
import shutil
import sys

import numpy as np
import yaml

import _common
from _common import PREDS, run_script, synth_cfg, weather_of

_common.chdir_semantic()

from common.dataset_paths import Layout


def scene_token_pairs(cfg):
    layout = Layout(cfg["dataroot"], cfg)
    return {s: layout.scene_tokens(s) for s in cfg["split"]["valid"]}


def main():
    os.makedirs(_common.WORK, exist_ok=True)
    # scene-0001 is snow (set explicitly by the shared fixture's
    # --synthetic-snow-scene 0; real nuScenes has zero snow scenes), scene-0003
    # is rain.
    cfg_path = synth_cfg(split={"train": ["scene-0002", "scene-0004"],
                                "valid": ["scene-0001", "scene-0003"],
                                "test": []}, name="cfg_dror.yaml")
    cfg = yaml.safe_load(open(cfg_path))
    pairs = scene_token_pairs(cfg)
    print("scenes     :", {s: (weather_of(cfg, s), len(t)) for s, t in pairs.items()})
    assert weather_of(cfg, "scene-0001") == "snow"
    assert weather_of(cfg, "scene-0003") == "rain"

    # ---------- DROR baseline over the synthetic nuScenes valid split --------
    # WORK/PREDS may be a shared, reused directory (the default is
    # /tmp/fourdenoise_nusc_tests), so start from a clean prediction tree:
    # otherwise files left by a previous run are counted and the assertion
    # below sees twice as many predictions as there are keyframes.
    out_root = os.path.join(PREDS, "dror")
    shutil.rmtree(out_root, ignore_errors=True)
    proc = run_script("DROR_infer.py",
                      ["-d", cfg["dataroot"], "-dc", cfg_path, "-p", out_root,
                       "-s", "valid"])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "DROR positive class: raw 0" in proc.stdout, proc.stdout[-600:]
    assert "DROR negative class: raw 1" in proc.stdout, proc.stdout[-600:]

    layout = Layout(cfg["dataroot"], cfg)
    total = 0
    for scene, tokens in pairs.items():
        files = layout.prediction_files(out_root, scene)
        print("  %s: %d prediction files" % (scene, len(files)))
        assert len(files) == len(tokens), (scene, len(files), len(tokens))
        for f in files:
            vals = np.fromfile(f, dtype=np.uint32)
            # raw ids are the positive/negative classes (0/1 here) in the low
            # bits; the instance id is 0, so the uint32 values must be exactly
            # {0, 1}.
            assert set(np.unique(vals).tolist()) <= {0, 1}, np.unique(vals)
            assert len(vals) == 5000, len(vals)
            total += 1
    assert total == 6, total

    # evaluate_iou.py must be able to consume them.
    proc = run_script("evaluate_iou.py",
                      ["-d", cfg["dataroot"], "-p", out_root, "-s", "valid",
                       "-dc", cfg_path])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    acc, iou = _overall(proc.stdout)
    print("dror score : acc %.4f meanIoU %.4f (meaningless on random-walk "
          "points; only finiteness is asserted)" % (acc, iou))
    assert 0.0 <= acc <= 1.0 and 0.0 <= iou <= 1.0, (acc, iou)

    # ---------- --weather actually filters ----------------------------------
    # NOTE `severe` (snow|rain|fog) must be measured on a split that ALSO holds
    # a non-severe scene, else "severe == every scene" is indistinguishable from
    # "no filter applied at all".  scene-0004 is clear, so the filtered split is
    # scene-0001 (snow) + scene-0003 (rain) + scene-0004 (clear).
    cfg_path2 = synth_cfg(split={"train": ["scene-0002"],
                                 "valid": ["scene-0001", "scene-0003", "scene-0004"],
                                 "test": []}, name="cfg_dror_weather.yaml")
    cfg2 = yaml.safe_load(open(cfg_path2))
    layout2 = Layout(cfg2["dataroot"], cfg2)
    n_snow = len(layout2.scene_tokens("scene-0001"))
    n_rain = len(layout2.scene_tokens("scene-0003"))
    n_clear = len(layout2.scene_tokens("scene-0004"))
    total2 = n_snow + n_rain + n_clear
    assert n_clear > 0, "fixture must contain a non-severe scene"
    # This split is wider than the DROR run above, so give scene-0004 a
    # prediction file too (evaluate_iou skips scenes with no predictions).
    _common.write_predictions(cfg2, out_root)

    weathers = {}
    for want in ("snow", "rain", "clear", "severe", None):
        args = ["-d", cfg2["dataroot"], "-p", out_root, "-s", "valid",
                "-dc", cfg_path2]
        if want:
            args += ["-w", want]
        proc = run_script("evaluate_iou.py", args)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        n = _scans_reported(proc.stdout)
        weathers[want] = n
        print("  --weather %-7s -> %s scans" % (want or "(none)", n))

    assert weathers["snow"] == n_snow, weathers
    assert weathers["rain"] == n_rain, weathers
    assert weathers["severe"] == n_snow + n_rain, weathers
    assert weathers["severe"] < total2, weathers   # the filter really dropped one
    assert weathers[None] == total2, weathers
    assert weathers["clear"] == n_clear, weathers

    print("\nDROR + WEATHER OK")


def _overall(out):
    lines = out.splitlines()
    for i, line in enumerate(lines):
        if "copied straight for paper table" in line:
            csv = [float(x) for x in lines[i + 1].split(",")]
            return csv[-1], csv[-2]
    raise AssertionError("no paper table in:\n" + out[-500:])


def _scans_reported(out):
    """Scans counted in the FIRST 'set (N scans)' block (the unfiltered split)."""
    for line in out.splitlines():
        if " set (" in line and "scans)" in line:
            return int(line.split("(", 1)[1].split()[0])
    return 0


if __name__ == "__main__":
    main()
