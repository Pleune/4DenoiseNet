"""Encoding-contract tests for evaluate_iou.py (both datasets).

The single most dangerous bug in this migration class is confusing RAW dataset
class ids with XENTROPY training ids.  These tests pin the contract:

  * prediction files written by this repo hold RAW ids in int32 <token>.label
  * evaluate_iou.py remaps them raw->xentropy with learning_map (that is what
    modules/user.py's to_orig_fn implies)
  * an all-noise prediction must score noise-IoU high and clean-IoU zero, and
    an all-clean prediction the opposite -- the case that catches a raw/clean
    inversion.
"""
import os
import numpy as np

from _common import (REPO, PREDS, chdir_semantic, run_script, synth_cfg,
                     write_predictions)
import _common

chdir_semantic()
import yaml


def evaluate(mode, flip=0.2):
    cfg_path = synth_cfg(split={"train": ["scene-0001", "scene-0002"],
                                "valid": ["scene-0003", "scene-0004"],
                                "test": []}, name="cfg_eval.yaml")
    cfg = yaml.safe_load(open(cfg_path))
    write_predictions(cfg, PREDS, mode=mode, flip=flip)
    proc = run_script("evaluate_iou.py",
                      ["-d", cfg["dataroot"], "-p", PREDS, "-s", "valid",
                       "-dc", cfg_path])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc.stdout, cfg


def per_class(out):
    """{'clean': 0.95, 'noise': 0.0} from the OVERALL ('valid set') block.

    evaluate_iou.py prints a full per-weather report block AFTER the overall
    one, reusing the identical `IoU class ...` lines, so this must stop at the
    `per-weather breakdown` header.  An earlier version scanned the whole output
    and silently returned the LAST weather bucket instead of the overall
    numbers (it passed only because the fixture gave every scene the same noise
    fraction).
    """
    got = {}
    for line in out.splitlines():
        if "per-weather breakdown" in line:
            break
        # `IoU class 1 [clean] = 0.950`
        if line.strip().startswith("IoU class") and "[" in line and "=" in line:
            name = line.split("[", 1)[1].split("]", 1)[0]
            got[name] = float(line.rsplit("=", 1)[1].strip())
    return got


def overall(out):
    """(acc, mean_iou) from the FIRST 'below can be copied' Table line."""
    lines = out.splitlines()
    for i, line in enumerate(lines):
        if "copied straight for paper table" in line:
            csv = lines[i + 1].split(",")
            # clean,noise,mean,acc  -> last two are mean IoU then accuracy
            return float(csv[-1]), float(csv[-2])
    raise AssertionError("no paper-table line in output:\n" + out[-800:])


def main():
    os.makedirs(_common.WORK, exist_ok=True)
    close = lambda a, b, tol=1e-6: abs(a - b) <= tol

    # --- oracle: predictions == ground truth (before the deliberate flip) ---
    # NOTE the TRAINING label space is 3-wide: xentropy 0 unlabelled (ignored),
    # 1 clean, 2 noise (real lidarseg void AND synthetic snowfall -- the two
    # positives are merged in the head, see config/labels/nuscenes-lidarseg.yaml
    # and the per-source breakdown below).  The fixture carries no label 32, so
    # the merged noise class is driven entirely by real void here.
    out, _ = evaluate("oracle", flip=0.0)
    acc, iou = overall(out)
    cls = per_class(out)
    print("oracle     : acc %.3f meanIoU %.3f %s" % (acc, iou, cls))
    assert close(acc, 1.0), acc
    assert close(cls.get("clean", -1), 1.0) and close(cls.get("noise", -1), 1.0)
    # both labelled classes perfect => mean IoU is exactly 1.0 now that the
    # unused snow class no longer drags it down.
    assert close(iou, 1.0, 5e-4), (iou, cls)

    # --- all clean: noise IoU must be 0, clean IoU ~ the clean point fraction ---
    out, _ = evaluate("all_clean")
    acc, iou = overall(out)
    cls = per_class(out)
    print("all_clean  : acc %.3f meanIoU %.3f %s" % (acc, iou, cls))
    assert close(cls["noise"], 0.0), cls
    assert 0.9 < cls["clean"] <= 1.0, cls
    assert close(acc, 0.95, 1e-3), acc          # 95% of points are clean

    # --- all noise: clean IoU must be 0, noise IoU ~ the noise fraction ---
    out, _ = evaluate("all_noise")
    acc, iou = overall(out)
    cls = per_class(out)
    print("all_noise  : acc %.3f meanIoU %.3f %s" % (acc, iou, cls))
    assert close(cls["clean"], 0.0), cls
    assert close(cls["noise"], 0.05, 1e-3), cls

    # --- oracle + deliberate 20% clean->noise flip: this is the mode that
    #     catches a raw/clean INVERSION, and it exercises the flip path that
    #     used to be advertised but never taken.  Flipping 20% of clean points
    #     to noise leaves recall (of GT noise) at 1.0 but craters precision.
    out, _ = evaluate("oracle", flip=0.2)
    acc, iou = overall(out)
    cls = per_class(out)
    print("flip0.2    : acc %.3f meanIoU %.3f %s" % (acc, iou, cls))
    # every GT noise point is still predicted noise => noise recall 1.0, so the
    # noise IoU is strictly between the perfect and the inverted cases, and the
    # clean IoU must fall well below 1.0.
    assert 0.0 < cls["noise"] < 1.0, cls
    assert cls["clean"] < 0.99, cls
    assert 0.5 < acc < 1.0, acc

    # --- inverted: every point wrong, both class IoUs must vanish ---
    out, _ = evaluate("inverted")
    acc, iou = overall(out)
    cls = per_class(out)
    print("inverted   : acc %.3f meanIoU %.3f %s" % (acc, iou, cls))
    assert close(iou, 0.0, 1e-6), (iou, cls)
    assert cls["clean"] < 1e-6 and cls["noise"] < 1e-6, cls

    # --- KITTI regression through the shared code ---
    # cat: 'snow' is raw 1 == the POSITIVE class on snowyKITTI (the reverse of
    # nuScenes' raw 0).  `oracle` writes prediction == GT; `inverted` writes the
    # opposite, which is what actually pins the DIRECTION of the mapping -- an
    # oracle-only check is satisfied by any self-consistent mapping.
    kitti = _kitti_fixture()
    cfg = os.path.join(_common.WORK, "kitti.yaml")
    import yaml as _y
    src = _y.safe_load(open(os.path.join(REPO, "networks/train/tasks/semantic/"
                                        "config/labels/snowy-kitti.yaml")))
    src["dataroot"] = kitti
    src["split"] = {"train": [], "valid": ["05"], "test": []}
    _y.safe_dump(src, open(cfg, "w"))
    kpreds = os.path.join(kitti, "preds")
    proc = run_script("evaluate_iou.py",
                      ["-d", kitti, "-p", kpreds, "-s", "valid", "-dc", cfg])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    acc, iou = overall(proc.stdout)
    kcls = per_class(proc.stdout)
    print("kitti      : acc %.3f meanIoU %.3f %s" % (acc, iou, kcls))
    assert close(acc, 1.0) and close(iou, 1.0), (acc, iou)
    assert close(kcls["snow"], 1.0) and close(kcls["non-snow"], 1.0), kcls

    # KITTI inverted: every point wrong => both KITTI classes vanish.  Without
    # this, an inverted snow<->non-snow mapping would still score 1.0 above.
    import numpy as _np
    for i in range(3):
        p = os.path.join(kpreds, "sequences", "05", "predictions",
                         "%06d.label" % i)
        lab = _np.fromfile(p, dtype=_np.int32)
        _np.where(lab == 1, 0, 1).astype(_np.int32).tofile(p)
    proc = run_script("evaluate_iou.py",
                      ["-d", kitti, "-p", kpreds, "-s", "valid", "-dc", cfg])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    acc, iou = overall(proc.stdout)
    kcls = per_class(proc.stdout)
    print("kitti inv  : acc %.3f meanIoU %.3f %s" % (acc, iou, kcls))
    assert close(iou, 0.0, 1e-6), (iou, kcls)
    assert kcls["snow"] < 1e-6 and kcls["non-snow"] < 1e-6, kcls

    # --- per-source breakdown: the merged head must still let the SAME
    #     predictions be split by ground-truth source.  The fixture's GT has no
    #     raw 32, so this asserts the block appears AND attributes every true
    #     positive to the real-void source rather than to snow.
    out, _ = evaluate("all_noise")
    assert "per-source breakdown" in out, out[-1500:]
    bd = {}
    for line in out.splitlines():
        if "per-source breakdown" in line:
            bd = {}
            continue
        s = line.strip()
        if s.startswith("noise (void)") or s.startswith("snow (sim)"):
            name = s.split("support", 1)[0].strip()
            bd[name] = s
    print("breakdown  :", bd)
    assert "noise (void)" in bd, bd
    assert "snow (sim)" in bd, bd

    def field(line, key):
        return float(line.split(key, 1)[1].split()[0])

    # every predicted-noise point comes from real void on this fixture, and the
    # snow source has ZERO support -- it must be reported as 0, not omitted and
    # not silently attributed to the void source.
    assert close(field(bd["noise (void)"], "recall"), 1.0, 5e-3), bd
    assert bd["snow (sim)"].split("support", 1)[1].split()[0] == "0", bd

    print("\nENCODING CONTRACT OK")


def _kitti_fixture():
    """A tiny KITTI-layout tree, built only if numpy can write it."""
    root = os.path.join(_common.WORK, "kitti")
    seq = os.path.join(root, "sequences", "05")
    scans = os.path.join(seq, "snow_velodyne")
    labels = os.path.join(seq, "snow_labels")
    preds = os.path.join(root, "preds", "sequences", "05", "predictions")
    for d in (scans, labels, preds):
        os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(3)
    n = 4000
    pts = rng.normal(size=(n, 4)).astype(np.float32)
    pts[:, 3] = np.abs(pts[:, 3])
    lab = np.zeros(n, dtype=np.int32)
    lab[: n // 5] = 1  # snowyKITTI: 1 == snow == the POSITIVE class
    for i in range(3):
        pts.tofile(os.path.join(scans, "%06d.bin" % i))
        lab.tofile(os.path.join(labels, "%06d.label" % i))
        # oracle prediction in raw id space
        lab.tofile(os.path.join(preds, "%06d.label" % i))
    return root


if __name__ == "__main__":
    main()
