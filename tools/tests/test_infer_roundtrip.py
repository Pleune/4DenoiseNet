"""Round-trip test for infer.py's exact prediction write path.

infer.py does NOT write labels directly: it runs the network to get a
(H, W) per-cell argmax, gathers it back to per-point order with the scan's
projection indices, forces unprojected points to class 1, casts to int32, THEN
maps xentropy -> raw with to_orig_fn (= learning_map_inv) and writes the file.

This test reproduces that write path and checks that evaluate_iou.py recovers
the right numbers, which is the strongest available evidence that the
raw/xentropy contract is wired end to end.
"""
import os

import numpy as np
import yaml

import _common
from _common import PREDS, run_script, synth_cfg

_common.chdir_semantic()

from common.dataset_paths import Layout, resolve_sensor
from common.laserscan import SemLaserScan
from dataset.nuscenes.parser import NuScenes

# `to_orig_fn` is `NuScenes.to_original`, i.e. `map(label, learning_map_inv)`.
# NOTE: this MUST go through the parser's own LUT helper.  A hand-rolled
# `np.vectorize(dict.get)` silently infers int64 and `tofile` then writes 8
# bytes per point, producing a file that evaluate_iou.py reads back as twice as
# many int32 values ("Scan and Label don't contain same number of points").
TO_ORIG = lambda pred_np: NuScenes.map(pred_np, INV)


def _make_scan(cfg, root):
    """Build a SemLaserScan exactly the way the nuScenes parser does."""
    H, W, fov_up, fov_down = resolve_sensor(cfg)
    files = cfg["files"]
    return SemLaserScan(
        cfg["color_map"], project=True, H=H, W=W, fov_up=fov_up,
        fov_down=fov_down,
        feature_dim=int(files.get("scan_feature_dim", 5)),
        use_channels=int(files.get("scan_use_channels", 4)),
        label_dtype=np.dtype(files.get("label_dtype", "uint8")),
        label_has_instance=bool(files.get("label_has_instance", False)),
        label_ext=files.get("label_ext", "_lidarseg.bin")), H, W


def _write_via_infer_path(cfg, mode, pred_root, split="valid"):
    """Reproduce modules/user.py's post-network write path."""
    global INV
    layout = Layout(cfg["dataroot"], cfg)
    INV = {int(k): int(v) for k, v in cfg["learning_map_inv"].items()}
    lut = np.zeros(256, dtype=np.int64)
    for raw, xent in cfg["learning_map"].items():
        lut[int(raw) % 256] = int(xent)

    n_written = 0
    n_collisions = 0
    oracle_pairs = []
    for scene in cfg["split"].get(split, []):
        # scene_entries gives the REAL metadata-resolved paths (and the sample
        # token); prediction files are keyed by Layout.scan_token(scan_path),
        # which is the scan stem -- NOT the sample token on real nuScenes.
        entries = layout.scene_entries(scene)
        if not entries:
            continue
        layout.create_prediction_dir(pred_root, scene)
        for _ts, token, scan_path, label_path in entries:
            scan, H, W = _make_scan(cfg, cfg["dataroot"])
            scan.open_scan(scan_path)
            scan.open_label(label_path)

            # open_label() (not open_label_raw) is the parser's GT path: for
            # nuScenes that is uint8 raw ids with no instance bits.
            gt_xent = lut[scan.sem_label]  # what the network *would* predict
            py, px = np.asarray(scan.proj_y), np.asarray(scan.proj_x)

            if mode == "oracle":
                proj = np.zeros((H, W), dtype=np.int64)
                proj[py, px] = gt_xent
                # Points that collide in the range image necessarily share one
                # cell, so the last writer wins for all of them.  This is
                # inherent to the projection (KITTI included), so the oracle
                # ceiling is what the cell-shared labels can recover.
                oracle_pairs.append((proj[py, px].copy(), gt_xent.copy()))
            elif mode == "all_clean":
                proj = np.full((H, W), 1, dtype=np.int64)
            elif mode == "all_noise":
                proj = np.full((H, W), 2, dtype=np.int64)
            else:
                raise ValueError(mode)

            # ---- verbatim user.py path from here on ----
            unproj_argmax = proj[scan.proj_y, scan.proj_x]
            # Only padded points (beyond npoints) carry the -1 sentinel; with
            # batch size 1 and no padding this mask is empty, as it is here.
            unproj_xyz = scan.proj_xyz[scan.proj_y, scan.proj_x]
            unproj_argmax[np.all(unproj_xyz == -1.0, axis=1)] = 1
            pred_np = unproj_argmax.reshape((-1)).astype(np.int32)
            pred_np = TO_ORIG(pred_np)  # == to_orig_fn
            assert pred_np.dtype == np.int32, (
                "to_orig_fn must yield int32; int64 would write 8 bytes/point "
                "and desynchronise the prediction file: got %s" % pred_np.dtype)
            path = os.path.join(layout.prediction_dir(pred_root, scene),
                                layout.scan_token(scan_path) + ".label")
            pred_np.tofile(path)
            size = os.path.getsize(path)
            assert size == 4 * len(pred_np), (size, len(pred_np))
            n_written += 1
            n_collisions += int(
                len(py) - len(np.unique(py.astype(np.int64) * W + px)))
    expect = None
    if oracle_pairs:
        # Aggregate exactly like modules/ioueval.py: count the confusion over
        # ALL scans, then take the mean of the per-class Jaccard indices.
        # 3 classes: 0 unlabelled (ignored), 1 clean, 2 noise (real void AND
        # synthetic snowfall merged).  The synthetic fixture never carries
        # label 32, so nothing in this test exercises the snow merge itself --
        # that lives in test_snowfall_dataset.py and the mode below.
        N_CLASSES = 3
        tp = np.zeros(N_CLASSES)
        fp = np.zeros(N_CLASSES)
        fn = np.zeros(N_CLASSES)
        n_ok = n_tot = 0
        for pred_xent, gt_xent in oracle_pairs:
            n_ok += int(np.count_nonzero(pred_xent == gt_xent))
            n_tot += len(gt_xent)
            for cls in range(1, N_CLASSES):
                p, g = pred_xent == cls, gt_xent == cls
                tp[cls] += np.count_nonzero(p & g)
                fp[cls] += np.count_nonzero(p & ~g)
                fn[cls] += np.count_nonzero(~p & g)
        # modules/ioueval.py computes tp/(tp+fp+fn + 1e-15), i.e. 0.0 for a
        # class absent from the scan -- NOT 1.0.  Using 1.0 here (as an earlier
        # version did) makes the expected mean IoU too high whenever a scan has
        # no positive-class point, which real nuScenes scans frequently do.
        jacc = []
        for cls in range(1, N_CLASSES):
            denom = tp[cls] + fp[cls] + fn[cls]
            jacc.append(float(tp[cls] / (denom + 1e-15)))
        expect = (n_ok / n_tot, float(np.mean(jacc)))
    return n_written, n_collisions, expect


def _overall(out):
    lines = out.splitlines()
    for i, line in enumerate(lines):
        if "copied straight for paper table" in line:
            csv = [float(x) for x in lines[i + 1].split(",")]
            return csv[-1], csv[-2]  # acc, mean IoU
    raise AssertionError("no paper table in:\n" + out[-500:])


def main():
    os.makedirs(_common.WORK, exist_ok=True)
    cfg_path = synth_cfg(split={"train": ["scene-0001", "scene-0002"],
                                "valid": ["scene-0003", "scene-0004"],
                                "test": []}, name="cfg_roundtrip.yaml")
    cfg = yaml.safe_load(open(cfg_path))

    for mode in ("oracle", "all_clean", "all_noise"):
        out_root = os.path.join(PREDS, "rt_" + mode)
        n, n_coll, expect = _write_via_infer_path(cfg, mode, out_root)
        proc = run_script("evaluate_iou.py",
                          ["-d", cfg["dataroot"], "-p", out_root,
                           "-s", "valid", "-dc", cfg_path])
        assert proc.returncode == 0, proc.stdout + proc.stderr
        acc, iou = _overall(proc.stdout)
        print("%-10s n=%d collisions=%d acc=%.4f meanIoU=%.4f"
              % (mode, n, n_coll, acc, iou))
        if mode == "oracle":
            exp_acc, exp_iou = expect
            print("           expected acc=%.4f meanIoU=%.4f (range-image ceiling)"
                  % (exp_acc, exp_iou))
            assert abs(acc - exp_acc) < 2e-3, (acc, exp_acc)
            assert abs(iou - exp_iou) < 5e-3, (iou, exp_iou)
            assert acc > 0.98, acc  # the projection must lose very little
        elif mode == "all_clean":
            # clean IoU = 0.95 (the clean point fraction), noise IoU = 0.0
            # (class absent -> tp+fp+fn = 0 -> 0.0 like ioueval.py).
            # mean((0.95, 0.0)) = 0.475 over the 3-wide head's two
            # non-ignored classes.
            assert abs(acc - 0.95) < 1e-3, acc
            assert abs(iou - 0.95 / 2.0) < 1e-3, iou
        elif mode == "all_noise":
            assert acc < 0.1, acc

    print("\nINFER ROUND TRIP OK")


if __name__ == "__main__":
    main()
