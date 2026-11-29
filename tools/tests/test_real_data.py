"""Run the pipeline against the REAL nuScenes-lidarseg download.

Every other test in this directory runs on a synthetic fixture.  That was not
enough: the first version of `Layout` reconstructed paths from the sample token
(`samples/LIDAR_TOP/<token>.pcd.bin`, `lidarseg/<version>/<scene>/<token>...`),
which is what the fixture happened to look like -- and on real nuScenes, where
scans are named `<log>__LIDAR_TOP__<timestamp>` and lidarseg is flat, the whole
evaluation silently evaluated nothing.  This test exercises the REAL layout, so
that class of bug cannot come back unnoticed.

The dataset is large and lives on a removable drive, so the test SKIPS (exit 0)
when it is not present.  Point it at a copy with:

    FOURDENOISE_NUSCENES=/path/to/nuScenes python3 tools/tests/test_real_data.py

It also records two measured properties of the dataset that the project's
premise depends on, and asserts them so a future dataset swap is loud:
  * nuScenes-lidarseg contains NO snow scene (weather is a scene property and
    the snow bucket is unreachable on real data);
  * the lidarseg `noise` class (raw 0) is ~0.05% of points, i.e. it is the
    devkit's void/ignore label, NOT adverse-weather noise.
"""
import os
import sys

import numpy as np
import yaml

import _common
from _common import REPO, PREDS, run_script, synth_cfg

_common.chdir_semantic()

from common.dataset_paths import Layout, build_index, load_json


# Entries that are never a dataset root and routinely break a blind scan:
# `lost+found` is the ext4 lost-and-found directory and is mode 0700, so
# listing it raises PermissionError; dot-entries are config/state, not volumes.
SKIP_SCAN_ENTRIES = frozenset({"lost+found"})


def list_scan_entries(base):
    """Sorted candidate names under `base`, or [] when `base` cannot be read.

    Discovery used to call os.listdir() directly, so a single unreadable
    directory (e.g. /mnt/lost+found) aborted the whole scan with
    PermissionError before the real dataset root was ever considered.
    """
    try:
        names = sorted(os.listdir(base))
    except OSError:
        return []
    return [n for n in names
            if not n.startswith(".") and n not in SKIP_SCAN_ENTRIES]


def find_dataset():
    """Locate a nuScenes root that has v1.0-trainval metadata + some lidarseg."""
    cands = []
    env = os.environ.get("FOURDENOISE_NUSCENES")
    if env:
        cands.append(env)
    # Common locations, in case a download is already sitting somewhere
    # obvious.  FOURDENOISE_NUSCENES is the reliable way to point at it.
    for base in ("/run/media", "/media", "/mnt"):
        if not os.path.isdir(base):
            continue
        for user in list_scan_entries(base):
            user_dir = os.path.join(base, user)
            if not os.path.isdir(user_dir):
                continue
            for vol in list_scan_entries(user_dir):
                cands.append(os.path.join(user_dir, vol, "nuScenes"))
    cands.append(os.path.join(os.path.expanduser("~"), "data", "nuscenes"))
    for c in cands:
        if os.path.isfile(os.path.join(c, "v1.0-trainval", "sample_data.json")):
            return c
    return None


def main():
    root = find_dataset()
    if root is None:
        print("SKIP: no real nuScenes root found.")
        print("      set FOURDENOISE_NUSCENES=/path/to/nuScenes to run "
              "this test.")
        return 0
    print("dataset    :", root)
    os.makedirs(_common.WORK, exist_ok=True)

    # ---- 1. premise check: nuScenes-lidarseg has no snow scene ---------------
    ver = "v1.0-trainval"
    scenes = load_json(os.path.join(root, ver, "scene.json"))
    descs = [s.get("description", "").lower() for s in scenes]
    n_snow = sum(1 for d in descs if "snow" in d)
    n_rain = sum(1 for d in descs if "rain" in d or "wet" in d)
    n_fog = sum(1 for d in descs if "fog" in d)
    print("scenes     : %d  snow=%d rain/wet=%d fog=%d"
          % (len(scenes), n_snow, n_rain, n_fog))
    assert n_snow == 0, (
        "nuScenes-lidarseg scene descriptions unexpectedly contain snow "
        "(%d scenes); the whole 'snow-only reporting' premise assumed none"
        % n_snow)
    assert n_rain > 0, "no rain scenes; weather filtering would be untestable"

    # ---- 2. Layout must resolve REAL (extraction-limited) keyframes ----------
    cfg = yaml.safe_load(open(os.path.join(
        REPO, "config", "labels", "nuscenes-lidarseg.yaml")))
    cfg["dataroot"] = root

    # Extraction is partial, so pick scenes whose files are actually on disk.
    index = build_index(root, ver, [s["name"] for s in scenes], gt=True)
    on_disk = [name for name, entries in index.items()
               if entries and all(os.path.exists(e[2]) and os.path.exists(e[3])
                                  for e in entries)]
    print("extracted  : %d of %d scenes fully on disk"
          % (len(on_disk), len(index)))
    assert on_disk, ("no fully-extracted scene found under %s -- the download "
                     "is still in progress" % root)

    layout = Layout(root, cfg)
    bad = 0
    for scene in on_disk[:5]:
        scans = layout.scan_files(scene)
        labels = layout.label_files(scene)
        bad += sum(1 for p in scans + labels if not os.path.exists(p))
        assert len(scans) == len(labels) > 0, (scene, len(scans), len(labels))
    assert bad == 0, "%d resolved paths do not exist (Layout is broken again)" % bad
    sample_scan = layout.scan_files(on_disk[0])[0]
    stem = os.path.basename(sample_scan).replace(".pcd.bin", "")
    print("sample     : %s" % stem)
    assert "__LIDAR_TOP__" in stem, (
        "real nuScenes scan stems are '<log>__LIDAR_TOP__<timestamp>'; got %r. "
        "If this ever becomes the sample token, Layout path reconstruction "
        "would look correct for the wrong reason." % stem)

    # ---- 3. lidarseg `noise` (raw 0) is void/ignore, not weather noise ------
    # The distinction that matters is the TYPICAL fraction, not the mean: raw 0
    # is usually ~0.05 % of points but has a long tail -- measured over 800
    # lidarseg files, p50 0.052 %, p90 0.311 %, p99 1.80 %, p99.9 21.1 %,
    # max 21.9 %, with 7/800 files above 3 %.  A mean over a handful of scans
    # is therefore dominated by whether one tail sample was drawn (an earlier
    # version of this test asserted a mean over 20 scans and failed at 1.13 %).
    # A weather-noise class would be a large fraction of EVERY scan, so the
    # robust invariant is that the median is small and the vast majority of
    # scans stay small.
    scenes_on_disk = on_disk[:40]
    picked = [index[sc][i] for sc in scenes_on_disk
              for i in np.random.default_rng(0).choice(len(index[sc]), 5,
                                                       replace=False)]
    fracs, all_pts = [], 0
    for _ts, _tok, _sp, lp in picked:
        lab = np.fromfile(lp, dtype=np.uint8)
        fracs.append(float((lab == 0).mean()))
        all_pts += lab.size
    fracs = np.asarray(fracs) * 100.0
    median_noise = float(np.median(fracs))
    under_one = float((fracs < 1.0).mean()) * 100.0
    print("raw-0      : median %.3f%%, p99 %.3f%%, max %.3f%% over %d scans "
          "(%d points); %.1f%% of scans are under 1%%"
          % (median_noise, float(np.percentile(fracs, 99)), float(fracs.max()),
             len(fracs), all_pts, under_one))
    assert median_noise < 0.5, (
        "the MEDIAN raw-0 fraction is %.2f%%; a void/ignore label is a rounding "
        "error on a typical scan -- re-examine what this class means"
        % median_noise)
    assert under_one >= 90.0, (
        "only %.1f%% of scans keep raw 0 under 1%%; it is not acting like a "
        "sparse void label" % under_one)

    # ---- 4. end-to-end: DROR + evaluate_iou on one real scene ---------------
    run_scenes = on_disk[:2]
    cfg_path = synth_cfg(split={"train": [], "valid": run_scenes, "test": []},
                         dataroot=root, base="nuscenes-lidarseg.yaml",
                         name="cfg_real.yaml")
    real_cfg = yaml.safe_load(open(cfg_path))

    out_root = os.path.join(PREDS, "real_dror")
    proc = run_script("DROR_infer.py",
                      ["-d", root, "-dc", cfg_path, "-p", out_root,
                       "-s", "valid"], timeout=1800)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert "DROR positive class: raw 0" in proc.stdout, proc.stdout[-600:]
    assert "DROR negative class: raw 1" in proc.stdout, proc.stdout[-600:]

    n_pred = 0
    for scene in run_scenes:
        files = layout.prediction_files(out_root, scene)
        n_pred += len(files)
        assert len(files) == len(layout.scan_files(scene)), (scene, len(files))
    print("predictions: %d written" % n_pred)

    proc = run_script("evaluate_iou.py",
                      ["-d", root, "-dc", cfg_path, "-p", out_root,
                       "-s", "valid"], timeout=1800)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    # The regression this whole test exists for: the run must actually evaluate
    # the scans, not silently skip them ("nothing to evaluate" exits 0).
    assert "nothing to evaluate" not in proc.stdout, proc.stdout[-1500:]
    assert "no predictions matched" not in proc.stdout, proc.stdout[-1500:]
    acc, iou = _overall(proc.stdout)
    print("dror score : acc %.4f meanIoU %.4f" % (acc, iou))
    assert 0.0 <= acc <= 1.0 and 0.0 <= iou <= 1.0, (acc, iou)

    print("\nREAL DATA OK")


def _overall(out):
    lines = out.splitlines()
    for i, line in enumerate(lines):
        if "copied straight for paper table" in line:
            csv = [float(x) for x in lines[i + 1].split(",")]
            return csv[-1], csv[-2]
    raise AssertionError("no paper table in:\n" + out[-1500:])


if __name__ == "__main__":
    sys.exit(main())
