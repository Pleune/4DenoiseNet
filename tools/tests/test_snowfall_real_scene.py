#!/usr/bin/env python3
"""Check the snowfall converter against one whole real nuScenes scene.

Why this exists: the sidecar/dataset unit tests all run on synthetic scans, and
that is exactly how the ground-plane band bug hid -- a synthetic scan has a
clean flat ground plane, while real keyframes routinely have almost no ground
candidates.  This script runs the REAL simulator over every keyframe of one
scene and reports, per keyframe, whether augment() succeeded and what the
simulator labelled.  It is the cheap regression guard for the converter.

Needs the simulator's dependencies (scikit-learn/tqdm/matplotlib), i.e.
/nix/store/5197j874csn08av01rp2khfp81jyxgch-python3-3.12.14-env/bin/python3 or an
equivalent; and the real nuScenes download (override with FOURDENOISE_NUSCENES).

Usage:
    python3 tools/tests/test_snowfall_real_scene.py                # 8 keyframes
    python3 tools/tests/test_snowfall_real_scene.py --all          # whole scene
    python3 tools/tests/test_snowfall_real_scene.py scene-0010 --limit 3

Each keyframe costs ~15 s single-process, so the default is a short smoke run
and --all is for a deliberate full check.
"""

import json
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "third_party", "LiDAR_snow_sim"))
sys.path.insert(0, os.path.join(REPO, "third_party"))
sys.path.insert(0, os.path.join(REPO, "tools"))

DEFAULT_ROOT = "/run/media/mitch/27e83304-4ef3-4872-8c47-bab789fc814c/nuScenes"
VERSION = "v1.0-trainval"
CACHE = os.path.join(REPO, "tools", ".cache", "snowfall_particles")


def load_index(root):
    def load(name):
        with open(os.path.join(root, VERSION, name)) as handle:
            return json.load(handle)

    scenes = load("scene.json")
    samples = load("sample.json")
    sample_data = load("sample_data.json")
    name_of_scene = {s["token"]: s["name"] for s in scenes}
    scene_of_sample = {s["token"]: s["scene_token"] for s in samples}
    timestamp = {s["token"]: s["timestamp"] for s in samples}
    per_scene = {}
    for entry in sample_data:
        if not entry["is_key_frame"]:
            continue
        if not entry["filename"].startswith("samples/LIDAR_TOP/"):
            continue
        scene_token = scene_of_sample.get(entry["sample_token"])
        if scene_token is None:
            continue
        per_scene.setdefault(name_of_scene[scene_token], []).append(
            (timestamp.get(entry["sample_token"], 0), entry["sample_token"],
             os.path.join(root, entry["filename"])))
    for key in per_scene:
        per_scene[key].sort()
    return per_scene


def main(argv):
    argv = list(argv)
    limit = 8
    if "--all" in argv:
        argv.remove("--all")
        limit = None
    if "--limit" in argv:
        index = argv.index("--limit")
        limit = int(argv[index + 1])
        del argv[index:index + 2]
    scene = argv[1] if len(argv) > 1 else "scene-0002"
    root = os.environ.get("FOURDENOISE_NUSCENES", DEFAULT_ROOT)
    if not os.path.isfile(os.path.join(root, VERSION, "scene.json")):
        print("SKIP: no nuScenes at %s (set FOURDENOISE_NUSCENES)" % root)
        return 0

    import snowfall.simulation as sim
    import snowfall_particles as parts
    from snowfall_sidecar import match_indices

    sim.set_sensor_calibration(sensor_yaml=os.path.join(
        REPO, "config", "snowfall", "sensor_calib_hdl32.yaml"))

    per_scene = load_index(root)
    if scene not in per_scene:
        print("no such scene: %s (try %s)" % (scene, ", ".join(sorted(per_scene)[:3])))
        return 1
    rows = [r for r in per_scene[scene] if os.path.isfile(r[2])]
    on_disk = len(rows)
    if limit is not None:
        # spread the sample over the scene rather than taking the first N, so a
        # cloudless start does not hide a later failure
        step = max(1, len(rows) // limit)
        rows = rows[::step][:limit]
    print("scene %s: %d keyframes on disk, checking %d" % (scene, on_disk, len(rows)))
    if not rows:
        print("SKIP: no scans extracted for %s" % scene)
        return 0

    combos = parts.ensure_all(cache_dir=CACHE, verbose=False)
    rng = np.random.default_rng(0)
    failures = []
    label_totals = np.zeros(3, dtype=np.int64)
    kept_ratio = []
    t0 = time.time()
    for index, (_, token, path) in enumerate(rows):
        scan = np.fromfile(path, dtype=np.float32).reshape(-1, 5)
        order = np.argsort(scan[:, 4], kind="stable")
        ordered = scan[order]
        combo = combos[int(rng.integers(len(combos)))]
        random.seed(int(rng.integers(2 ** 31)))
        try:
            _, augmented = sim.augment(
                ordered.copy(), combo["prefix"], float(np.degrees(3e-3)),
                shuffle=True, show_progressbar=False, only_camera_fov=False,
                root_path=combo["root_path"])
            match_indices(ordered, augmented)      # same subsequence check the writer uses
        except Exception as error:                  # noqa: BLE001 - report, do not mask
            failures.append((index, token, "%s: %s" % (type(error).__name__, error)))
            print("  %2d %s FAILED %s: %s" % (index, token[:8], type(error).__name__, error))
            continue
        labels = np.bincount(augmented[:, 4].astype(np.int64), minlength=3)
        label_totals += labels
        kept_ratio.append(len(augmented) / float(len(ordered)))
        print("  %2d %s %d->%d snow=%d/%d (%.1f%%)"
              % (index, token[:8], len(ordered), len(augmented),
                 labels[1] + labels[2], len(augmented),
                 100.0 * (labels[1] + labels[2]) / max(len(augmented), 1)))

    elapsed = time.time() - t0
    print("\n%d/%d keyframes converted  (%.1f s total, %.2f s/scan)"
          % (len(rows) - len(failures), len(rows), elapsed, elapsed / max(len(rows), 1)))
    print("simulator labels: unaffected=%d attenuated=%d replaced=%d"
          % tuple(label_totals))
    if kept_ratio:
        print("points kept: median %.3f  min %.3f  max %.3f"
              % (float(np.median(kept_ratio)), min(kept_ratio), max(kept_ratio)))
    assert not failures, "%d keyframe(s) failed, e.g. %r" % (len(failures), failures[0])
    # the simulator must actually have done something on most scans
    assert label_totals[1] + label_totals[2] > 0, "simulator labelled nothing"
    print("\nSNOWFALL REAL SCENE OK (%s)" % scene)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
