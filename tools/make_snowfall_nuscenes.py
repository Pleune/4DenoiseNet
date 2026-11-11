#!/usr/bin/env python3
"""Augment nuScenes LiDAR keyframes with simulated snowfall.

This is the Phase 6-9 tool: it takes real nuScenes keyframes and resolves a
modelled snowfall against them with the vendored
``SysCV/LiDAR_snow_sim`` simulator (see ``third_party/README.md``), writing a
per-scan sidecar that records *what the simulator changed* rather than a full
second copy of the cloud (see ``tools/snowfall_sidecar.py``).

Why a sidecar
-------------
Measured on this machine, one 34 720-point keyframe takes ~11.6 s to augment.
For the 34149 trainval keyframes that is ~110 h single-threaded (~7-9 h on 16
processes), which rules out doing it inside the training loop, and a full float32
copy would be another ~26 GB.  A sidecar of the *difference* is ~12.7 % of a
full copy and reconstructs the augmented cloud bit-exactly, so the cost is paid
once offline and the training path does not change at all.

Two files are written per processed keyframe, next to the original in the
``--out-root`` mirror of the dataset:

* ``<prefix>.snow.npz``      -- the sidecar (see tools/snowfall_sidecar.py)
* ``<prefix>.snow.labels.bin`` -- the lidarseg labels of the AUGMENTED cloud

The labels matter because the simulator drops points and therefore *changes the
length of the cloud*, so the label file of the original scan no longer lines up
with it.  Rather than invent a new container, the augmented labels are written
in plain nuScenes lidarseg format (uint8, one class id per point) with the snow
label substituted for the points the simulator replaced -- so the existing
``open_label`` path reads them unchanged.  The file is a full uint8 per point
(~30 KB, the same size as the original ``_lidarseg.bin``), which is cheap next to
the cloud.

Label space
-----------
The repo's frozen space is 3-wide (raw 0 = noise/positive, raw 1..31 = clean,
raw 255 = unlabelled/ignored).  This tool adds a fourth: **raw 32 = synthetic
snow**, with ``learning_map``/``learning_map_inv`` extended in step (see
``config/labels/nuscenes-lidarseg.yaml``).  Which simulator outcome maps to which
label is deliberate:

===============  =========================================================
simulator        label
===============  =========================================================
``channel == 1``  raw 32 (synthetic snow) -- attenuated points ARE the snow
``channel == 2``  raw 32 (synthetic snow) -- the point became a snowflake
``channel == 0``  the point's ORIGINAL nuScenes label
===============  =========================================================

Attenuation is the physical signature of snowfall (the snowflake shadows the
hard target behind it), so attenuated points are the class we want the network
to find.  Replaced points are even more obviously snow.  Unaffected points keep
whatever nuScenes said they were, which preserves the real void/ignore label
(raw 0) separately from synthetic snow -- the reason for a dedicated id in the
first place.
"""

import argparse
import json
import multiprocessing
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SENSOR_YAML = os.path.join(REPO, "config", "snowfall", "sensor_calib_hdl32.yaml")

# raw lidarseg class id used for simulated snow (see the data config)
SNOW_RAW_ID = 32

# simulator channel -> label semantics, see module docstring
ATTENUATED = 1
REPLACED = 2


def _setup_simulator():
    """Import the vendored simulator and point it at the HDL-32E calibration."""
    for path in (os.path.join(REPO, "third_party", "LiDAR_snow_sim"),
                 os.path.join(REPO, "third_party")):
        if path not in sys.path:
            sys.path.insert(0, path)
    import snowfall.simulation as sim
    sim.set_sensor_calibration(sensor_yaml=SENSOR_YAML)
    return sim


def read_keyframe(scan_path, label_path=None):
    """Load a nuScenes keyframe and, if given, its lidarseg labels."""
    raw = np.fromfile(scan_path, dtype=np.float32)
    if raw.size % 5 != 0:
        raise ValueError(f"{scan_path}: {raw.size} floats is not a multiple of 5")
    scan = raw.reshape(-1, 5)
    labels = None
    if label_path is not None:
        labels = np.fromfile(label_path, dtype=np.uint8)
        if labels.size != scan.shape[0]:
            raise ValueError(
                f"{label_path}: {labels.size} labels for {scan.shape[0]} points")
    return scan, labels


def augment_keyframe(scan, labels, combos, rng, sim=None, beam_divergence=None,
                     noise_floor=0.7):
    """Run the simulator on one keyframe.

    :param scan:   (N, 5) float32 ``(x, y, z, intensity, ring)``.
    :param labels: (N,) uint8 lidarseg labels, or None.
    :param combos: the cached particle sets (see tools/snowfall_particles.py).
    :param rng:    ``np.random.Generator`` used to pick the snowfall intensity.
    :return:       dict with ``scan`` (the ring-ordered copy handed to the
                   simulator), ``augmented`` and ``labels`` in FILE order, and
                   ``index`` giving each output point's row in the FILE-order
                   scan (strictly increasing, so it is a genuine subsequence).
    """
    sim = sim or _setup_simulator()
    if beam_divergence is None:
        # 3 mrad is upstream's value in precompute.py: float(np.degrees(3e-3)).
        beam_divergence = float(np.degrees(3e-3))

    # augment() indexes the channel column, so the scan must be ordered by ring
    # and must still CARRY the ring (our training pipeline drops it via
    # scan_use_channels=4, but the converter reads the file directly).
    order = np.argsort(scan[:, 4], kind="stable")
    ordered = scan[order]

    combo = combos[int(rng.integers(len(combos)))]
    # freeze the channel -> disk permutation so runs are reproducible; upsteam
    # shuffles with the global `random` module, which the caller must seed.
    import random
    random.seed(int(rng.integers(2 ** 31)))

    stats, augmented = sim.augment(
        pc=ordered.copy(),
        particle_file_prefix=combo["prefix"],
        beam_divergence=beam_divergence,
        shuffle=True,
        show_progressbar=False,
        only_camera_fov=False,      # nuScenes LIDAR_TOP is 360 deg, not camera-FOV
        noise_floor=noise_floor,
        root_path=combo["root_path"],
    )

    # The simulator rewrites the channel column with its own 0/1/2 label, which
    # is exactly the annotation we need.  NOTE it also DROPS points, so the
    # output is a SUBSEQUENCE of `ordered` and every per-point array has to be
    # selected through the same map.  These come from snowfall_sidecar rather
    # than being re-derived here, so the cloud, the labels and the sidecar
    # cannot drift apart.
    sys.path.insert(0, os.path.join(REPO, "tools"))
    from snowfall_sidecar import to_file_order
    # Translate the simulator's ring-ordered subsequence into indices into the
    # scan AS STORED ON DISK, which is the array a training reader has.  Writing
    # the raw walk was a real bug: readers applied ring-order indices to the
    # file-order array, so only ~0.3% of replaced rows lined up (the reader's
    # parallel-ray pair check is what caught it).  See to_file_order.
    augmented, file_index, _ = to_file_order(ordered, order, augmented)

    out_labels = None
    if labels is not None:
        out_labels = labels[file_index].copy()
        snow = np.isin(augmented[:, 4], (ATTENUATED, REPLACED))
        out_labels[snow] = SNOW_RAW_ID

    return {"scan": ordered, "augmented": augmented, "index": file_index,
            "labels": out_labels, "combo": combo, "stats": stats}


def iter_keyframes(root, version, scene_names=None, limit=None, lidar_channel="LIDAR_TOP"):
    """Yield ``(scene_name, sample_token, scan_path, label_path)`` tuples.

    Paths come from the metadata tables, never from string formatting: real
    nuScenes names scans after a log+timestamp rather than after the token, and
    keeps lidarseg files FLAT under ``lidarseg/<version>/``.  Reconstructing the
    names instead is the bug that made ``evaluate_iou.py`` a silent no-op on real
    data (see TODO.md).

    The channel filter matters: ``sample_data.json`` holds one record per
    (sample, channel), and every channel's record has ``is_key_frame`` set.  Only
    ``samples/<lidar_channel>/`` records are LiDAR and only those have lidarseg
    labels -- without the filter the first keyframes picked up are cameras, which
    is how an earlier version reported "no lidarseg label" for everything.
    """
    def load(name):
        with open(os.path.join(root, version, name)) as handle:
            return json.load(handle)

    scenes = load("scene.json")
    samples = load("sample.json")
    sample_data = load("sample_data.json")
    lidarseg = load("lidarseg.json")

    name_of_scene = {s["token"]: s["name"] for s in scenes}
    scene_of_sample = {s["token"]: s["scene_token"] for s in samples}
    # `timestamp` lives on the SAMPLE, not on the sample_data record: real
    # nuScenes sample_data.json has no timestamp field at all.
    timestamp_of_sample = {s["token"]: s["timestamp"] for s in samples}
    label_of_sample_data = {l["sample_data_token"]: l["filename"] for l in lidarseg}

    # keyframes per scene, in timestamp order (the order the simulator's
    # `prev` frame pairing uses)
    per_scene = {}
    for entry in sample_data:
        if not entry["is_key_frame"]:
            continue
        if not entry["filename"].startswith(f"samples/{lidar_channel}/"):
            # excludes sweeps/ (not annotated, not keyframes) and every camera
            # and radar channel (annotated for nothing we need)
            continue
        sample_token = entry["sample_token"]
        scene_token = scene_of_sample.get(sample_token)
        if scene_token is None:
            continue
        if scene_names is not None and name_of_scene.get(scene_token) not in scene_names:
            continue
        scan_path = os.path.join(root, entry["filename"])
        label_rel = label_of_sample_data.get(entry["token"])
        label_path = os.path.join(root, label_rel) if label_rel else None
        if label_path is not None and not os.path.isfile(label_path):
            label_path = None      # label exists in the table but not on disk yet
        per_scene.setdefault(scene_token, []).append(
            (timestamp_of_sample.get(sample_token, 0),
             name_of_scene[scene_token], sample_token, scan_path, label_path))

    produced = 0
    for scene_token in sorted(per_scene, key=lambda t: name_of_scene[t]):
        for _, scene_name, sample_token, scan_path, label_path in sorted(per_scene[scene_token]):
            if not os.path.isfile(scan_path):
                continue      # not extracted yet (download still in progress)
            yield scene_name, sample_token, scan_path, label_path
            produced += 1
            if limit is not None and produced >= limit:
                return
    return


def output_paths(out_root, scene_name, sample_token):
    base = os.path.join(out_root, "snowfall", scene_name, sample_token)
    os.makedirs(os.path.dirname(base), exist_ok=True)
    return base + ".snow.npz", base + ".snow.labels.bin"


def process_one(args):
    """Worker entry point: augment one keyframe and write its sidecar.

    Never raises.  A 12-hour unattended pass must not lose 30 000 completed
    keyframes because one scan has unusual geometry, and a worker exception
    would abort multiprocessing.Pool.imap_unordered BEFORE the report is
    written at all -- so the previous "the converter records per-keyframe
    failures" claim was not true of anything.  The failure is now captured as
    an ``error`` field, the report still lands, and the driver can name the
    keyframes that need a re-run.
    """
    (scan_path, label_path, out_root, scene_name, sample_token,
     combos, seed, noise_floor, force) = args

    sidecar_path, labels_path = output_paths(out_root, scene_name, sample_token)
    if not force and os.path.isfile(sidecar_path) and os.path.isfile(labels_path):
        return {"sample_token": sample_token, "skipped": True}

    try:
        return _process_one_impl(scan_path, label_path, out_root, scene_name,
                                 sample_token, combos, seed, noise_floor,
                                 force, sidecar_path, labels_path)
    except Exception as error:  # noqa: BLE001 - see the docstring
        import traceback
        # A partial pair is worse than none: the reader requires BOTH files, so
        # leaving a half-written pair behind would look like a usable keyframe
        # on a later run (and --force is needed to overwrite it).
        for path in (sidecar_path, labels_path):
            try:
                if os.path.isfile(path):
                    os.remove(path)
            except OSError:
                pass
        return {
            "scene": scene_name,
            "sample_token": sample_token,
            "error": "%s: %s" % (type(error).__name__, error),
            "traceback": traceback.format_exc(limit=8),
            "skipped": False,
        }


def _process_one_impl(scan_path, label_path, out_root, scene_name, sample_token,
                      combos, seed, noise_floor, force, sidecar_path,
                      labels_path):
    """The real body of process_one; see it for why the wrapper exists."""
    sys.path.insert(0, os.path.join(REPO, "tools"))
    from snowfall_sidecar import write as write_sidecar

    # See simulation.py's vendored fix: the simulator's own thread pool is
    # slower than serial (numpy-bound, GIL) and multiplies thread count by
    # --jobs, which is what exhausts memory when several scans run at once.
    os.environ.setdefault("SNOWFALL_THREADS", "1")

    sim = _setup_simulator()
    scan, labels = read_keyframe(scan_path, label_path)
    import hashlib
    digest = hashlib.sha256(sample_token.encode()).digest()
    rng = np.random.default_rng(seed + int.from_bytes(digest[:8], "little"))

    result = augment_keyframe(scan, labels, combos, rng, sim=sim,
                              noise_floor=noise_floor)
    # `index` maps each augmented point to its row in the FILE-ORDER scan, which
    # is the array a training reader has (see augment_keyframe).
    write_sidecar(sidecar_path, scan, result["augmented"],
                  index=result["index"])
    if result["labels"] is not None:
        result["labels"].tofile(labels_path)

    label_counts = (np.bincount(result["labels"], minlength=SNOW_RAW_ID + 1)
                    if result["labels"] is not None else None)

    # Defence in depth against the audit's finding that a degenerate ground set
    # silently produced an UNAUGMENTED scan (the vendored fallback sets the
    # noise threshold to 0, so nothing is removed and nothing is replaced).
    # The sidecar is written per the lossless contract either way -- the caller
    # decides whether to keep it -- but the keyframe is flagged so it cannot
    # pass as a successful conversion.
    n_snow = int((result["augmented"][:, 4] != 0).sum())
    record = {
        "scene": scene_name,
        "sample_token": sample_token,
        "n_input": int(result["scan"].shape[0]),
        "n_output": int(result["augmented"].shape[0]),
        "snowfall_rate": result["combo"]["snowfall_rate"],
        "terminal_velocity": result["combo"]["terminal_velocity"],
        "bucket": result["combo"]["bucket"],
        "attenuated": int((result["augmented"][:, 4] == ATTENUATED).sum()),
        "replaced": int((result["augmented"][:, 4] == REPLACED).sum()),
        "snow_labels": int(label_counts[SNOW_RAW_ID]) if label_counts is not None else None,
        "skipped": False,
    }
    if n_snow == 0:
        record["error"] = ("no snow applied: the simulator returned an "
                           "unmodified cloud (degenerate ground set)")
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True,
                        help="nuScenes root (contains v1.0-trainval/)")
    parser.add_argument("--out-root", required=True,
                        help="directory to write the sidecars into")
    parser.add_argument("--version", default="v1.0-trainval")
    parser.add_argument("--scene", action="append", default=None,
                        help="restrict to this scene name; repeatable")
    parser.add_argument("--limit", type=int, default=None,
                        help="process at most N keyframes")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise-floor", type=float, default=0.7)
    parser.add_argument("--cache-dir", default=os.path.join(REPO, "tools", ".cache", "snowfall_particles"))
    parser.add_argument("--jobs", type=int, default=1,
                        help="parallel worker processes (the simulator holds the "
                             "GIL, so its own thread pool does not help)")
    parser.add_argument("--force", action="store_true", help="recompute existing sidecars")
    parser.add_argument("--report", default=None, help="write a JSON report here")
    args = parser.parse_args(argv)

    sys.path.insert(0, os.path.join(REPO, "tools"))
    import snowfall_particles

    print("particle sets:")
    combos = snowfall_particles.ensure_all(cache_dir=args.cache_dir, seed=args.seed)
    for combo in combos:
        print(f"  {combo['bucket']:8s} {combo['snowfall_rate']:>4.1f} mm/h "
              f"v={combo['terminal_velocity']:.1f} m/s -> {combo['prefix']}")

    jobs = []
    for scene_name, sample_token, scan_path, label_path in iter_keyframes(
            args.root, args.version, scene_names=args.scene, limit=args.limit):
        if label_path is None:
            print(f"  WARNING: no lidarseg label for {sample_token}; skipping")
            continue
        jobs.append((scan_path, label_path, args.out_root, scene_name, sample_token,
                     combos, args.seed, args.noise_floor, args.force))
    print(f"{len(jobs)} keyframe(s) to process (scene filter: {args.scene or 'all'})")
    if not jobs:
        print("nothing to do")
        return 1

    started = time.time()
    records = []
    if args.jobs > 1:
        with multiprocessing.Pool(args.jobs) as pool:
            for index, record in enumerate(pool.imap_unordered(process_one, jobs), 1):
                records.append(record)
                _progress(index, len(jobs), record, started)
    else:
        for index, job in enumerate(jobs, 1):
            record = process_one(job)
            records.append(record)
            _progress(index, len(jobs), record, started)

    elapsed = time.time() - started
    failed = [r for r in records if r.get("error")]
    done = [r for r in records if not r.get("skipped") and not r.get("error")]
    print(f"\nprocessed {len(done)} keyframe(s) in {elapsed / 60:.1f} min "
          f"({elapsed / max(len(records), 1):.1f} s/scan)")
    if failed:
        print(f"WARNING: {len(failed)} keyframe(s) FAILED and have no sidecar:")
        for record in failed[:20]:
            print(f"  {record.get('scene', '?')}/{record.get('sample_token', '?')[:8]}: "
                  f"{record.get('error')}")
        if len(failed) > 20:
            print(f"  ... and {len(failed) - 20} more (see the report)")
        print("  Those keyframes will train as PLAIN clean nuScenes data, not as "
              "snow.  Re-run with --force after fixing the cause to convert them.")

    if args.report:
        with open(args.report, "w") as handle:
            json.dump({"records": records, "elapsed_s": elapsed,
                       "failed": len(failed), "converted": len(done),
                       "config": vars(args)}, handle, indent=2, default=str)
        print(f"report: {args.report}")
    # A partial failure is reported, not fatal: the sidecars that DID convert
    # are valid, and refusing to exit 0 would make an unattended driver discard
    # an otherwise complete 12-hour pass.
    return 0 if not failed else 2


def _progress(index, total, record, started):
    if record.get("skipped"):
        print(f"  [{index}/{total}] {record['sample_token'][:8]} skipped (already present)")
        return
    if record.get("error"):
        print(f"  [{index}/{total}] {record.get('scene', '?')}/"
              f"{record['sample_token'][:8]} FAILED: {record['error']}")
        return
    elapsed = time.time() - started
    per_scan = elapsed / index
    remaining = per_scan * (total - index)
    print(f"  [{index}/{total}] {record['scene']}/{record['sample_token'][:8]} "
          f"{record['n_input']}->{record['n_output']} pts "
          f"snow={record['snow_labels']} ({record['bucket']} "
          f"{record['snowfall_rate']} mm/h) "
          f"[{per_scan:.1f}s/scan, ~{remaining / 60:.0f} min left]")


if __name__ == "__main__":
    raise SystemExit(main())
