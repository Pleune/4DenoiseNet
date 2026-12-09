#!/usr/bin/env python3
"""Run the whole nuScenes migration test suite.

Usage
-----
  # with any python that has numpy + pyyaml (e.g. the repo's nix devshell):
  python3 tools/tests/run_all.py

  # a subset:
  python3 tools/tests/run_all.py encoding infer_roundtrip

  # tests needing extra deps are SKIPPED, not failed, unless you point the
  # runner at an interpreter that has them:
  FOURDENOISE_SIM_PYTHON=/path/to/python3 python3 tools/tests/run_all.py

Tests are independent; each prints its own assertions and ends with an "OK" line.
Everything is written under $FOURDENOISE_TESTDIR (default
/tmp/fourdenoise_nusc_tests) so a run never touches the repo's real configs or
your nuScenes download.
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
WORK = os.environ.get("FOURDENOISE_TESTDIR", "/tmp/fourdenoise_nusc_tests")
SYNTH = os.path.join(WORK, "synth")

# Each entry is (name, script, requirement).  `requirement` names an optional
# dependency group that the test needs on top of numpy/pyyaml; run_all finds an
# interpreter that has it and marks the test SKIP (not FAIL) when none does.
# The snow tests are split that way on purpose:
#   * snowfall_dataset builds sidecars BY HAND, so it needs nothing extra and
#     always runs -- it is the cheap guard on the read path;
#   * snowfall_sidecar runs the REAL simulator, which needs
#     scikit-learn/tqdm/matplotlib.
TESTS = [
    ("encoding", "test_encoding_contract.py", None),
    ("infer_roundtrip", "test_infer_roundtrip.py", None),
    ("train_wiring", "test_train_wiring.py", None),
    ("dror_regression", "test_dror_regression.py", None),
    ("dror_and_weather", "test_dror_and_weather.py", None),
    ("dror_semantics", "test_dror_semantics.py", None),
    ("static_guards", "test_static_guards.py", None),
    ("snowfall_dataset", "test_snowfall_dataset.py", None),
    # Evaluation against the synthetic snowfall ground truth; builds sidecars by
    # hand, so like snowfall_dataset it needs nothing beyond numpy/pyyaml.
    ("snowfall_eval", "test_snowfall_eval.py", None),
    # The ground-band test imports wet_ground.planes, which imports sklearn.
    ("snowfall_ground", "test_snowfall_ground.py", "simulator"),
    # Real simulator over a few real keyframes; self-skips without the download.
    ("snowfall_real_scene", "test_snowfall_real_scene.py", "simulator"),
    ("snowfall_sidecar", "test_snowfall_sidecar.py", "simulator"),
    # The run-config generator, the resume integrity check and the GPU entry
    # point -- the unattended/restartable path.  numpy + pyyaml only.
    ("run_configs", "test_run_configs.py", None),
    # The run-comparison tool.  It parses trainer logs with the stdlib only --
    # that is the whole point, so a comparison never needs the training
    # environment -- and its fixtures are synthetic log.txt files in a temp dir.
    ("compare_runs", "test_compare_runs.py", None),
    # The arithmetic behind the per-class Precision/Recall/F1 lines the trainer
    # and the checkpoint evaluator print.  Hand-computed tp/fp/fn counts, plus
    # the divide-by-zero guards; self-skips (still passing) without torch.
    ("ioueval_metrics", "test_ioueval_metrics.py", None),
    # The checkpoint-only evaluator.  Its checkpoint plumbing is checked on the
    # baseline interpreter (no torch), and the end-to-end pass -- real forward,
    # log.txt-format block, prediction dumps -- self-skips (still passing) when
    # no torch interpreter is found, like the radar test.
    ("eval_checkpoint", "test_eval_checkpoint.py", None),
    # Runs against the REAL download and SKIPS (exit 0) when it is absent; the
    # other tests all run on the synthetic fixture, which is what let the
    # path-reconstruction bug hide.  Override the location with
    # FOURDENOISE_NUSCENES=/path/to/nuScenes.
    ("real_data", "test_real_data.py", None),
    # Radar fusion.  Needs the simulator group because it builds the radar
    # fixture and runs tools/render_radar_overlay.py, which imports matplotlib;
    # the model forward pass additionally probes for a torch interpreter and
    # self-skips (still passing) when none is present.
    ("radar_pipeline", "test_radar_pipeline.py", "simulator"),
    # Which radar units a run reads.  The nuScenes parser now defaults to all
    # five units, and tools/make_run_configs.py must put that rig into every
    # generated radar run (the tracked arch config still lists RADAR_FRONT, and
    # an explicit key would otherwise override the parser default).  numpy +
    # pyyaml only; it reuses test_radar_pipeline's synthetic fixture.
    ("radar_channels", "test_nuscenes_radar_channels.py", None),
    # MAN TruckScenes support: the binary PCD loader, the nuScenes-style table
    # joins and the polar radar range-image renderer.  Synthetic fixtures only,
    # so it needs nothing beyond numpy.
    ("truckscenes_radar", "test_truckscenes_radar.py", None),
    # Lidar/radar registration: the radar image must land in the lidar's own
    # LaserScan pixel space.  Its real-data half skips like truckscenes_mini.
    ("truckscenes_registration", "test_truckscenes_registration.py", None),
    # The same stack against the REAL TruckScenes MINI split (the trainval
    # sensor archives are still downloading); SKIPS (exit 0) when the download
    # is absent.  Override the location with
    # TRUCKSCENES_ROOT=/path/to/man-truckscenes.
    ("truckscenes_mini", "test_truckscenes_real.py", None),
    # The TRAINING parser for MAN TruckScenes: sizes, determinism, the trainer's
    # split_batch contract, the 64x1920 stack, labels inside the xentropy range,
    # the radar channel block against the nuScenes one, `--radar-empty`,
    # `--radar-shuffle` and the dense end vector.  Real trainval data plus the
    # snowfall mirror, over a 3-scene pilot; SKIPS (exit 0) when either is
    # absent.  Override with TRUCKSCENES_ROOT / TRUCKSCENES_SNOWFALL.
    ("mann_parser", "test_mantruckscenes_parser.py", None),
    # Per-epoch checkpoints and `--resume`: the static plumbing (per-epoch
    # save, shared loader, train.py guard, pipeline passthrough) always runs,
    # and the tensor half -- save_checkpoint round-trip plus exact
    # model/optimizer/scheduler/info restore via load_resume_checkpoint --
    # self-skips (still passing) without a real torch.  CPU-only, tiny module.
    ("checkpoint_resume", "test_checkpoint_resume.py", None),
    # Mini-epoch mode: fixed-size train chunks as epochs (cyclic wrap), a
    # fixed validation subset, the log.txt chunk line, the data_cfg/run.json
    # keys and the pipeline passthrough.  The subsetting math is extracted
    # from trainer.py with ast and driven on a 25-item fake dataset, so it
    # needs neither torch nor any real dataset.
    ("mini_chunk", "test_mini_chunk.py", None),
    # The loaders mini-epoch mode builds on top of those parsers.  A DataLoader
    # has no `.shuffle` (the flag is folded into its sampler), so
    # `shuffle=base.shuffle` made the live mann mini run die on batch 1 with
    # `AttributeError: 'DataLoader' object has no attribute 'shuffle'`; both
    # `_mini_train_loader`/`_mini_valid_loader` now infer it from
    # `base.sampler`.  An AST half always runs; the torch halves build the chunk
    # loaders from a stub parser and then drive the REAL `Trainer.train()` for
    # one epoch (2 mini-batches + the fixed first-M validation) on CPU with a
    # bias-only tiny net -- no /mnt dataset, no GPU, no training run -- and
    # self-skip (still passing) without torch or cv2.
    ("mini_loader", "test_mini_loader.py", None),
    # The trainer's ITERATION path for MAN TruckScenes: `get_train_set()` /
    # `get_valid_set()` must return DataLoaders (nuScenes does), because
    # modules/trainer.py:367/:406 enumerate them.  Returning the Dataset made a
    # "batch" a single un-batched sample and KNN_conv died on batch 1
    # (`shape '[7, 1, 6, 1920]' is invalid for input of size 13440`).  A static
    # half always runs; the batched-batch half uses the real MINI metadata plus
    # the shared samples/ tree and SKIPS (exit 0) when either is absent.
    ("mann_trainer_path", "test_mantruckscenes_trainer_path.py", None),
    # Temporal adjacency: the 20 Hz LIDAR_TOP sweep pre-frames, the unchanged
    # keyframe pairing, the duplicate-pre-frame ablation and the flag plumbing.
    # Its own fixture carries sweep rows (the shared one does not); the real-data
    # half asserts the ~50 ms deltas against /mnt/nuScenes and SKIPS (exit 0)
    # when the download is absent.
    ("temporal_sweeps", "test_temporal_sweeps.py", None),
    # Radar fusion x temporal adjacency: the combination batch (7ch current,
    # radar-free sweep pre), the none ablation in radar mode, end-fusion +
    # sweep, byte-identical lidar channels, the config/pipeline plumbing and a
    # REAL CPU forward.  Its own fixture carries BOTH sweeps and radar; the
    # real-data half SKIPS (exit 0) when /mnt/nuScenes is absent.
    ("radar_temporal", "test_radar_temporal.py", None),
    # The radar ablation: `--radar-empty` builds a --radar run whose radar
    # channels are zero-filled.  Guards that the generated config is --radar's
    # (same constants, same architecture) plus two ablation keys, that the flag
    # is exclusive with both fusion flags in make_run_configs.py AND
    # pipeline.sh, that the parser emits raw-zero radar channels without ever
    # opening a radar archive, that the lidar channels match a real radar run
    # byte for byte, and a real-keyframe half that SKIPS (exit 0) when
    # /mnt/nuScenes is absent.
    ("radar_empty", "test_radar_empty.py", None),
    ("radar_shuffle", "test_radar_shuffle.py", None),
    # Sensor-calibrated range images: the HDL-32E ring column must drive the row
    # index instead of uniform angle binning.  Derived ladder, band math, the
    # untouched KITTI path, the dataset plumbing, and a REAL-download half that
    # SKIPS (exit 0) when /mnt/nuScenes is absent.
    ("nuscenes_calibrated_proj", "test_nuscenes_calibrated_proj.py", None),
    # KNN neighbourhood masking: invalid (-1) pixels must not steer neighbour
    # selection, and the block's output must be zero at invalid centers. Pure
    # torch on synthetic frames; SKIPS (exit 0) when torch is unavailable.
    ("knn_invalid_mask", "test_knn_invalid_mask.py", None),
    # Beam fill: each radar return spreads its velocity over its angular
    # footprint, gated on the lidar depth of the target cell so velocity does
    # not bleed onto a wall behind a car.  Pixel-loop reference, order
    # independence, azimuth wrap without elevation wrap, and the `with_depth`
    # gate channel of project_radar.  numpy only, no dataset.
    ("beam_fill", "test_beam_fill.py", None),
    # Pre-frame Doppler: the pre-frame's own radar registers by the PRE
    # keyframe's ego pose (displacement = pure ego motion), velocities rotate
    # but are never translated, and the wide stack is 10 channels with
    # radar_valid / velocity_prev / radar_valid_prev zero-filled under
    # radar_empty.  Synthetic returns + make_run_configs; torch checks skip
    # (exit 0) when no torch interpreter is found.
    ("radar_preframe_registration", "test_radar_preframe_registration.py", None),
    # Cross-modal augmentation parity: `__getitem__` draws DA/flip/jitter ONCE
    # and threads the same dict into `_augment_radar` via
    # `_stack_channels -> _radar_images -> _radar_merged_points`.  Upstream
    # 4DenoiseNet calls `_radar_images(scene, token)` with no `aug`, which puts
    # the radar echo off the object it came from (lidar/radar pixel agreement
    # drops to 0.257 under a mirror) while still training.  Reuses
    # test_radar_pipeline's synthetic fixture; numpy-only interpreter, no GPU,
    # no download, seconds.
    ("radar_aug_parity", "test_radar_aug_parity.py", None),
    # Occupancy-aware radar normalisation (`sensor.radar_norm`): hits are scaled
    # by the OCCUPIED-only moments and clipped, empty cells carry the clipped
    # (0 - mean)/std constant, occupancy comes from the merge mask so a return
    # with rcs exactly 0.0 is still a hit, `--radar-empty` writes that same
    # constant, and a config without radar_norm keeps the legacy full-image
    # raster byte for byte.  Synthetic returns on test_radar_pipeline's fixture;
    # numpy + pyyaml only, no GPU, no download.
    ("radar_norm_occupancy", "test_radar_norm_occupancy.py", None),
    # Elliptical dilation of the radar hit mask (`sensor.radar_dilate_az_px`):
    # (dx/az)^2 + (dy/row)^2 <= 1 wrapping in azimuth, every new cell filled with
    # the MEAN of the original hits inside its kernel. Motivated by the beam-fill
    # ablation, where a 5x3 patch was the best lidar/radar agreement (2.3 m @10 m
    # vs 5.8 m for point rasterisation). Dilation runs AFTER normalisation, so the
    # empty-cell constant is never touched and nothing is renormalised. Synthetic
    # planes cross-checked against a brute-force pixel loop, plus the real
    # `_radar_dilated` stack wiring; numpy only, no GPU, no download, seconds.
    ("radar_dilate", "test_radar_dilate.py", None),
    # 360 deg lidar merge (`files.lidar_merge`): the five non-reference TruckScenes
    # lidars ride into the range image through the radar join transform, closing
    # the blind sector behind the truck (measured: azimuth coverage 476 -> 720 of
    # 720 columns at a 720 probe, blind gap 240 -> 0, 19015 -> 251684 points).
    # Reference rows stay first so `points_to_drop` and the snowfall sidecar remain
    # reference-indexed, appended echoes are padded CLEAN_RAW_ID (TruckScenes ships
    # no labels for them), and `lidar_merge: false` is byte-identical to the old
    # path. REAL TruckScenes valid scenes on CPU; SKIPs (exit 0) without the
    # download (TRUCKSCENES_ROOT), like tools/tests/test_truckscenes_real.py.
    ("mann_lidar_merge", "test_mann_lidar_merge.py", None),
    # ego_comp test removed: real nuScenes .pcd.bin clouds are already globally
    # aligned (NN static align: raw median 0.042 m vs compensated 0.321 m, n=13),
    # so pose compensation is unnecessary and the orphaned test asserted the opposite.
    # The radar-VELOCITY plane: (3, H, W) shape/arity, offsets zero where invalid,
    # the away/toward row sign, the azimuth-seam wrap, both ego-compensation
    # conventions, the timestamp dt with its 0.5 s fallback, beam-filled cells
    # that never carry a smeared offset, parser arity on the synthetic fixture, and
    # the zero-gated identity/influence of `RadarMotionWarp` (real-torch half,
    # self-skipping without a torch interpreter).
    ("radar_motion", "test_radar_motion.py", None),
    # W2's noise prior: `RadarPresenceBias` pools the plane's valid channel into a
    # per-class logit offset.  Checks the zero-initialized 1x1 conv is the exact
    # identity at step 0 (so a warm start cannot shift the baseline's logits),
    # that a nonzero weight moves only where a beam measured something, that a
    # baseline `NN` has no `presence` attribute and an unchanged forward, that
    # `load_pretrained_compat` leaves the bias at its initialization when the
    # checkpoint predates the module, and that --radar-presence emits exactly
    # data_cfg.radar_motion / arch.radar_presence / arch.radar_motion (plus the
    # sensor plane the bias pools) while --radar-motion keeps the warp arm alone.
    # The torch halves run in a real interpreter and SKIP without one.
    ("radar_presence", "test_radar_presence.py", None),
    # The --seed flag's numpy line.  `np.seed` was removed in numpy 2, so a
    # seeded run died on `AttributeError: module 'numpy' has no attribute
    # 'seed'` before the first batch; global seeding lives on `numpy.random`.
    # Pins the API, the call site (ast, because train.py star-imports cv2), and
    # the extracted block's reproducibility -- no torch, no GPU, no dataset.
    ("seed_wiring", "test_seed_wiring.py", None),
    # Warm-start contract: the radar-empty checkpoint must load into the new
    # 4-channel model and reproduce the OLD model's logits exactly.  It rebuilds
    # the HEAD model class with `git show`, loads
    # logs/pipeline/2026-12-08-171726-empty360/.../FourDenoiseNet, and asserts
    # allclose(atol=1e-4) on a zero-radar-channel batch; SKIPS (exit 0) without
    # torch or without that checkpoint.
    ("warm_start_compat", "test_warm_start_compat.py", None),
]

# Interpreters to search for the optional groups, most specific first.  The
# current interpreter is tried first, so an environment that has everything
# needs no configuration at all; otherwise set FOURDENOISE_SIM_PYTHON.
REQUIREMENT_PYTHONS = {
    "simulator": [
        os.environ.get("FOURDENOISE_SIM_PYTHON"),
    ],
    # NOTE: snowfall_real_scene also needs the download itself and self-skips
    # without it, so listing it here only means "needs the simulator deps".
}

_REQUIREMENT_MODULES = {
    "simulator": ("numpy", "sklearn", "tqdm", "matplotlib"),
}


def make_fixture():
    script = os.path.join(REPO, "tools", "make_synthetic_nuscenes.py")
    # scene index 0 gets the SYNTHETIC-ONLY snow description so the snow code
    # path stays reachable in tests: real nuScenes-lidarseg has zero snow scenes
    # (0 of 850 scene.json descriptions mention snow).  Everything else uses
    # descriptions that actually occur (rain/clear traffic summaries).
    subprocess.run([sys.executable, script,
                    "--out", SYNTH, "--version", "v1.0-mini",
                    "--scenes", "4", "--frames", "3", "--points", "5000",
                    "--synthetic-snow-scene", "0"],
                   check=True, capture_output=True, text=True)


def _interpreter_for(requirement):
    """An interpreter that satisfies `requirement`, or None.

    Returns the current interpreter when it already qualifies, so the common
    case does not spawn a probe subprocess.
    """
    if requirement is None:
        return sys.executable
    modules = _REQUIREMENT_MODULES.get(requirement, ())
    probe = "import " + ", ".join(modules)
    candidates = [sys.executable] + [p for p in REQUIREMENT_PYTHONS.get(requirement, [])
                                     if p]
    for interpreter in candidates:
        if not os.path.exists(interpreter):
            continue
        try:
            proc = subprocess.run([interpreter, "-c", probe],
                                  capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.SubprocessError):
            continue
        if proc.returncode == 0:
            return interpreter
    return None


def _require_deps():
    """Fail early with a useful message: the repo's bare shell has no python3
    at all, and a python without numpy/pyyaml cannot run these tests."""
    missing = []
    for mod in ("numpy", "yaml"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        print("Missing dependency: %s" % ", ".join(missing))
        print("Run this with a python that has them (e.g. inside the nix devshell):")
        print("  python3 tools/tests/run_all.py")
        return False
    return True


def main(argv):
    if not _require_deps():
        return 2
    names = [t[0] for t in TESTS]
    wanted = argv or names
    unknown = [w for w in wanted if w not in names]
    if unknown:
        print("unknown test(s): %s" % ", ".join(unknown))
        print("available: %s" % ", ".join(names))
        return 2

    print("work dir   :", WORK)
    print("interpreter:", sys.executable)
    make_fixture()

    results = []
    for name, script, requirement in TESTS:
        if name not in wanted:
            continue
        path = os.path.join(HERE, script)
        interpreter = _interpreter_for(requirement)
        if interpreter is None:
            print("\n" + "=" * 72)
            print("%-18s SKIP  (needs %s: %s)"
                  % (name, requirement,
                     ", ".join(_REQUIREMENT_MODULES.get(requirement, ()))))
            print("=" * 72)
            results.append((name, None, 0.0))
            continue
        t0 = time.time()
        proc = subprocess.run([interpreter, path], cwd=HERE,
                              capture_output=True, text=True)
        dt = time.time() - t0
        ok = proc.returncode == 0
        results.append((name, ok, dt))
        print("\n" + "=" * 72)
        print("%-18s %s  (%.1fs)" % (name, "PASS" if ok else "FAIL", dt))
        print("=" * 72)
        out = (proc.stdout or "") + (proc.stderr or "")
        # keep the tail: the assertions and the summary live at the end
        print("\n".join(out.strip().splitlines()[-25:]))

    print("\n" + "=" * 72)
    print("SUMMARY")
    print("=" * 72)
    for name, ok, dt in results:
        print("  %-18s %-4s %6.1fs"
              % (name, "SKIP" if ok is None else ("PASS" if ok else "FAIL"), dt))
    failed = [n for n, ok, _ in results if ok is False]
    skipped = [n for n, ok, _ in results if ok is None]
    ran = len(results) - len(skipped)
    print("\n%d/%d passed%s" % (ran - len(failed), ran,
                                ("  (%d skipped)" % len(skipped)) if skipped else ""))
    for name in skipped:
        print("  SKIPPED: %s -- set FOURDENOISE_SIM_PYTHON to an interpreter with "
              "the simulator deps to run it" % name)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
