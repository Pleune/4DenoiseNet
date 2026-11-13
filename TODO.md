# TODO — Migrate 4DenoiseNet from snowyKITTI → nuScenes-lidarseg

Status: **MIGRATED + SNOW PIPELINE RUNNING — code runs end to end on real
nuScenes-lidarseg with synthetic snowfall.**
Date: 2026-11-08 (plan) / 2026-11-09 (implementation + real-data validation)
      / 2026-11-12 (synthetic snowfall + merged 3-wide head)

> ### Current state of the task (2026-11-12)
>
> The 4-wide head above (snow kept as its own class) is **superseded**. The
> dataset still labels injected snowfall as raw **32** and real void as raw
> **0** — those stay separate on disk — but the **training** space MERGES both
> into one positive slot, so the head is **3-wide** (`0` ignored, `1` clean,
> `2` noise = void + synthetic snow) and the loss weights them together. A
> full-data run with the 4-wide head scored `noise 0.493` and `snow 0.542` as
> *separate* channels; the binary task does not want to choose between them.
> `learning_map_detail` in `config/labels/nuscenes-lidarseg.yaml` splits the
> positive class back into `noise (void)` and `snow (sim)` for evaluation, so
> `evaluate_iou.py` reports the combined metrics AND a per-source breakdown.
> See section 7 below for the decision record, and README.md → *Major
> decisions* for the summary.

> ## ⚠️ THE SHIPPED LABELS CANNOT SUPPLY THE SNOW TASK — SNOW IS SIMULATED
>
> Two assumptions baked into the original plan do not hold on the *shipped*
> nuScenes-lidarseg labels, both measured directly on the download (850 scenes,
> 13.9M labelled points):
>
> 1. **The shipped dataset contains no snow.** 0 of 850 scene descriptions
>    mention snow/snowy/winter/fog/storm; 165 mention rain/wet. So a snow-only
>    number cannot come from the scene descriptions alone (`--weather snow`
>    matches 0 scenes and is skipped).
> 2. **The lidarseg `noise` class is the devkit's void/ignore label, not
>    adverse-weather noise.** Raw 0 is 0.057% of points (median per scan 0.04%,
>    none above 0.26%), and those points sit mostly FAR from the sensor (33% of
>    them beyond 40 m vs 20% within 10 m) — the signature of unlabelled/void
>    returns, not of snow/rain scatter. It is also exactly the class the official
>    devkit evaluates as *ignored* (`lidarseg/evaluate.py`: "0 is the index of the
>    ignored class").
>
> **This is not a dead end, and it is not a reason to abandon nuScenes.** The
> original 4DenoiseNet paper solved the same problem the same way: SnowyKITTI's
> point-wise snow labels are *simulated*, not captured ("we present the first
> point-wise annotated adverse weather dataset, i.e. SnowyKITTI, based on this
> simulation model", arXiv:2209.07121). Snow is therefore **injected
> synthetically** onto real nuScenes geometry, and the injected points carry
> their own label — so the snow task does not depend on the void class at all.
> See **"Resolved: nuScenes + synthetic snowfall"** below for the chosen
> simulator and what integrating it still requires.
>
> What the measured facts *do* mean: do not report `--weather snow` numbers, and
> do not describe the lidarseg `noise` class as weather noise. `DROR_infer.py` on
> real data gives `Acc 0.902, IoU avg 0.451`, `IoU class 2 [noise] = 0.001` —
> that near-zero is the void class behaving as a void class.
>
> Everything else — layout, encoding contract, DROR, evaluation, sensor
> geometry, normalisation stats — is done and verified against the real files.

Approved decisions (from clarification rounds):

| Decision | Choice |
|---|---|
| Dataset | nuScenes-lidarseg (official) |
| Label source | nuScenes-lidarseg `noise` class |
| Task | Binary weather-noise (`noise`) vs clean |
| **Primary interest** | **Snow** (a subset of severe weather) |
| Weather scope | All severe weather in the split; **report snow-only views** by filtering scenes on `scene.json` weather |
| Temporal | Keyframes only (curr keyframe + previous keyframe in the same scene) |
| Sensor | H=32, W=1024, fov_up=+10.67, fov_down=-30.67 |
| Layout | **Native nuScenes** layout (no KITTI-style conversion tree) |
| Scripts | **Rename** to generic names (`snow_evaluate_iou.py`→`evaluate_iou.py`, `snow_visualize.py`→`visualize.py`) |
| This pass | Plan only |

Note on "snow": official lidarseg does **not** carry a literal `snow` class, and
(measured) its `noise` class is the devkit void/ignore label rather than weather.
The original plan therefore assumed snow could be recovered by evaluating the
subset of scenes whose description mentions snow — that assumption is dead, since
no shipped scene does. Snow now comes from **synthetic injection** (see the
resolved decision below); the `--weather` filter keeps its value as a *reporting*
split over real scene descriptions (rain is the usable bucket on this data).

---

## Goal

Swap the data layer + sensor config so that the existing 4DenoiseNet architecture
trains/infers/evaluates on nuScenes-lidarseg keyframes, predicting a binary
weather-`noise` vs `clean` per-point label on a 32×1024 spherical range image,
without changing the network topology (`NN` in `modules/FourDenoiseNet.py`).
Snow is the primary motivating weather; the `noise` class is its (broader) label
proxy and snow scenes are reported as a filtered subset.

---

## Background — what is coupled to snowyKITTI today

| Layer | snowyKITTI assumption | Where |
|---|---|---|
| Root layout | `<root>/sequences/<NN>/` | `networks/train/tasks/semantic/dataset/kitti/parser.py:82` |
| Scan dir | `snow_velodyne/*.bin` | `parser.py:144`; `snow_evaluate_iou.py:29`; `utils/snow_visualize.py:102`; `DROR_infer.py:94` |
| Label dir | `snow_labels/*.label` | `parser.py:145`; `snow_evaluate_iou.py:42`; `utils/snow_visualize.py:121` |
| Scan format | `float32` Nx4 `(x,y,z,remission)`, LE | `networks/train/common/laserscan.py:96-99` |
| Label format | `int32`; low 16 = sem, high 16 = inst | `laserscan.py:274-280` (`& 0xFFFF`, `>> 16`) |
| Classes | 3 raw → 3 xentropy (`non-snow`,`snow`,`unlabelled`) | `config/labels/snowy-kitti.yaml` |
| Sensor | HDL-64E, H=64 W=2048, fov_up=3, fov_down=-25, 5 ch `(range,xyz,remission)` | `networks/fourdenoisenet.yml:31-44` |
| Temporal | `curr` = index, `prev` = index-1 (dup at index 0) | `parser.py:237-262` |
| Flip aug | classes 12, 5, 8 hardcoded | `parser.py:44-70` (`my_collate`) |
| Invalid→class-1 | `unproj_argmax[...== -1] = 1` | `modules/user.py:150` |
| Sequence naming | `'{0:02d}'.format(int(seq))` | `infer.py:112-126`; `snow_evaluate_iou.py:27,40,53` |
| Parser dispatch | `dataset/<DATA["name"]>/parser.py` | `modules/trainer.py:88-89`; `modules/user.py:34` |
| Content weighting | `DATA["content"]` raw-id → ratio | `modules/trainer.py:110-121` |

Vestigial (unused) yml keys: `dataset.labels`, `dataset.scans`.

Architecture is data-agnostic: `NN(nclasses, ARCH)` (`FourDenoiseNet.py:194`), and
`nclasses = len(learning_map_inv)`. A binary+ignore target keeps `nclasses = 3`,
so the network head shape is unchanged.

---

## Target spec — nuScenes-lidarseg (VERIFY-marked facts)

Confident:
- Lidar: 32-beam HDL-32E "LIDAR_TOP", keyframes annotated at 2 Hz (20 Hz spin).
- Vertical FOV ≈ +10.67° … −30.67° (41.34° total).
- Coordinates: x forward, y left, z up — **same frame as KITTI velo**, no axis swap.
- Keyframe cloud ≈ 34k points.
- Split unit is a **scene name string** (e.g. `scene-0001`), not an int; official
  splits live in `v1.0-trainval` (700 train / 150 val) and `v1.0-test` (labels withheld).

To VERIFY once data lands (do not assume):
- `samples/LIDAR_TOP/<token>.pcd.bin` is N×5 `float32` `(x, y, z, intensity, ring)`.
  Confirm column count, endianness, and whether the devkit drops the ring column.
- `lidarseg/v1.0-trainval/<scene>/<token>_lidarseg.bin` is `uint8`, one label per
  point, aligned 1:1 (same order) with the keyframe cloud.
- The `noise` class is the weather-artifact class (believed **index 31**); exact
  index and the full 32-class table must be read from `nuscenes-devkit`
  (`LIDARSEG_LABELS_LIST`) / `lidarseg.json`.
- Whether the `noise` class is dense enough to learn (compute the ratio; snow was
  ~3% in the source work).
- Scene weather labels (rain) from `scene.json` descriptions, if we want per-weather
  reporting.

Label mapping (3 xentropy classes, mirrors `snowy-kitti.yaml`):

| xentropy | meaning | nuScenes source |
|---|---|---|
| 0 | unlabelled → **ignored in loss & IoU** | any explicitly-unlabelled source |
| 1 | clean (non-noise) | all classes except `noise` |
| 2 | noise (weather artifact) | `noise` class |

---

## Resolved decisions (carried from clarification)

- **Layout:** native nuScenes. The new `dataset/nuscenes/parser.py` owns file
  discovery; scan/label subpaths move into the yaml so `infer.py`, eval, DROR and the
  visualizer stop hardcoding `sequences/<seq>/snow_velodyne`.
- **Weather scope:** train on all severe weather in the split (not rain-only) — the
  `noise` class is the target. Add a **snow-only reporting view** by indexing scene
  weather from `scene.json` (see task 1.4).
- **Scripts:** rename to generic names (git history preserved via rename).
- **Prediction file naming:** keep `<token>.label` under a per-scene directory
  (keyframes have no dense 6-digit index).
- **`max_points`:** lower from 150000 → ~40000 (keyframes have ~34k points) to cut the
  padded `unproj_*` memory ~4×; final value measured in validation.
- **`common/visualization.py`:** **out of scope** — it uses `pykitti` and is
  camera/snow-specific. Left as-is (documented as KITTI-only) unless camera-projected
  visualisation is later requested.

---

## Tasks

### 1. Config + sensor (data-independent, can start now)
- [ ] Add `networks/train/tasks/semantic/config/labels/nuscenes-lidarseg.yaml`:
  `name: "nuscenes"`, labels/color_map/`content`/`learning_map`/`learning_map_inv`/
  `learning_ignore` for the 3-class binary table above, and a `split:` block of
  **scene-name strings** for train/val (test = official test split, labels withheld).
- [ ] Add `networks/fourdenoisenet.yml` sensor block → `HDL32`, `H=32`, `W=1024`,
  `fov_up=10.67`, `fov_down=-30.67`; recompute `img_means`/`img_stds` from the data
  (placeholder until measured); set `dataset.labels`/`dataset.scans` to `nuscenes`.
- [ ] (Optional) Add `networks/nuscenes.yml` arch copy so the snowyKITTI config stays
  reproducible side-by-side, and update `networks/train.sh` docs.
- [ ] **Weather index from `scene.json`** — map scene name → weather description
  (snow / rain / …) so snow-only and all-severe-weather metrics can be reported from
  one trained model. Store alongside the split config.

### 2. Loader layer
- [ ] `networks/train/common/laserscan.py`: make point width configurable
  (4 vs 5 columns; take `x,y,z,intensity`), make label dtype configurable
  (`uint8` single-label vs KITTI `int32` sem|inst), and stop the unconditional
  `& 0xFFFF` / `>> 16` split when in nuScenes mode.
- [ ] New `networks/train/tasks/semantic/dataset/nuscenes/parser.py`:
  - discover keyframe `*.pcd.bin` joined to `<token>_lidarseg.bin`;
  - group by scene, build the `index_mapping` over **keyframes within a scene**;
  - `prev` = previous keyframe **in the same scene** (dup self at scene start —
    mirrors `parser.py:250-251`);
  - 32×1024 projection with the new sensor params;
  - 32-class → binary mapping via `learning_map`;
  - keep the returned tuple **identical** to `SemanticKitti.__getitem__`
    (`parser.py:325-330`) so `trainer.py`/`user.py` need no signature changes.
- [ ] Update `my_collate` flip-augmentation (`parser.py:44-70`) to the new class
  indices (or gate it behind the config) — the hardcoded 12/5/8 are snow-specific.
- [ ] Decide `max_points` (see decision 4) and propagate to the yml.

### 3. Wiring: strings instead of int sequences
- [ ] `infer.py:112-126` — replace `'{0:02d}'.format(int(seq))` with the scene-name
  strings from the split config; same for output dir creation.
- [ ] `modules/user.py` — `path_seq`/`path_name` handling and the
  `unproj_argmax[...] = 1` invalid-point hack (`user.py:150`) stay semantically valid
  (1 = clean) but must be re-checked against the new mapping; prediction write dtype.
- [ ] `modules/trainer.py:88-121` — confirm parser dispatch (`name: nuscenes`) and the
  `content`-weighted loss (`epsilon_w`) with the nuScenes noise ratio.
- [ ] `DROR_infer.py` — path/glob/`H`,`W`,`fov`, label dtype for the keyframe layout.

### 4. Evaluation + visualisation
- [ ] `git mv` + generalise `snow_evaluate_iou.py` → `evaluate_iou.py`: string scene
  dirs, new scan/label subpaths, `uint8` label read, remap LUT built from the new yaml,
  keyframe file matching.
- [ ] Add **per-weather breakdown** to `evaluate_iou.py` (overall + snow-scene subset).
- [ ] `git mv` + genericise `utils/snow_visualize.py` → `utils/visualize.py`, plus
  `utils/laserscan.py` / `utils/laserscanvis.py`: path constants, scan discovery,
  label format, projection params.
- [ ] `common/visualization.py`: leave untouched; note KITTI-only in the README.

### 5. Validation (once data is downloaded)
- [x] Phase 0 smoke: print `points.shape`, dtype, value ranges of one keyframe and one
  lidarseg file; verify 1:1 alignment and the `noise` index.
- [x] Compute `img_means`/`img_stds`, class ratios → fill `content`, `max_points`.
- [x] Overfit 1 scene for a few epochs; check loss decrease and that a forward pass
  through `NN` runs at 32×1024 (watch the KNN block's `pre_search=7` receptive field —
  see risks).
- [x] Run infer + evaluate on val; confirm IoU/Acc are finite and per-class breakdown
  prints for `clean`/`noise`.
- [x] Update README (`Train`/`Infer`/`Evaluate`/`Visualize` commands) and `message.txt`.

**Nothing was done with real nuScenes data** — the download never finished, so the
5 boxes above were ticked against synthetic data only. They are re-stated, unticked
and requirement-real, in "Remaining before real training" below.

---

## Risks / notes

- **Receptive-field mismatch.** `KNNConvBlock` uses pixel-space kernels
  (`search=5`, `pre_search=7`, `FourDenoiseNet.py:16-18`). Vertical angular resolution
  changes from 0.44°/row (64 rows / 28°) to 1.29°/row (32 rows / 41.34°), so the same
  pixel kernel covers ~3× more elevation angle. Expect to re-tune kernel sizes.
- **Keyframe temporal gap.** "Previous keyframe" is ~0.5 s back and irregular, vs
  KITTI's adjacent 0.1 s scan. The motion-guiding signal is weaker; consider
  `keyframe curr + raw sweep prev` as a fallback (already offered earlier).
- **Class collapse across 32 classes** — `labels`/`content` keying must be done on raw
  ids (eval indexes `labels[class_inv_remap[i]]`, `snow_evaluate_iou.py:104`).
- **`noise` class sparsity** — if the ratio is tiny, the `content` weighting and IoU
  will be dominated by `clean`; may need heavy class weights.
- **nuscenes-devkit dependency** — avoid if possible by walking the layout + reading
  `lidarseg.json`; if we do need it, add it (and `pyquaternion`) to `flake.nix`.
- **Deprecated API** `R.random(...).as_dcm()` in `common/laserscan.py:157` will break
  on modern scipy — fix opportunistically.
- Web search was unavailable this session; all nuScenes facts above must be verified
  against the actual download before coding the loader (marked VERIFY).

---

## Remaining before real training

**The three config placeholders are now filled from measured real data** (see the
provenance in each config file):

1. ✅ **`content`** = `0.0010` / `0.9990` in `config/labels/nuscenes-lidarseg.yaml`
   (was the snowyKITTI paper's `0.03`/`0.97` — ~30× too high, which made
   `trainer.py`'s `1/(content + epsilon_w)` weights under-weight the positive class
   by ~30×).
2. ✅ **`max_points`** = `40000` in `networks/fourdenoisenet.yml`, measured over
   23751 extracted keyframes: 34304..34880 points (p99.9 34816). Re-check once the
   download is fully extracted.
3. ✅ **`img_means`/`img_stds`** in the same file, pooled over 150 keyframes
   (5.2M points): means `[9.81, 0.03, -0.19, -0.50, 18.46]`,
   stds `[12.87, 10.69, 11.99, 1.83, 22.32]` (channels are range, x, y, z,
   intensity in the parser's `proj_range` + `proj_xyz.permute(2,0,1)` +
   `proj_remission` order).

The real data is also confirmed present and the pipeline exercised on it:
`tools/tests/test_real_data.py` runs DROR + `evaluate_iou.py` on 2 fully-extracted
scenes and **fails** if the evaluation silently evaluates nothing (the exact
regression the token-based `Layout` caused). Add two scenes of real training:

4. smoke-test one real keyframe (`utils/visualize.py -s scene-0003 --predictions`),
5. a real 1-scene overfit,
6. infer + `evaluate_iou.py -s valid` — **with the caveat that the positive-class
   IoU will be ~0 because the label itself is near-empty (see the warning at the
   top of this file). Run `--weather rain` rather than `--weather snow`.**

### Resolved: nuScenes + synthetic snowfall (user decision)

The shipped labels cannot supply snow, so snow will be **injected synthetically** —
which is what the original 4DenoiseNet paper itself did: *"we present the first
point-wise annotated adverse weather dataset, i.e. SnowyKITTI, based on this
simulation model"* (arXiv:2209.07121). The injected points carry their own label,
so the snow task does not depend on the devkit's void class at all.

**Decision (user):** keep nuScenes as the base dataset, reuse an existing snowfall
simulator rather than writing one, and defer the label mapping for injected points
to implementation time.

Reuse candidate: [`SysCV/LiDAR_snow_sim`](https://github.com/SysCV/LiDAR_snow_sim)
(Hahner et al., CVPR 2022) — the model the original paper cites as its reference.

* Its main API is `augment(pc, particle_file_prefix, beam_divergence, ...)`, taking
  an **N-by-5 `(x, y, z, intensity, channel)`** array and returning
  `(stats, aug_pc)`. The channel column *is* the annotation: `1` = attenuated,
  `2` = replaced by a snowflake, `0` = unaffected. That is a per-point snow label.
* **Licence: CC BY-NC 4.0.** This repo is MIT (`LICENCE.md`). Both licences are
  kept side by side rather than merged: the vendored copy stays CC BY-NC 4.0 and
  must not be redistributed under MIT terms or used commercially.
* **It does not support nuScenes out of the box.** Reads its calibration from
  `lib/OpenPCDet/data/dense/calib_{hdl64,vlp32}.txt` and the CLI paths hardcode the
  SeeingThroughFog dataset; nuScenes only appears in its viewer. It needs an
  HDL-32E calibration (the per-laser `vert_correction`, `focal_distance`,
  `focal_slope`, `min_intensity`, `dist_correction*` set) plus a per-point ring/
  channel column — and note this repo keeps only 4 of the 5 scan columns, so `ring`
  (`.pcd.bin` column 5) currently has no path into the pipeline.
* It also needs precomputed snowflake particle disks (`tools/snowfall/sampling.py`,
  a long compute job writing to `~/Downloads/snowflakes`).

The OpenPCDet dependency is weaker than it first appears: `calibration_kitti` is
imported at module scope but **used only** inside `augment(..., only_camera_fov=True)`
(`simulation.py` ~line 533), where it clips the cloud to a forward-facing camera
FOV. nuScenes' LIDAR_TOP is 360°, so passing `only_camera_fov=False` makes the
whole 112 MB OpenPCDet tree unnecessary at runtime (the 4.5 KB numpy-only
`calibration_kitti.py` stays vendored so the import resolves).

So "reuse" is real but not free: expect a calibration adapter, a particle-precompute
run, a ring-column decision, and the label mapping. None of that is done yet.

**Import state (done):** the *code we need* is vendored via `git subtree`, not the
whole repositories. From `SysCV/LiDAR_snow_sim` (`af376b3`, full history, no
`--squash`) only the `tools/snowfall/*` and `tools/wet_ground/*` modules are kept,
eight files in total, placed under `third_party/LiDAR_snow_sim/` with the `tools/`
level dropped; from `MartinHahner/OpenPCDet` (`pcdet/utils` split at the revision
upstream pinned, `0b8c57e`, split tip `857f1be` with its full 32-commit ancestry)
only `calibration_kitti.py` and its empty `__init__.py` are kept, flattened to
`third_party/OpenPCDet/`. The other eight `pcdet/utils/*.py` modules and the
remaining four `lib/` submodules (`LiDAR_fog_sim`, `cadc_devkit`, `LISA`,
`pa_aug`) exist only for the PyQt viewer and upstream's SeeingThroughFog
workflow, so they were never imported — hence `git submodule status` is empty and
the tree contains no gitlinks. Verified: `import simulation` succeeds and
`calibration_kitti` resolves through the vendored `third_party/OpenPCDet`.
Details, licences and the exact import commands are in `third_party/README.md`.

The alternatives considered and rejected by that decision, kept for the record:
Boreas / CADC (real snow geometry but **no** point-wise snow labels — CADC's labels
are Scale-AI 3D boxes), self-supervised de-snowing (SLiDE-style), and training on
the devkit `noise` class as-is (it is the void/ignore class: 0.057% of points,
`IoU class 2 = 0.001` on real data).

---

## Phase 6–9: synthetic snowfall (**IMPLEMENTED**, see the status block below)

The migration below is finished. This section records the design; the status
block immediately after it says what is actually built and what remains.

### Status (as built)

| Step | State |
|---|---|
| 6b HDL-32E calibration | **DONE** — `tools/make_sensor_calib.py` writes `config/snowfall/sensor_calib_hdl32.yaml` + `calib_hdl32.txt` from the datasheet beam angles, cross-checked against real scans (agreement ≤ 0.26°). |
| 6c ring column | **DONE, differently than planned** — the ring is never carried into the model. The converter reads the `.pcd.bin` directly (5 columns) and the training parser reads the raw file at `scan_feature_dim` width only when a sidecar is applied. `scan_use_channels` stays 4. |
| 6d particle disks | **DONE** — `tools/snowfall_particles.py` caches the simulator's own five `(rate, velocity)` combos (93.6 MB, ~1 min), one **independent** disk per channel rather than upstream's one disk shuffled by an unseeded global `random`. |
| 7 label mapping | **DONE** — raw **32** = synthetic snow in the DATASET, merged into **xentropy 2** (the same positive slot as real lidarseg void, raw 0) in the TRAINING space. Head is 3-wide. The two sources stay separately measurable through the evaluation-only `learning_map_detail` block, which splits slot 2 back into `2` = real void and `3` = synthetic snow for `evaluate_iou.py`'s per-source breakdown. Superseded the earlier 4-wide design: a two-way split of the positive class makes the softmax choose between two flavours of the same answer. |
| 8 where | **DONE as a sidecar**, which is neither option originally listed: the converter stores only the *difference* `augment()` applied (index map + 0/1/2 annotation + uint8 intensity + coordinates for the points that moved), bit-exact at **12.7 %** of a float32 copy. |
| 9 validation | **DONE** — `tools/tests/test_snowfall_sidecar.py` (real simulator, bit-exact round trip), `tools/tests/test_snowfall_dataset.py` (hand-built sidecars; parser integration, and the merged LUT folds raw 32 into slot 2), `tools/tests/test_snowfall_ground.py` (the ground band, encoding the real-data measurements), `tools/tests/test_snowfall_real_scene.py` (whole real scene through the simulator) and `tools/tests/test_snowfall_eval.py` (evaluation against the synthetic GT + the per-source breakdown; fails loudly without `--snowfall-dir`). Suite is **14/14**, and the merge itself is mutation-tested (un-merging the LUT fails `static_guards`/`train_wiring`; collapsing the detail space or folding void into snow fails `snowfall_eval`). |
| 9b evaluation | **DONE** — `evaluate_iou.py --snowfall-dir <converter output root>` scores against the AUGMENTED labels, otherwise the plain lidarseg labels are used and synthetic snow contributes nothing (they contain no raw 32), so the flag is required whenever the predictions were made on augmented scans. Verified with an oracle set: 40/40 real keyframes of `scene-0001` score noise IoU 1.000. The report now prints the combined metrics as the primary result PLUS a per-source breakdown (real void vs synthetic snow vs clean) built from the detail space. |
| torch | **DONE** — training runs for real; the environment is the caller's business (the flake devshell provides an XPU torch build, a plain venv works for CPU). Tools take `--python`/`FOURDENOISE_PYTHON` and hardcode no interpreter. |

MEASURED COST, which is what ruled out on-the-fly augmentation: one 34 720-point
keyframe takes **11.6 s** to augment (single-threaded; the simulator's own
`ThreadPool` is *slower*, 15.4 s, because the work is numpy-bound and holds the
GIL). 34 149 keyframes ≈ 110 h serial ≈ 7–9 h on 16 processes. A full float32
copy would be ~26 GB, but the sidecar removes the need for it.

### Final config calibration (measured, no longer placeholders)

`content` is a MEASURED prior over the snowfall-augmented data, obtained with
`tools/compute_dataset_stats.py --snowfall-dir <out> --all-sidecars` across the
converted keyframes at the time of measurement (3573 files, growing):

    content {0: 0.000244, 1: 0.858788, 32: 0.140968, 255: 0.0}
    loss_w  [0.0, 1.1631, 803.9, 7.0438]

That supersedes the earlier placeholder of 0.10 for snow, which was ~30 % low
because it came from the pilot with the broken SeeingThroughFog ground band.
The key insight for interpreting `content`: it is keyed by a REPRESENTATIVE raw
id per xentropy class, and all clean raw ids 1..31 collapse to xentropy 1, so
the whole clean group is summed under entry `1` (reading raw 1 alone reports
0.0000 — raw 1 is `barrier`). `max_points: 40000` and the normalisation
constants are measured over real keyframes (see the comments in
`networks/fourdenoisenet.yml`).

### The unattended full run

`tools/pipeline.sh` converts then trains. It RESUMES by default — keyframes that
already have a usable sidecar pair are skipped (validated first, so a truncated
legacy pair is recomputed), so stopping and restarting never loses work. `--force`
deletes the output tree first (sidecars are only valid for the code that wrote
them), guarded so it will not delete anything that does not look like a snowfall
output tree. `tools/pipeline.sh --wait` waits for an in-flight converter, resumes
it if it died short of the count, and then trains — run it as
`setsid nohup bash tools/pipeline.sh --root <root> --wait &`; it logs to
`logs/pipeline/<stamp>.log`.

### Cost of the real run (measured, so it is not a surprise)

| stage | measured | full-split cost |
|---|---|---|
| converter | 1.7 s/scan, 12 jobs, ~18.6 GB RSS | ~13 h for 34149 keyframes |
| trainer | 0.85–0.9 s/step (contended), ~8 GB peak RSS | **~4.5–6.5 h per epoch** |
| full 10 epochs | | **~45–65 h** (train 28130 + valid 6019 keyframes) |

So the stack is correct end to end but a full 10-epoch run is a 2–3 day job on
this CPU box, not an overnight one. The converter is the long pole for the
first night; training continues after it. Shrink `max_epochs` (or train on a
scene subset) if a faster signal is wanted — the smoke test already reached
**snow IoU 0.459 after ONE epoch on 2 scenes**, so the pipeline demonstrably
learns the injected class.

Those figures are CPU-only (the development box had no GPU exposed), so training
ran on 16 cores. With a working XPU device the training rows shrink dramatically.

### Status of the real-data run (updated as it progresses)

- **Training loop PROVEN on real nuScenes + real sidecars with real torch.**
  A 2-epoch overfit on `scene-0001` → `scene-0003` (`batch_size: 1`,
  `workers: 0`, one batch at a time) ran to `Finished Training` and printed
  per-class IoU — `IoU class 1 [clean] = 0.838`, `IoU class 2 [noise] = 0.005`,
  `IoU class 3 [snow] = 0.435`, `mean 0.426`. Loss weights as designed:
  `tensor([0.0000, 1.1110, 526.3158, 9.9010])`. Run it with
  `networks/train.sh` or directly from `networks/train/tasks/semantic`
  (`train.py` must NOT be launched from the repo root — it does
  `from tasks.semantic.modules.trainer import *`).
- **Two real bugs were fixed to get there**, both found only by running on real
  data: (1) `tools/snowfall_sidecar.py` indexed the RING-SORTED scan while every
  reader applies the index to the on-disk interleaved scan (3 of 924 replaced
  points landed correctly) — fixed with `to_file_order()`; (2) `train.py`
  tested `FLAGS.pretrained == ""` although the flag defaults to `None`, so
  calling `train.py` directly (as the README documents) died on
  `unsupported operand type(s) for +: 'NoneType' and 'str'`.
- The full pass was stopped and restarted several times. **Stale sidecars from
  the buggy code must never be trained on**: `rm -rf snowfall` before each
  restart. Throughput is contention-limited — 10.5–19.1 s/scan for a single
  process, but with 12+ concurrent jobs the measured rate inflates to ~2 s/scan
  aggregate on 16 cores and the box runs out of RAM (0 GB free at 14 jobs).
- **The evaluation path is snowfall-aware and the BASELINE is comparable.**
  `evaluate_iou.py --snowfall-dir <out>` scores against the augmented labels
  (without it a snow-trained prediction is scored against CLEAN lidarseg labels
  and the snow class can only ever be 0), and `DROR_infer.py --snowfall-dir`
  now runs the baseline on the SAME augmented cloud. Measured on a 3-keyframe
  pilot that DROR beats a 1-epoch model on snow IoU **0.616 vs 0.364** — which
  is the expected outcome for one epoch and is exactly the comparison the flag
  exists to make possible. A real-torch-only crash surfaced while doing this:
  `differences < numpy_array` is undefined for real torch
  (`TypeError: '<' not supported between instances of 'Tensor' and
  'numpy.ndarray'`), which the numpy-backed test stub silently accepted.

### 6. Integration surface for the reused simulator

### 6. Integration surface for the reused simulator

| # | Task | Notes |
|---|---|---|
| 6a | ~~Decide *how* to depend on `SysCV/LiDAR_snow_sim`~~ **DONE** | Partial `git subtree` vendoring: `third_party/LiDAR_snow_sim/` (upstream `af376b3`, full history, **no squash**, `tools/` level dropped) holds just `snowfall/*` + `wet_ground/*`; `third_party/OpenPCDet/` holds the flattened `calibration_kitti.py` + `__init__.py` from the pinned `pcdet-utils` split (`857f1be`). Whole repos and the four unneeded `lib/` submodules were **not** vendored. Provenance + licences in `third_party/README.md`. **CC BY-NC 4.0 (non-commercial)** while this repo is MIT — kept side by side, not relicensed. |
| 6b | Build an **HDL-32E calibration** for the simulator | It expects the per-laser `vert_correction`, `focal_distance`, `focal_slope`, `min_intensity`, `dist_correction*` set (`calib_{hdl64,vlp32}.txt`). nuScenes ships extrinsics (`calibrated_sensor.json`, 850 LIDAR_TOP entries) and the 32 beam angles are recoverable from the data; write a `calib_hdl32.txt`. |
| 6c | Give the simulator a **ring/channel column** | Its input is `(x, y, z, intensity, channel)`. The parser currently keeps 4 of the 5 `.pcd.bin` columns and drops `ring`, so `ring` has no path into the pipeline today. Decide: carry `ring` through `LaserScan` injection-only, or reconstruct it from beam angle. The model still sees 4 channels. |
| 6d | Precompute the **snowflake particle disks** | `tools/snowfall/sampling.py` is a long multi-core job writing to `~/Downloads/snowflakes`. Pick the snowfall-rate bands (0–1 light / 1–2.5 moderate / >2.5 heavy mm/h) and terminal velocities; the choice defines the resulting snow density. |

### 7. Label mapping for injected points — **RESOLVED: both, merged in the head**

`augment()` already returns a per-point channel: `1` = attenuated, `2` = replaced by a snowflake, `0` = unaffected. The options considered were:

| Option | Effect |
|---|---|
| Map injected (`1`,`2`) onto the existing raw 0 `noise` slot | Zero config change; the 3-wide head is reused as-is. |
| Give injected points a dedicated raw id (e.g. 32) | Keeps real void separate from synthetic snow; touches `learning_map`/`color_map`/`content`. |
| Keep both and evaluate separately | Lets real-void IoU and synthetic-snow IoU be reported independently. |

**Decision (user, after seeing a full 4-wide run):** the DATASET takes option 2 (injected points carry raw 32, invariant on disk, so snow is never confused with void in the label files) while the TRAINING space takes option 1 (raw 32 and raw 0 both map to xentropy 2, one binary positive class). Option 3 is then satisfied on the evaluation side by `learning_map_detail`. Rationale for the head merge: the task is binary — "is this return a weather/range artefact or a real surface?" — so a 4-wide head asks the softmax to pick between two flavours of the same answer, which cost accuracy on both (measured: `noise 0.493`, `snow 0.542` as separate channels). The measured full-data merge prior is `0.141212` = `0.000244` void + `0.140968` snow, and `trainer.py` accumulates `content[x_cl] += freq` for exactly this case.

### 8. Where the augmentation happens

* **Offline precompute** (write an augmented copy) vs **on-the-fly in the parser**. Offline is deterministic and cheap at train time but costs another full copy of the scan data; on-the-fly needs a per-scene seed so a keyframe is reproducible.
* The model consumes the *current + previous* keyframe. Injecting each frame independently is the realistic choice (flakes drift between shots) — worth stating explicitly, since a shared injection would be a subtle data leak.
* `dataset.max_points: 40000` and `img_means`/`img_stds` were measured on **clean** clouds. Injection adds points and shifts the range/intensity distributions, so both must be recomputed on the augmented data.

### 9. Validation of the snow pipeline

Extend `tools/tests/` (all runnable without torch, as today):

* injected-point fraction matches the requested snowfall rate/occupancy within tolerance, under a fixed seed;
* labels are consistent with the channel column, no NaNs, no duplicate/zero-length points;
* a round trip through the parser produces the same point count the trainer expects, and the injected labels survive `learning_map` → prediction file → `evaluate_iou.py`;
* **the strongest end-to-end check:** run `DROR_infer.py` on the injected data. DROR is a range-adaptive outlier filter, so if the pipeline is right it should find *simulated snow* far better than it finds the void class (`IoU class 2 = 0.001` today). A near-zero IoU on genuinely injected snow would mean the injection or the label mapping is wrong — a failure the void class is currently too rare to expose.

---

## Implementation summary (what was actually done)

New files:

| File | Purpose |
|---|---|
| `config/labels/nuscenes-lidarseg.yaml` | v1.0-trainval config: 3-way binary mapping, 700/150 scene splits, `weather` keyword table |
| `config/labels/nuscenes-mini.yaml` | same for `v1.0-mini` (8 train / 2 val) — fast smoke tests |
| `config/labels/nuscenes_splits.json` | official split lists, extracted from `nuscenes-devkit` |
| `networks/train/tasks/semantic/dataset/nuscenes/parser.py` | drop-in parser, same 16-tuple contract as the KITTI one |
| `networks/train/common/dataset_paths.py` | single place that knows both dataset layouts |
| `tools/make_synthetic_nuscenes.py` | writes a valid nuScenes-lidarseg fixture — how the tests ran without the download (also `--radar`) |
| `tools/compute_dataset_stats.py` | prints `content`, `max_points`, per-weather scene counts from the real data |
| `networks/train/tasks/semantic/dataset/nuscenes/radar.py` | radar PCD decoder, `radar -> lidar` transform chain, float32 range-image projection |
| `tools/render_radar_overlay.py` | 4-panel overlay + `registration.txt` verdict, to verify the radar pipeline by eye and by number |
| `tools/tests/test_radar_pipeline.py` | 15 checks for the radar decoder/transform/projection/parser/model wiring |

Renamed (history preserved): `snow_evaluate_iou.py` → `evaluate_iou.py`,
`utils/snow_visualize.py` → `utils/visualize.py`,
`networks/fourdenoisenet.yml` → `networks/fourdenoisenet-snowykitti.yml` (with a new
nuScenes `fourdenoisenet.yml` in its place).

Modified: `common/laserscan.py` (configurable feature width / label dtype, no instance
split for uint8 labels, `open_label_raw`, `as_dcm` → `as_matrix`), `modules/trainer.py`
and `modules/user.py` (pass `files` / `version` through; `scene_dir_name`),
`infer.py` (log-dir creation + weather bucket report), `DROR_infer.py`
(layout-aware DROR, behaviour-preserving — see validation), `utils/visualize.py`.

Deleted: `utils/laserscan.py`, `utils/laserscanvis.py` (stale duplicates of the
`common/` modules — `utils/visualize.py` now imports the `common/` ones) and the
tracked `utils/__pycache__/*.pyc`.

## Validation performed (without real nuScenes, without real torch)

Torch was never installed in this environment (the nix build was still compiling
`torch-2.12.0` when this was written), so validation runs against a numpy-backed
torch stub (`tools/torchstub/`) plus a synthetic dataset written by
`tools/make_synthetic_nuscenes.py`.

### Running it

The suite is committed, so it is reproducible rather than living in `/tmp`:

```bash
# any interpreter with numpy + pyyaml (the nix devshell qualifies)
python3 tools/tests/run_all.py                 # all groups
python3 tools/tests/run_all.py encoding dror_regression   # a subset
```

`run_all.py` regenerates the synthetic corpus under `$FOURDENOISE_TESTDIR`
(default `/tmp/fourdenoise_nusc_tests`) and never touches the repo's real
configs or a real nuScenes download.

| Test file | Covers |
|---|---|
| `tools/tests/test_encoding_contract.py` | raw↔xentropy contract in `evaluate_iou.py`, incl. the KITTI regression |
| `tools/tests/test_infer_roundtrip.py` | `infer.py`'s exact write path: argmax → gather → `to_orig_fn` → int32 `.label` → eval |
| `tools/tests/test_train_wiring.py` | the `trainer.py` Parser call, n_classes, 16-tuple, class weights, weather buckets |
| `tools/tests/test_dror_regression.py` | `dror_predict` vs a verbatim copy of the old inner loop on KITTI-shaped input |
| `tools/tests/test_dror_and_weather.py` | end-to-end `DROR_infer.py` run and `evaluate_iou.py --weather` filtering |
| `tools/tests/test_dror_semantics.py` | DROR flags real injected noise on shuffled, realistic-size scans; write direction of `apply_weather_mask` |
| `tools/tests/test_real_data.py` | runs against the **real download** (self-skips if absent) and fails if evaluation silently evaluates nothing |
| `tools/tests/test_radar_pipeline.py` | radar decoder vs its own header, devkit state filters, cell-for-cell agreement with `LaserScan`, the transform chain and rotation-only velocities, cell collapse by max RCS, radar-lands-on-lidar, the appended channel layout, the `img_means` length check, graceful degradation when a channel is missing, index-based channel selection, a real-torch forward pass both ways, and the shipped defaults |
| `tools/tests/test_static_guards.py` | AST/text guards against reintroducing the *silent* regressions (KITTI geometry fallback, raw-point reshape, CWD-relative `-dc`, `proj_idx > 0`, hardcoded nclasses) |
| `tools/tests/test_dror_semantics.py` | DROR finds real injected noise on shuffled, realistic-size scans; `apply_weather_mask` write direction |
| `tools/tests/test_real_data.py` | the real `v1.0-trainval` download: no snow scenes, real paths resolve, raw 0 is a void class, DROR+eval do not silently evaluate nothing |

Note the round trip is validated against a **computed** oracle ceiling, not 1.0:
points sharing a range-image cell necessarily share one argmax, so the oracle
accuracy is the fraction of points whose own label survives cell collision
(measured 0.990 on the fixture).

| Check | Result |
|---|---|
| `evaluate_iou.py` encoding contract: oracle / all-clean / all-noise / inverted | mean IoU 1.0 / 0.475 / 0.025 / 0.0, acc 1.0 / 0.95 / 0.05 / 0.0 |
| Full infer→evaluate round trip (argmax → `to_orig_fn` → int32 file → remap LUT) | acc 0.990 vs the 0.990 computed ceiling; all-clean 0.950 exactly; all-noise 0.050 exactly |
| `to_orig_fn` dtype | must be int32 — `np.vectorize(dict.get)` yields int64 and writes 8 bytes/point, desynchronising the file; the round trip asserts the size is exactly `4 * n_points` |
| KITTI regression through the shared eval code | mean IoU 1.0 |
| DROR refactor vs verbatim copy of the original inner loop | **58065 vs 58065 outliers, 0 differing cells** out of 131072 (identical result with the earlier 10%-spike fixture: 27770 vs 27770) |
| DROR class resolution | snowyKITTI (pos=1, neg=0), nuScenes (pos=0, neg=1) |
| `trainer.py`'s exact Parser call | nclasses 3, batch counts 6/6, loss weights `[0, 1.03, 32.26]` |
| nuScenes fixture with all-`driveable_surface` labels | regression on the clean-class-dominated case |
| `--weather snow` / `rain` / `clear` / `severe` on a 2-scene fixture | filters to 1 / 1 / 0 / 2 scenes; omitting it prints no filter |
| KITTI `Parser`/`SemanticKitti` accept `files`/`files_cfg`/`version` | signature check (kitti/parser.py imports `torchvision`, so checked via `ast`) |
| `resolve_sensor` on a nuScenes config with no `sensor:` block | raises instead of silently using KITTI's 64×2048 / 3 / −25 |
| Ground truth read via `open_label`, predictions via `open_label_raw` | GT `uint8` ids 0+24, predictions `int32` 0+1; the GT path errors on a `.label` prediction as intended |
| Every raw nuScenes id present in a fixture scan has a non-black colour | only raw 0 (noise) is black, by design |
| `proj_mask` keeps point index 0 | `(proj_mask == (proj_idx >= 0)).all()` (it counts occupied cells, so it is legitimately < point count) |
| DROR + `evaluate_iou.py` on the nuScenes fixture | DROR emits raw-0-positive predictions, eval consumes them (mean IoU 0.087 vs 0.503 oracle) |
| **Real data** (v1.0-trainval, a partially-extracted download) | 340/850 scenes extracted; Layout resolves 240/240 scans+labels; parser gives `valid size 40`, `proj_full (1,5,32,1024)`; DROR writes 80 predictions consumed by `evaluate_iou.py` (Acc 0.902 / IoU clean 0.902 / IoU noise 0.001) |
| Mutation checks on the *fixed* tests | inverting the DROR write direction, dropping the proj_idx mask, and reintroducing token-based `Layout` each make at least one test fail |

What was measured on real data: sensor geometry and point counts (`test_real_data`),
`content` (0.0010), `max_points` (40000 over 23751 scans), and the normalisation
constants (pooled over 150 scans). What is still unproven: whether the KNN
receptive field is appropriate at 32×1024 (see risks), and — the real blocker —
whether this task definition is worth training at all (see the warning at the top
of this file).

### Mutation-tested

A suite that cannot fail is worse than no suite, so the guard tests were
mutation-tested by deliberately reintroducing each bug they guard against:

| Reintroduced bug | Test that fails |
|---|---|
| Token-based scan/label path reconstruction in `build_index` | `real_data` (+ 4 synthetic groups) |
| Inverted DROR write direction (`apply_weather_mask`) | `dror_semantics` |
| `valid = proj_idx >= -1` (drop the empty-cell mask) | `static_guards` |
| Radar inserted mid-stack (`cat([lidar[0], lidar[1], radar[0], radar[1], lidar[2]])`) | `static_guards` ("radar must be APPENDED") |
| Lidar mask widened to cover the radar channels | `static_guards` |
| `NN.forward` back to the positional `x[:, 0:in_chans]` slice | `static_guards` |
| `use_radar` default flipped to `true` | `static_guards` |

## Radar extension (2026-11-13)

Status: **IMPLEMENTED, 15/15 tests, not yet trained on.** Design record and the
full evidence table are in `TODO-radar.md`; the summary:

| File | Purpose |
|---|---|
| `networks/train/tasks/semantic/dataset/nuscenes/radar.py` | 18-field PCD decoder (devkit filters), `radar -> lidar` chain, rotation-only velocities, float32 projection matching `LaserScan` cell-for-cell |
| `networks/train/tasks/semantic/dataset/nuscenes/parser.py` | `use_radar`, `radar_channels`, `_build_radar_index`, `_radar_images`, appended `_stack_channels`, lidar-only mask |
| `networks/train/tasks/semantic/modules/FourDenoiseNet.py` | `in_chans = 4 + (2 if use_radar else 0)` and explicit `geom_idx`/`radar_idx`/`input_idx` selection |
| `networks/fourdenoisenet.yml` | `dataset.sensor.use_radar: false`, `radar_channels: ["RADAR_FRONT"]` |
| `tools/render_radar_overlay.py` | 4-panel overlay + `registration.txt` verdict |
| `tools/tests/test_radar_pipeline.py` | 15 checks (see the table above) |

Two silent bugs were found and fixed while wiring it, both shape-valid and both
invisible to an aggregate metric:

1. **Radar was inserted mid-stack**, so RCS was normalised with the lidar
   intensity's mean/std and the real radar constants addressed the wrong channel.
   Fixed by APPENDING (see README *Major decisions* 13).
2. **`proj_full = proj_full * proj_mask` zeroed the radar channels** wherever the
   lidar had no return — exactly the cells radar exists to fill. Fixed by masking
   the lidar channels only.

Open: the nuScenes drive is unmounted, so the two radar normalisation constants
are still fixture-derived, real `calibrated_sensor.json` radar extrinsics are
unverified, and no run has used `use_radar: true` yet.
