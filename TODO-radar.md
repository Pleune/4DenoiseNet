# Radar fusion — plan

Status: **IMPLEMENTED** (see the bottom of this file for the as-built record).

Goal: add nuScenes radar as an *optional* extra input to 4DenoiseNet. Today each
lidar keyframe becomes a `(5, 32, 1024)` depth-image-like tensor:

| ch | contents |
|----|----------|
| 0 | range |
| 1 | x |
| 2 | y |
| 3 | z |
| 4 | lidar intensity ("remission") |

The request: two more channels — **radar RCS** and **radar radial velocity** —
available behind a flag, plus tooling to render them as overlays so the data
pipeline can be eyeballed before training on it.

## Why two channels and not a separate branch

The network is a range-image U-Net: `KNNConvBlock` consumes the channels,
`ResBlock`/`UpBlock` are fully convolutional, and `logits` is a 1x1 conv. Two
more input channels cost nothing structurally (the first conv grows from
4x3x3 to 6x3x3 per anchor) and let the same KNN neighbourhood machinery reason
about radar returns that land near a lidar point in angle. That is the whole
point of the fusion: radar is sparse (~100 returns/frame vs ~35k lidar points),
so it cannot stand alone as an image, but radar *does* tell you "there is a
surface here, with this reflectivity, moving at this radial speed" and that is
exactly the evidence a weather-denoising network lacks.

The alternative — a parallel radar encoder with late fusion — was rejected: it
needs a much bigger network, a radar-only label target we do not have, and the
radar is so sparse that a 32x1024 conv stack would mostly process empty cells.

## Data format (verified against the nuScenes devkit)

Radar files are `samples/RADAR_FRONT/<log>__RADAR_FRONT__<ts>.pcd`. They are an
ASCII header + binary payload, 18 fields, NOT the row-major float layout of the
lidar `.pcd.bin`:

```
FIELDS x y z dyn_prop id rcs vx vy vx_comp vy_comp is_quality_valid \
       ambig_state x_rms y_rms invalid_state pdh0 vx_rms vy_rms
SIZE   4 4 4 1 2 4 4 4 4 4 1 1 1 1 1 1 1 1
TYPE   F F F I I F F F F F I I I I I I I I
```

so the decoder walks the header, builds a `struct` format string from
SIZE/TYPE, and unpacks per point. The devkit's default filters are:

* `invalid_states = [0]` — drop invalid
* `dynprop_states = range(7)` — keep everything except `7` (stopped)
* `ambig_states = [3]` — keep ONLY unambiguous Doppler

That last one matters for the velocity channel: `ambig_state == 3` is the only
state where `vx_comp`/`vy_comp` can be believed.

Channel choices:
* **RCS** — `rcs`, dBsm-ish, roughly -20..+40.
* **velocity** — `vx_comp, vy_comp` are the *ego-motion compensated* velocities
  in the RADAR sensor frame (m/s), and the devkit explicitly recommends them
  over raw `vx, vy`. Radial velocity is the projection onto the line of sight.
  Because they are radar-frame, they must be rotated into the lidar frame —
  rotating only the positions and not the velocity vector would leave the
  velocity looking into the wrong direction, which is the kind of silent
  geometric bug that trains fine and predicts nonsense.

## Geometry: radar -> lidar

Each `sample_data` record carries `calibrated_sensor_token` (extrinsics:
`translation` + `rotation` quaternion) and `ego_pose_token` (the vehicle pose
in the global frame). Both sensors are mounted on the same vehicle, so:

```
T_radar_to_lidar = inv(calib_lidar) @ pose_lidar^-1 @ pose_radar @ calib_radar
```

In practice both `pose_lidar` and `pose_radar` are the SAME ego pose at the same
timestamp (nuScenes records one ego pose per keyframe and the sensors are
time-synchronised), so the ego-pose terms cancel and the chain collapses to
`inv(calib_lidar) @ calib_radar`. The implementation uses the full four-matrix
form anyway, and asserts the timestamps agree, because relying on the
cancellation silently breaks if a future dataset version decouples them.

The rotation part of that transform is applied to the velocity vectors, the
full matrix to the positions.

## Projection: one code path, not two

The lidar range image is produced by
`LaserScan.do_range_projection()`: yaw `= -atan2(y, x)`, pitch
`= arcsin(z / depth)`, `proj_x = 0.5*(yaw/pi + 1)`, `proj_y = 1 - (pitch +
|fov_down|)/fov`, then floor/clamp, and points are painted in **decreasing depth
order** so that the NEAREST point wins each cell.

The radar must be rasterised with the *same* mapping, or the two images would
not line up. So rather than re-deriving the formula, `radar.py` computes cells
with the identical expression (a test asserts the two agree on a grid of
points, so the copy cannot drift). Two deliberate differences:

1. **Nearest wins regardless of paint order.** Lidar relies on depth-descending
   order; radar instead does an explicit per-cell minimum-range selection, so
   the result does not depend on file order.
2. **Empty cells are 0, not -1.** RCS has no meaningful "no data" value at -1,
   and the cells are then normalised; the mask channel carries the occupancy
   signal instead.

Multiple radar returns in one cell are collapsed by keeping the one with the
**highest RCS** (the most confident return), which is the devkit's ordering
convention for its own plots.

## Channel layout with the flag on

```
range, x, y, z, intensity, rcs, velocity
```

Radar is **APPENDED**, not inserted. This is the decision the first
implementation got wrong: an earlier draft put the pair before the lidar
intensity, which is incompatible with the documented way to add the radar
normalisation constants (concatenate two entries onto `img_means`/`img_stds`).
With the pair inserted first, index 4 was RCS while the appended constant at
index 4 was the lidar intensity's, so RCS was normalised with the *intensity*
statistics (mean 18.46, std 22.32) and the real radar constants addressed
channel 6. Nothing raised; the tensor was simply wrong, and every cell with a
lidar return saturated to `(0 - 18.46) / 22.32`. Appending keeps
`img_means[0:5]` exactly as before, so a lidar-only config stays valid and the
flag only ever adds trailing entries.

`use_radar: false` keeps the old 5-channel tensor byte-for-byte, so every
existing config, checkpoint and test keeps working.

Channel selection in the model is by explicit index, never a positional slice:
`geom_idx = [0, 1, 2, 3]` plus `radar_idx = [5, 6] if use_radar else []`. With
the pair appended, `x[:, 0:in_chans]` would feed RCS where intensity belongs and
drop velocity — shape-valid and silently wrong. The lidar intensity at index 4
is intentionally still unused by the KNN branch.

## Lidar mask

The lidar validity mask must be applied to the **lidar channels only** when
radar is on. The historical `proj_full = proj_full * proj_mask` zeroed every
channel wherever the lidar had no return — which discards precisely the cells
radar alone can fill, defeating the point of fusing it. Radar's own occupancy
is already encoded by the value 0 (the zero-mean normalisation constant).

## Flag plumbing

* `networks/fourdenoisenet.yml` → `dataset.sensor.use_radar: false`, plus
  `img_means`/`img_stds` grown to 7 entries (measured on real radar once the
  drive is mounted).
* `NN(nclasses, params)` reads `params["dataset"]["sensor"].get("use_radar")`;
  no signature change, so `train.py`, `trainer.py` and `user.py` need no edits.
* The parser asserts `len(img_means) == n_channels` with a message that names
  the flag, rather than letting a shape mismatch surface inside the subtraction.

**Checkpoint compatibility**: turning the flag on changes `conv1.weight` from
`(32,4,3,3)` to `(32,6,3,3)`, so a lidar-only checkpoint cannot be resumed with
radar on. That is expected and is caught by the existing head-width style check
path; documented, not "fixed".

## Validation tooling

`tools/render_radar_overlay.py` renders, per keyframe:
* the lidar range image,
* radar RCS and radial velocity rasterised into the same cells,
* a top-down x/y scatter of lidar vs transformed radar, colour-coded — this is
  what actually proves the extrinsic chain, because a wrong transform shows up
  immediately as radar points rotated or offset from the surfaces they return
  from.

It writes PNGs and prints per-frame statistics (n returns, RCS range, |v|
range, occupied cells, overlap with lidar cells) so the numbers can be checked
without looking at the images.

## Risks

* **Sparsity.** ~100 returns/frame over 32x1024 = 32768 cells means ~0.3%
  occupancy. The network may simply ignore the two channels. If the smoke test
  shows no gradient signal, the fallback is to dilate the radar raster by one
  cell rather than change architecture.
* **Normalisation.** Radar RCS/velocity statistics must be measured on real
  data; the placeholder values here are from the synthetic fixture.
* **Velocity ambiguity.** With `ambig_states = [3]` only, most stationary
  returns survive; dropping that filter would add noisy velocities.
* **Checkpoint incompatibility** when flipping the flag (above).

## As built

* **`networks/train/tasks/semantic/dataset/nuscenes/radar.py`** — PCD decoder
  (18 mixed-type fields, devkit filters), the 4-matrix `radar -> lidar`
  extrinsic chain, `rotate_vectors` (rotation only), and `project_radar`
  (float32, matching `LaserScan.do_range_projection` cell-for-cell).
* **`networks/train/tasks/semantic/dataset/nuscenes/parser.py`** —
  `use_radar`, `radar_channels`, `_build_radar_index`, `_radar_images`,
  `_stack_channels` (append) and the lidar-only mask.
* **`networks/train/tasks/semantic/modules/FourDenoiseNet.py`** —
  `in_chans = 4 + (2 if use_radar else 0)` and explicit
  `geom_idx`/`radar_idx`/`input_idx` channel selection.
* **`networks/fourdenoisenet.yml`** — `use_radar: false`,
  `radar_channels: ["RADAR_FRONT"]`.
* **`tools/make_synthetic_nuscenes.py`** — `--radar`, real-schema radar `.pcd`
  files, `sensor.json`/`calibrated_sensor.json`/`ego_pose.json`, radar
  `sample_data` records. Returns are sampled from the lidar surfaces and pushed
  back through `inv(radar_to_lidar)`, so a correct parser chain lands them ON
  the lidar image and a missing transform collapses the overlap to chance.
* **`tools/render_radar_overlay.py`** — the 4-panel overlay + `registration.txt`
  verdict.
* **`tools/tests/test_radar_pipeline.py`** (15 checks) and 4 new static guards.

### Verified

| what | result |
| --- | --- |
| radar projection vs `LaserScan` | 0 row / 0 col disagreements over 3 x 4000 points |
| decoder | 43-byte record, correct field offsets, devkit filters keep the right points |
| transform chain | identity gives `eye(4)`; rotation block orthonormal, `det = 1` |
| velocity | rotated, not translated (norm preserved, direction asserted) |
| cells | multiple returns collapse by max RCS; empty cloud gives zeros |
| overlay | radar lands on lidar geometry, median 0.87-1.39 m on the fixture |
| model, real torch | flag off `570180` params (unchanged), on `570756`; both forward `(1,3,32,1024)`; perturbing the radar channels changes the logits |
| suite | **15/15 PASS** including `radar_pipeline`; 4 static guards mutation-tested |

### Real-data verification (2026-11-13)

The nuScenes drive was remounted, which immediately exposed one silent bug and
then confirmed the pipeline.

**BUG: `sample_data` has no `channel` field.** The overlay tool's first real run
printed `no LIDAR_TOP keyframe for sample e93e98b63d3b40209056d129dc53ceee`. A
real record's keys are `['calibrated_sensor_token', 'ego_pose_token',
'fileformat', 'filename', 'height', 'is_key_frame', 'next', 'prev',
'sample_token', 'timestamp', 'token', 'width']` -- the channel lives on
`sensor.json` and is reached through `calibrated_sensor.json`'s `sensor_token`.
Every lookup keyed on `sd["channel"]` found nothing on real data, so the radar
path resolved zero channels SILENTLY (all-zero channels, no warning). The
fixture wrote a `channel` field, so the whole suite passed. Fixed with
`radar.channel_of_record()` + `radar.channel_by_calibrated_sensor()` (the latter
the devkit's own path) used by the parser, the overlay tool and the tests; the
fixture no longer writes `channel`; a new dynamic check
(`check_fixture_matches_real_layout`) and a new static guard
(`check_radar_channel_is_resolved_from_metadata`) pin it.

**Verified on the real download:**

| Check | Result |
| --- | --- |
| `RADAR_*` file counts | 40154-40155 per channel, matching the 40157 lidar files |
| parser resolves radar | `radar: 40 of 40 keyframes have 1 channel(s) [RADAR_FRONT]` |
| stacked tensor | `(7, 32, 1024)` with nonzero RCS and velocity cells |
| overlay, scene-0001 | `88 raw -> 36 after filters`, overlap 94.3% vs 78.0% chance, median 0.86 m |
| overlay, scene-0003 | `44 raw -> 40 cells`, median 7.07 m vs 19.9 m untransformed (2.9x) |

**Verdict threshold changed.** The old rule fired on an absolute distance
(`< 5.0 m`), which a correct transform FAILS on open-road scenes: radar
legitimately detects long-range targets lidar never returns, so scene-0003 sits
~7 m from the nearest lidar point with a provably correct chain. The verdict now
compares the transformed registration against the SAME returns with no transform
at all (`>= 1.5x` better), which is what actually distinguishes a broken chain
(measured: identity gives 12.3 m vs 2.9 m for the correct chain over 16 frames).

**Two radar normalisation constants measured** (180 v1.0-trainval RADAR_FRONT
keyframes, over the full image the parser normalises, empty cells included):

```
rcs      mean 0.016  std 0.509
velocity mean 0.000  std 0.063
```

(Occupied cells only: rcs `9.69 +/- 7.87`, velocity `0.00 +/- 1.52`. The image is
~0.3% occupied, so the full-image values are the comparable ones.) Recorded in
the `use_radar` comment block in `networks/fourdenoisenet.yml`.

### Still open

* No training run has used `use_radar: true` yet, so the "does it actually help"
  question is unanswered.
* Only `RADAR_FRONT` has been exercised; the other four channels are wired
  through the same code path but untested against real files.

See the tables at the bottom of `TODO.md` for the files added and the tests.