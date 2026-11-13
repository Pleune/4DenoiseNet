## 4DenoiseNet: Adverse Weather Denoising from Adjacent Point Clouds, [Publication](https://ieeexplore.ieee.org/document/9976208)

![](https://github.com/alvariseppanen/4DenoiseNet/blob/main/demo.gif)


### Citation:

@ARTICLE{9976208,
  author={Seppanen, Alvari and Ojala, Risto and Tammi, Kari},
  journal={IEEE Robotics and Automation Letters}, 
  title={4DenoiseNet: Adverse Weather Denoising from Adjacent Point Clouds}, 
  year={2022},
  volume={},
  number={},
  pages={1-8},
  doi={10.1109/LRA.2022.3227863}}


### Datasets

This repository now runs on **nuScenes-lidarseg** by default. The original
**snowyKITTI** pipeline is still fully supported and reproducible side by side.

The two datasets are selected by nothing more than a data config + an arch config:

| | nuScenes-lidarseg (default) | snowyKITTI (original) |
|---|---|---|
| Data config `-dc` | `config/labels/nuscenes-lidarseg.yaml` | `networks/train/tasks/semantic/config/labels/snowy-kitti.yaml` |
| Arch config `-a` | `networks/fourdenoisenet.yml` | `networks/fourdenoisenet-snowykitti.yml` |
| Sensor | HDL-32E, 32×1024, fov +10.67/-30.67 | HDL-64E, 64×2048, fov +3/-25 |
| Dataset root `-d` | nuScenes root (contains `v1.0-trainval/`, `samples/`, `lidarseg/`) | `snowyKITTI/dataset/` (contains `sequences/`) |
| Sequence names `-s` | scene names, e.g. `scene-0001` | two-digit ids, e.g. `00`, `22` |

The dataset is picked automatically from the **data** config's `name:` key
(`nuscenes` or `kitti`) — see `config/labels/nuscenes-lidarseg.yaml:20` — which
selects `networks/train/tasks/semantic/dataset/<name>/parser.py`
(`modules/trainer.py:88`, `modules/user.py:34`). The arch config only supplies the
sensor geometry and the training hyper-parameters, and both files must agree on
`sensor:` (DROR and the visualiser read the sensor block from the data config).

#### nuScenes-lidarseg

Download from [nuscenes.org](https://www.nuscenes.org/nuscenes#download)
(`v1.0-trainval` metadata + `samples/LIDAR_TOP` + the **nuScenes-lidarseg**
annotations) and unzip everything into one root, so the layout is:

```
<root>/v1.0-trainval/{scene,sample,sample_data,lidarseg,category}.json
<root>/samples/LIDAR_TOP/<log>__LIDAR_TOP__<timestamp>.pcd.bin
<root>/lidarseg/v1.0-trainval/<sample_data_token>_lidarseg.bin
```

Note the real names, because guessing them is a silent failure: a scan's file
stem is **not** a sample or sample_data token (it is a timestamped log name), and
the lidarseg files are **flat**, not grouped per scene. Both paths are resolved
from `sample_data.json` / `lidarseg.json` — never reconstructed from a token —
by `networks/train/common/dataset_paths.py:build_index`, which is the single
place that knows the layout.

`v1.0-mini` ships **without** `scene.json`/`sample.json`, so it cannot be trained
on; it is only listed here because the synthetic test fixtures use its name.

**Task.** nuScenes-lidarseg is a 32-class semantic labelling with no weather
class. Class `0` is named `noise`. This repo trains a **binary noise-vs-clean**
model, mapped onto a **3-wide** softmax head: `0` = unlabelled/ignored,
`1` = clean (raw 1..31), `2` = noise — the merged positive class, which is both
real lidarseg void (raw 0) and **synthetic** snowfall (raw 32, see the snowfall
section below). The task is binary on purpose: splitting the positive class in
two would make the softmax choose between two flavours of the same answer. The
**dataset** still keeps the two positive sources apart, so the evaluation can
report them separately — see `learning_map_detail` in
`config/labels/nuscenes-lidarseg.yaml` and the per-source breakdown below.

> ### ⚠️ Read this before interpreting any result
>
> Measured on the real download (850 scenes, 13.9M labelled points):
>
> * **The shipped dataset contains no snow.** Zero of 850 scene descriptions
>   mention snow, winter, fog or storm; 165 mention rain/wet. `--weather snow`
>   therefore matches 0 scenes and is skipped — use `--weather rain`.
> * **lidarseg class 0 is the devkit's void/ignore class, not weather noise.**
>   It is 0.057% of points and sits mostly far from the sensor — see TODO.md for
>   the measurements. The official devkit evaluates it as *ignored*.
>
> This is why snow is **simulated**, exactly as the original paper did for
> SnowyKITTI: snowfall is injected onto real nuScenes geometry and the injected
> points carry their own label, so the snow task does not depend on that void
> class. Using the shipped labels alone, the model would be learning a near-empty
> void class — that is what `--weather`/`noise` caveats above are warning about.
> See TODO.md → "Resolved: nuScenes + synthetic snowfall".

**Weather reporting.** Weather is a scene property, not a point label, so it is
recovered from the scene description in `scene.json`. `evaluate_iou.py --weather X`
reports metrics restricted to matching scenes; values are `rain`, `fog`, `clear`,
`snow` and `severe`. On real nuScenes `snow` matches 0 scenes and is skipped with
a printed notice, so `severe` reduces to `rain` there. The buckets are always
computed from the FULL split even when `--weather` filters the scenes, so a
filtered run never reports a subset as if it were the whole split.

### Synthetic snowfall

nuScenes has no snow, and the original paper's SnowyKITTI labels were themselves
simulated, so snow is **simulated onto real nuScenes geometry** with the
vendored [LiDAR_snow_sim](https://github.com/SysCV/LiDAR_snow_sim) (the paper's
reference [12]). The injected points get their own raw id **32** in the label
files, which keeps them distinguishable on disk; the **training** head then
folds raw 32 into the same positive slot as the real lidarseg void (raw 0), so
`raw 0` and `raw 32` are one class to the model and to the loss while remaining
two measurable sources in the metrics.

Easiest is the driver, which does all three steps with the right paths (see
**Running it end to end** below). The manual commands are:

```
# 1. convert (writes <out>/snowfall/<scene>/<token>.snow.{npz,labels.bin})
#    ~1.7 s/scan over 12 processes; 34149 keyframes is ~13 h, so run it in the
#    background.  SNOWFALL_THREADS=1 is REQUIRED (see the cost table below).
SNOWFALL_THREADS=1 python3 tools/make_snowfall_nuscenes.py \
    --root <nuScenes root> --out-root <repo>/snowfall --version v1.0-trainval \
    --cache-dir <repo>/tools/.cache/snowfall_particles --jobs 12 \
    --report <repo>/snowfall/convert_report.json
# exits 2 if some keyframes failed; re-running skips the ones already done.

# 2. train on it: point files.snowfall_dir at the converter output
python3 tools/pipeline.sh --root <nuScenes root> --train-only

# 3. score against the AUGMENTED ground truth -- without --snowfall-dir a
#    snow-trained prediction is scored against CLEAN labels and the synthetic
#    snow contributes nothing.  The report then prints BOTH the combined
#    metrics and a per-source breakdown (real void vs synthetic snow).
cd networks/train/tasks/semantic
python3 infer.py -d <root> -m <log dir> -l <pred dir> -s valid
python3 evaluate_iou.py -d <root> -p <pred dir> -s valid --snowfall-dir <repo>/snowfall
```

A sidecar stores only the *difference* the simulator applied, bit-exactly, at
~13 % of a float32 copy (~52 KB per keyframe, so ~3.3 GB for the whole split).
The BASELINE (`DROR_infer.py`) takes the same `--snowfall-dir` flag and runs on
the same augmented cloud, so the two are comparable. `tools/pipeline.sh --wait`
handles an unattended convert-then-train run; it refuses to train when the
conversion is incomplete.

**Before the first real run.** The placeholders are already replaced with values
measured on the real download (provenance is commented in each config file), so
there is normally nothing to do. Re-run this if the download was still partial
when the numbers were taken:

```
python3 tools/compute_dataset_stats.py \
    --dataset <nuScenes root> \
    --data_cfg config/labels/nuscenes-lidarseg.yaml \
    --split train
```

This prints the class ratio for `content`, a safe `max_points`, and per-weather
scene counts. It **skips keyframes that have not been extracted yet** (the
download extracts in stages) and warns how many it skipped.

Add `--snowfall-dir <repo>/snowfall --all-sidecars` to measure the prior the
snow task actually trains under (the simulator replaces points, so the mix is
different). Note `content` is keyed by a *representative* raw id per xentropy
class: all clean ids 1..31 collapse to xentropy 1, so the whole clean group is
summed under entry `1` — reading raw 1 alone reports 0.0000, because raw 1 is
`barrier`.

### What the network sees

Every panel below is rendered from a **real** nuScenes keyframe by
`tools/render_docs_images.py`, through the same code the training parser uses
(`LaserScan` for the lidar projection, `dataset/nuscenes/sidecar.py` for the
augmented cloud, `dataset/nuscenes/radar.py` for the radar transform). They are
regenerated, not hand-drawn:

```bash
python3 tools/render_docs_images.py \
    --root /path/to/nuScenes \
    --out docs/images \
    --scenes scene-0001,scene-0003,scene-0103,scene-0757,scene-0796,scene-0916,scene-1077,scene-1094 \
    --snowfall-dir /path/to/snowfall      # optional; the snowfall panel needs it
```

**The lidar input** — a 32x1024 range image and the intensity channel, plus what
the lidarseg labels look like in the same frame:

![What the network is fed](docs/images/lidar_input.png)

The projection is consistent across the corpus — this is eight different scenes
at keyframe 0, so a bad fov or a flipped axis would be obvious here:

![Range images across scenes](docs/images/scene_montage.png)

**Simulated snowfall** on a real keyframe. The middle panel is the cloud the
trainer actually reads: cyan points had only their intensity attenuated, red
points were replaced by snowflakes (their position is scaled toward the sensor):

![Simulated snowfall on real geometry](docs/images/snowfall_injection.png)

**Radar registration** — RCS and radial velocity projected into the SAME image
as the lidar, so any error in the calibration chain is visible as radar points
that do not sit on lidar geometry (bottom-right):

![Radar RCS and velocity overlays](docs/images/radar_overlay.png)

### Optional radar channels

Set `use_radar: true` in `networks/fourdenoisenet.yml` under `dataset.sensor`
to add two more input channels rasterised into the same 32x1024 range image:

```
range, x, y, z, intensity, rcs, velocity
```

The pair is **appended**, so `use_radar: false` (the default) produces exactly
the historical 5-channel tensor, and turning it on changes the first
convolution from `(32, 4, 3, 3)` to `(32, 6, 3, 3)` — a lidar-only checkpoint
cannot be resumed with radar on. You must also append two constants to
`sensor.img_means` and `sensor.img_stds`; the parser raises a named error if the
list lengths disagree with the flag instead of failing inside a subtraction.
Measured on 180 real keyframes (full image, empty cells included):

```yaml
img_means: # ..., rcs, velocity
  - 0.016
  - 0.000
img_stds:  # ..., rcs, velocity
  - 0.509
  - 0.063
```

Note `samples/RADAR_*` files sit next to `samples/LIDAR_TOP` in an already-
extracted download — nothing extra to download.

* **RCS** — the radar cross-section of the strongest return in each cell.
* **velocity** — radial velocity (m/s, positive = receding), from the devkit's
  motion-compensated `vx_comp`/`vy_comp`, rotated into the lidar frame using the
  rotation only (a velocity is a direction, never translated).

Radar is transformed with the full
`inv(calib_lidar) @ inv(ego_lidar) @ ego_radar @ calib_radar` chain read from
`calibrated_sensor.json`/`ego_pose.json`, and is projected with the same
float32 arithmetic as the lidar range image so the two register cell-for-cell.
Like the lidar, it is filtered to the devkit's valid states (`invalid_state`,
`dyn_prop`, `ambig_state`) before use.

Verify the pipeline before training on it:

```
python3 tools/render_radar_overlay.py -d <nuScenes root> -s scene-0001 \
    --out /tmp/radar_overlay --frames 3
```

This writes a 4-panel PNG per keyframe (lidar range image, RCS overlay,
velocity overlay, and a top-down lidar-vs-radar scatter) plus `registration.txt`
with the per-frame cell overlap and the median radar-to-nearest-lidar distance.
The top-down panel is what actually proves the extrinsic chain: a wrong
transform shows up as radar points rotated or offset from the surfaces they
returned from, even when the aggregate overlap still looks plausible.

## Environment

Nothing here is tied to a particular machine. The tools take the interpreter as
an argument or environment variable and contain no hardcoded paths, so use
whatever environment you like. `flake.nix` provides a ready-made one.

### Option A: the repo's nix devshell (recommended)

The flake's default devshell builds PyTorch with **Intel XPU** support (SYCL +
level-zero) plus everything the repo needs: `numpy`, `scipy`, `pyyaml`,
`opencv`, `tensorboard`, `vispy`, `pyglet`, and the snowfall simulator's
`scikit-learn` and `tqdm`. Enter it and run everything with the `python3` it puts
on `PATH`:

```bash
nix develop            # the flake's default shell; its shellHook self-tests XPU
bash tools/pipeline.sh --root /path/to/nuScenes
```

The devshell is also what makes GPU training work: `trainer.py` selects
`xpu` whenever `torch.xpu.is_available()` is true, then `cuda`, then `cpu`, so
no flag is needed to choose a device.

> The snowfall simulator needs **scikit-learn** and **tqdm**
> (`wet_ground/planes.py` imports `sklearn`); both are in `customPython`
> already. If you build your own environment, install them there.

### Option B: your own interpreter

Any Python 3.10+ works if it has the packages for the stages you run:

| stage | packages |
|---|---|
| convert (snowfall simulator) | `numpy scipy pyyaml scikit-learn tqdm matplotlib` |
| train / infer / evaluate | `torch numpy pyyaml opencv-python tensorboard` |
| configs, tests, visualiser | `numpy pyyaml` |

Point the tools at it with `--python /path/to/python3` (or export
`FOURDENOISE_PYTHON`). The driver checks for what a stage needs and stops with a
clear message if something is missing; `--dry-run` reports a missing dependency
but still prints the commands.

### Environment variables

Every site-specific value is an argument first and an environment variable
second, so a run is fully describable without editing files:

| variable | meaning |
|---|---|
| `FOURDENOISE_ROOT` | nuScenes root (the dir holding `v1.0-trainval/`) |
| `FOURDENOISE_OUT` | snowfall output dir (default `<repo>/snowfall`) |
| `FOURDENOISE_PYTHON` | interpreter for all stages |
| `FOURDENOISE_JOBS` | converter processes |
| `FOURDENOISE_EPOCHS` | training epochs |
| `FOURDENOISE_WORKERS` | data-loading workers |
| `FOURDENOISE_VERSION` | nuScenes release (default `v1.0-trainval`) |
| `FOURDENOISE_NUSCENES` | dataset root used by the tests |
| `FOURDENOISE_TESTDIR` | scratch dir for the test suite |

`SNOWFALL_THREADS` is set by the driver and should normally be left at `1`:
the vendored simulator otherwise spawns one numpy thread pool per process, which
is both slower (the work is numpy-bound and holds the GIL) and memory-hungry.

## Running it end to end

One driver does convert-then-train. Run it from an environment that has the
packages for the stages you ask for (see **Environment** above); inside the nix
devshell that is just `python3`, otherwise pass `--python`.

```bash
bash tools/pipeline.sh --root /path/to/nuScenes                 # convert + train
```

Common variants:

```bash
bash tools/pipeline.sh --root /path/to/nuScenes --convert-only   # just convert
bash tools/pipeline.sh --train-only                              # train on existing sidecars
bash tools/pipeline.sh --wait --root /path/to/nuScenes &         # wait for a running converter, then train
bash tools/pipeline.sh --list                                    # existing runs
bash tools/pipeline.sh --resume [NAME]                           # continue a run
bash tools/pipeline.sh --root /path/to/nuScenes --dry-run        # print the commands
bash tools/pipeline.sh --root /path/to/nuScenes --scene scene-0001 --limit 20   # pilot
```

Key flags: `--root` (required for convert/train), `--out` (default
`<repo>/snowfall`), `--python`, `--jobs` (12), `--epochs` (10), `--workers` (4),
`--version`, `--scene` (repeatable), `--limit`, `--force`, `--dry-run`. All of
them have environment-variable equivalents (see the **Environment** table).

> **By default the driver RESUMES an existing `--out` tree.** Keyframes that
> already have a usable sidecar pair are skipped, so stopping and restarting is
> safe and cheap. Pass `--force` to delete the tree first (sidecars are only
> valid for the code that wrote them); that delete is guarded — it refuses short
> paths, the repo, the dataset root, `$HOME`, and any directory that does not
> look like a snowfall output tree.

Monitoring a long run:

```bash
pgrep -af make_snowfall_nuscenes | head -3            # converter alive?
find <out>/snowfall -name '*.snow.npz' | wc -l        # progress, of your keyframe count
tail -f logs/pipeline/<stamp>.log                     # driver log
```

The converter shows progress with **tqdm**, including rate and ETA, so you can
tell 20 % from 90 % at a glance. `--progress` has three modes (`on`, `off`,
`auto`; also `FOURDENOISE_PROGRESS`):

* `auto` (default) draws the bar when the driver's stdout is a terminal, and
  falls back to one line per keyframe when output is redirected into the log.
  A tqdm bar in a file is a wall of carriage-return redraws, so this is what you
  normally want.
* `on` forces the bar even through `tee` — use it in an interactive shell when
  you want to watch the rate, and read the log with `tail -f` afterwards.
* `off` gives one line per keyframe, the format that greps best.

`--progress on` under the driver still writes redraws into the log; to keep both
an ETA on screen and a clean log, run the converter directly:

```bash
SNOWFALL_THREADS=1 python3 tools/make_snowfall_nuscenes.py \
  --root <nuscenes> --out-root <out> --cache-dir tools/.cache/snowfall_particles \
  --jobs 12 --progress on
```

### What it costs

Measured on a 16-core CPU box with 12 converter processes; scale to your own
machine. With a GPU, the training rows shrink dramatically.

| stage | measured | full split |
|---|---|---|
| snowfall converter | 1.7 s/scan, 12 jobs, ~18.6 GB RSS | ~13 h for 34149 keyframes |

| stage | measured | full split |
|---|---|---|
| snowfall converter | 1.7 s/scan, 12 jobs, ~18.6 GB RSS | ~13 h for 34149 keyframes |
| trainer | 0.85–0.9 s/step, ~8 GB peak RSS | ~4.5–6.5 h per epoch |
| full run | | **~45–65 h** (10 epochs, 28130 train + 6019 valid) |

So a full 10-epoch run is a 2–3 day job, not an overnight one. To get a signal
faster, lower `--epochs` or train on a scene subset: one epoch on two scenes
already reaches **snow IoU 0.459** (its own channel in the 4-way variant of the
head — the shipped config merges it into `noise`). `SNOWFALL_THREADS=1` is **required** on the
converter (each worker process otherwise spawns 16 numpy threads and exhausts
RAM); the driver sets it for you.

### Stopping and resuming the converter

The snowfall generator is safe to stop and restart at any time. Writes are
**atomic** (each file is written to `<name>.tmp` and renamed into place), so a
`SIGKILL` can never leave a half-written sidecar; and a restart **skips every
keyframe that already has a usable pair**, validating it cheaply first (the
sidecar must open and hold the expected arrays, and the label file must be
exactly one byte per output point) so a truncated legacy pair is recomputed
instead of trained on. Nothing is lost by killing it:

```bash
pkill -f make_snowfall_nuscenes          # stop (or Ctrl-C if you own the terminal)

# resume -- same command, no --force.  Already-converted keyframes are skipped.
bash tools/pipeline.sh --root /path/to/nuScenes --convert-only
```

`tools/pipeline.sh --wait` is the unattended form: it waits for an in-flight
converter, resumes it if it died short of the keyframe count, and then trains,
so a long convert-then-train job can be started once and left alone:

```bash
setsid nohup bash tools/pipeline.sh --root /path/to/nuScenes --wait \
    >/dev/null 2>&1 < /dev/null &
tail -f logs/pipeline/<stamp>.log
```

> A bad keyframe is recorded in `convert_report.json` and the process exits
> **2** when some keyframes failed, so an unattended driver can tell
> "complete" from "partial"; the driver warns and continues in that case rather
> than throwing away hours of work.

### Training on the GPU (XPU)

There is no separate GPU entry point: `trainer.py` picks the device itself.
Enter the flake devshell (which provides the XPU torch build) and run the same
driver — it will use the GPU when one is present:

```bash
nix develop
bash tools/pipeline.sh --root /path/to/nuScenes --train-only   # or a full run
```

The devshell's `shellHook` self-tests XPU and fails early if the device is not
usable, so a misconfigured driver is caught before a long run starts. To confirm
the device yourself:

```bash
nix develop --command python3 -c 'import torch; print(torch.__version__, torch.xpu.is_available())'
ls -l /dev/dri          # the GPU device nodes the driver needs
```

### Resuming a run

Every run gets its own directory under `logs/pipeline/`, holding
`arch_cfg.yaml`, `data_cfg.yaml` and `run.json` (dataset root, keyframes, scene
count), so a later session can continue it without re-deriving anything. List
and resume them with the driver:

```bash
bash tools/pipeline.sh --list
bash tools/pipeline.sh --resume                    # continue the newest run
bash tools/pipeline.sh --resume 2026-11-11-120000  # or a specific one
```

This is a thin wrapper around `train.py -p <log dir>` (which is what actually
resumes: it reuses that directory instead of creating a new timestamped one, and
loads the model plus optimizer/scheduler state, continuing at the next epoch).
The trainer's real output directory is the **nested**
`<run>/log/logs/<stamp>snowfall/` — that is what both `-p` and `infer.py -m`
must be given.

## Major decisions

Each of these was a deliberate choice with a measured or cited reason; TODO.md
holds the full evidence.

1. **nuScenes-lidarseg, native layout.** No KITTI-style conversion tree. The
   layout is resolved from `sample_data.json` / `lidarseg.json` in
   `dataset_paths.py:build_index` — scan stems are timestamped log names, not
   tokens, and lidarseg is flat.
2. **Snow is simulated, because nuScenes has none.** Zero of 850 scene
   descriptions mention snow/winter/fog/storm. The original paper's SnowyKITTI
   labels were simulated too, with this same simulator (its reference [12]), so
   this is faithful rather than a workaround.
3. **A 3-wide head: `0` ignored, `1` clean, `2` noise (= real void + synthetic
   snow).** The task is binary, so both positive sources share one slot: a
   two-way split of the positive class makes the softmax decide between two
   flavours of the same answer and costs accuracy on both (measured: the 4-way
   variant scored snow 0.542 / noise 0.493 as separate channels). The **dataset**
   keeps them apart — the sidecar label files still hold raw 32 — and the
   evaluation-only `learning_map_detail` block splits them back for reporting.
   The head takes its width from `len(learning_map_inv)`, so the 4-way task is
   one config edit away. `content` must sum to 1.0 (it becomes a loss weight) and
   the merged positive prior is the **sum** of both sources, 0.000244 (void) +
   0.140968 (measured snow) = 0.141212 — the simulator labels 8.6–11.7 % of
   points, so the old snow = 0.10 placeholder was an underestimate.
4. **Simulated snow is injected onto real geometry, and the ground truth IS the
   injected label.** Nothing depends on lidarseg class 0, which the devkit
   treats as void and which is only 0.057 % of points.
5. **Only keyframes are used** (`is_key_frame` **and** `samples/LIDAR_TOP/`),
   paired with the previous keyframe in the same scene (~0.5 s gap). Sweeps are
   not annotated, and every camera channel is also `is_key_frame`, so the channel
   filter is load-bearing.
6. **A lossless difference sidecar** (`.snow.npz`, ~13 % of a float32 copy, ~52 KB
   per keyframe) instead of duplicating the 26 GB of scans. It is bit-exact
   because the simulator writes integer intensities and the original points of
   non-replaced rows are recovered by index; replaced rows store their exact xyz
   (the position scaling is not invertible). Placement was decided by **compute**,
   not disk: `augment()` is ~22 s/scan, so on-the-fly augmentation would dominate
   training.
7. **The stored `ring` column is authoritative** (`ring == i % 32`), not a
   nearest-angle classifier, which disagreed on 26.6 % of points.
8. **HDL-32E calibration is generated** by `tools/make_sensor_calib.py`
   (`config/snowfall/`), because no per-laser HDL-32E yaml is published. The
   nominal elevations were confirmed to 0.26° against per-ring modal angles on
   real keyframes. `only_camera_fov=False` keeps the 360° lidar complete, so the
   camera extrinsics in that file are never used at runtime.
9. **Five vendored bug fixes** carry `# vendored fix:` comments: an sklearn
   rename (`squared_loss` → `squared_error`), an inverted ground-plane normal in
   BOTH fallback branches, a numpy≥1.25 `np.where` unpack in
   `estimate_laser_parameters`, a missing RANSAC `random_state` (runs differed by
   ~250 points), and an empty-ground `np.polyfit` crash. Each was invisible
   upstream because SeeingThroughFog's scenes never triggered it.
10. **One independent particle disk per channel**, seeded per channel, instead of
    upstream's shared disk shuffled by an unseeded global RNG — reproducible, and
    no vertical streaks.
11. **DROR is the baseline**, and it takes the same `--snowfall-dir`, so baseline
    and model are scored on the identical augmented cloud.
12. **`--weather` reports scene buckets** from `scene.json` descriptions, always
    computed over the full split. On real nuScenes `snow` matches 0 scenes and is
    skipped with a notice; `severe` reduces to the 165 rain/wet scenes.
13. **Radar is optional and APPENDED.** Two extra channels (RCS, radial
    velocity) rasterised into the same 32x1024 grid, behind
    `dataset.sensor.use_radar`. They are appended, not inserted, so
    `img_means`/`img_stds` grow by two trailing entries and indices 0–4 keep
    their meaning; the model then selects channels by explicit index rather than
    a positional slice. The lidar validity mask is applied to the lidar channels
    only — masking radar with it would erase exactly the cells radar alone can
    fill. Velocities are rotated, never translated. Off by default, so the
    historical 5-channel tensor and its parameter count (570180) are unchanged.

### SnowyKITTI-dataset (original):

[Download](https://www.dropbox.com/s/o3r654cdzfl405d/snowyKITTI.zip?dl=0)


### Train:
```
# nuScenes-lidarseg (default)
cd networks
./train.sh -d /path/to/nuscenes/ -a fourdenoisenet.yml -l /your/log/folder/ -c 0

# snowyKITTI (original paper setup)
cd networks
./train.sh -d root/snowyKITTI/dataset/ -a fourdenoisenet-snowykitti.yml -l /your/log/folder/ -c 0
```
(`-a` is relative to `networks/`; `-d` and `-l` may be given relative to your shell
cwd. `-c` selects the GPU.)

### Infer (snowyKITTI pretrained model -m root/logs/2023-1-17-08:49/):
```
cd networks/train/tasks/semantic
python3 infer.py -d /path/to/nuscenes/ -m /path/to/log/folder/ -l /your/predictions/folder/ -s valid
(-s = split: train, valid or test)

# snowyKITTI
python3 infer.py -d root/toy_snowyKITTI/dataset/ -m root/logs/2023-1-17-08:49/ -l /your/predictions/folder/ -s test
```

### Evaluate:
```
cd networks/train/tasks/semantic
python3 evaluate_iou.py -d /path/to/nuscenes/ -p /your/predictions/folder/ -s valid
(-s = split;  -dc defaults to config/labels/nuscenes-lidarseg.yaml)

# weather-restricted view of the same trained model
# (`rain` and `severe` work; `snow` matches 0 real scenes and is skipped)
python3 evaluate_iou.py -d /path/to/nuscenes/ -p /your/predictions/folder/ -s valid --weather rain

# snowyKITTI
python3 evaluate_iou.py -d root/toy_snowyKITTI/dataset/ -p /your/predictions/folder/ -s test \
    -dc root/networks/train/tasks/semantic/config/labels/snowy-kitti.yaml
```

### Visualize:
```
cd utils
python3 visualize.py -d /path/to/nuscenes/ -p /your/predictions/folder/ -s scene-0003
(-s = scene name for nuScenes, e.g. 22 for snowyKITTI)

# snowyKITTI
python3 visualize.py -d root/toy_snowyKITTI/dataset/ -c root/networks/train/tasks/semantic/config/labels/snowy-kitti.yaml -p /your/predictions/folder/ -s 22
```
The visualizer shows ground-truth and predicted labels in the same colours
(predictions are stored in the dataset's own class ids, so the config colour map
applies to both).

### Tests:

```bash
# any interpreter with numpy + pyyaml (the nix devshell qualifies)
python3 tools/tests/run_all.py                 # all groups
python3 tools/tests/run_all.py encoding dror   # a subset
```

Fifteen groups run on a numpy-backed torch stub plus a synthetic
nuScenes-lidarseg corpus, so they need neither the dataset nor a torch install.
Four of them (`snowfall_ground`, `snowfall_sidecar`, `snowfall_real_scene`,
`radar_pipeline`) additionally exercise the real simulator or the overlay tool
(the snow ones over real keyframes); those need scikit-learn/tqdm/matplotlib and
self-skip when they are missing — point at an interpreter that has them with
`FOURDENOISE_SIM_PYTHON=/path/to/python3`. `real_data` runs against the **actual
download** and self-skips (exit 0) when it is absent — point it at a copy with
`FOURDENOISE_NUSCENES=/path/to/nuScenes`. It is the test that catches the class
of bug the synthetic fixture hid (see below).

The suite is run most usefully from an environment that has everything (the nix
devshell plus scikit-learn; see **Environment**):

```bash
FOURDENOISE_TESTDIR=/tmp/ftsnow \
FOURDENOISE_SIM_PYTHON="$(command -v python3)" \
python3 tools/tests/run_all.py
```

It covers the raw↔xentropy encoding contract, `infer.py`'s write path, the
parser/trainer wiring and class weights, DROR behaviour preservation against the
original inner loop, the `--weather` filter, the snowfall sidecar round trip and
its use by the parser, the DROR-on-synthetic-snow timing/scoring path, the radar
decoder/transform/projection (cell-for-cell against `LaserScan`, the overlay
verdict, and a real-torch forward pass both with and without the extra
channels), and static guards against the silent regressions this migration fixed
(sensor resolution, DROR's projection input, repo-root-anchored config defaults,
the lidarseg path in the shell drivers, the sidecar pair rule, resumable
training, and the radar channel layout/mask/selection rules). Everything is
written under `$FOURDENOISE_TESTDIR` (default `/tmp/fourdenoise_nusc_tests`).

The radar forward-pass check needs a torch interpreter. It probes
`FOURDENOISE_TORCH_PYTHON`, then `FOURDENOISE_PYTHON`, then the repo's own nix
devshell env, and **skips while still passing** when it finds none, so the
numpy-only suite stays usable.

> **Why `real_data` exists.** The first version of `Layout` reconstructed scan and
> label paths from the sample token. The synthetic fixture (written by the same
> codebase) happened to use token-shaped filenames, so every test passed while
> real evaluation silently evaluated **nothing** and exited 0. Real nuScenes names
> scans `<log>__LIDAR_TOP__<timestamp>.pcd.bin` and stores lidarseg flat as
> `lidarseg/<version>/<sample_data_token>_lidarseg.bin`. The fixture was changed to
> match reality and `real_data` now asserts against the real files.

The calibration constants (`content`, `max_points`, `img_means`/`img_stds`) are
filled from measured real data; TODO.md's **Remaining before real training**
records their provenance and the two unresolved premises (no snow in nuScenes;
lidarseg class 0 is the void/ignore label, not weather noise).

Thanks to [SalsaNext](https://github.com/TiagoCortinhal/SalsaNext) for providing some of the code! 
