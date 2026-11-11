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
model, mapped onto a **4-wide** softmax head: `0` = unlabelled/ignored,
`1` = clean (raw 1..31), `2` = noise (raw 0), `3` = snow (raw 32, **synthetic** —
see the snowfall section below). Without simulated snow the 4th class is simply
never present, so plain nuScenes training is unaffected.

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
reference [12]). The injected points get their own raw id **32**, which is why
the head is 4-wide: real lidarseg void (raw 0) and simulated snow stay
separately measurable.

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
python3 tools/run_snowfall_pipeline.sh --root <nuScenes root> --train-only

# 3. score against the AUGMENTED ground truth -- without --snowfall-dir a
#    snow-trained prediction is scored against CLEAN labels and the snow class
#    can only ever be 0.
cd networks/train/tasks/semantic
python3 infer.py -d <root> -m <log dir> -l <pred dir> -s valid
python3 evaluate_iou.py -d <root> -p <pred dir> -s valid --snowfall-dir <repo>/snowfall
```

A sidecar stores only the *difference* the simulator applied, bit-exactly, at
~13 % of a float32 copy (~52 KB per keyframe, so ~3.3 GB for the whole split).
The BASELINE (`DROR_infer.py`) takes the same `--snowfall-dir` flag and runs on
the same augmented cloud, so the two are comparable. Use `tools/wait_and_train.sh`
for an unattended convert-then-train run; it refuses to train when the conversion
is incomplete.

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

## Environment

There is no system `python3` here, and real PyTorch is installed outside nix.
Two interpreters are used:

```bash
# numpy + pyyaml only -- enough for the configs, the tests, the visualiser and
# the evaluation scripts (no torch needed for any of those).
NUMPY_PY=/nix/store/ghnwx7w1ma6ar6kpwsgva7ksbyfq221q-python3-3.12.14-env/bin/python3

# numpy + scipy + scikit-learn + tqdm + matplotlib -- needed by the SNOWFALL
# SIMULATOR (wet_ground/planes.py imports sklearn).
SIM_PY=/nix/store/5197j874csn08av01rp2khfp81jyxgch-python3-3.12.14-env/bin/python3

# real torch 2.10.0+xpu, unpacked from the wheel + the oneAPI runtime libs.
# ORDER MATTERS: export the dep interpreter FIRST -- torch_env.sh puts its bin
# directory on PATH, so exporting afterwards is too late and `python3` is left
# unresolvable (there is no system python in this environment).
export FOURDENOISE_DEP_PY=/nix/store/xban8qn3p979packimml60dv6y02m3x9-python3-3.12.14-env/bin/python3
source tools/torch_env.sh          # exports PYTHONPATH / LD_LIBRARY_PATH / PATH
python3 -c 'import torch, cv2, tensorboard; print(torch.__version__, cv2.__version__)'
# -> 2.10.0+xpu 4.13.0 <class 'bool'> False   (the trailing False is
#    torch.xpu.is_available(): this box has no GPU, so it trains on CPU)
```

`tools/torch_env.sh` downloads the XPU wheel on first use (~790 MB) into
`$FOURDENOISE_TORCH_DIR` (default `/tmp/td/ext`) and resolves the oneAPI and
libstdc++ store paths by glob (they move between nixpkgs revisions). It only
guarantees that `import torch` works. **This machine has no GPU** (`/dev/dri` is
absent), so `torch.xpu.is_available()` is `False` and everything runs on CPU.

Every stage also needs `cv2` (the parser) and `tensorboard` (the logger) — both
come from `FOURDENOISE_DEP_PY`, which is why that export is in the same block.

## Running it end to end

One driver does convert-then-train:

```bash
cd /home/mitch/development/phd/4DenoiseNet
bash tools/run_snowfall_pipeline.sh --root /run/media/mitch/<disk>/nuScenes
```

Flags: `--root` (required), `--out` (default `<repo>/snowfall`), `--jobs` (12),
`--epochs` (10), `--convert-only`, `--train-only`, `--skip-convert-if-done`,
`--scene NAME` (repeatable; forces the pilot split), `--limit N`. Env overrides:
`FOURDENOISE_ROOT`, `FOURDENOISE_OUT`, `FOURDENOISE_JOBS`, `FOURDENOISE_EPOCHS`,
`FOURDENOISE_VERSION`, `FOURDENOISE_SIM_PYTHON`, `FOURDENOISE_TRAIN_WORKERS`.

> ⚠️ **By default the driver deletes `<repo>/snowfall` before converting.**
> Sidecars are only valid for the code that wrote them, so a stale tree would be
> silently wrong. Do not run the bare driver over a conversion that is already in
> progress — use `--train-only`, or restart from scratch on purpose. The delete
> is guarded: it refuses short paths, `$REPO`, `$ROOT`, `$HOME`, and any
> directory that does not look like a snowfall output tree.

For the unattended version (what a night-long run should use):

```bash
setsid nohup bash tools/wait_and_train.sh >/dev/null 2>&1 < /dev/null &
tail -f logs/pipeline/wait_and_train.log          # watch it
```

`tools/wait_and_train.sh` waits for an in-flight converter, **resumes** the
converter if it died short of the keyframe count (`process_one` skips keyframes
that already have both output files, so a resume is cheap; bounded to 5 attempts
and it stops as soon as an attempt makes no progress), prints the conversion
report, **refuses to train on fewer than 20000 sidecars**, and then calls the
driver with `--train-only` so nothing is deleted.

Monitoring:

```bash
pgrep -af make_snowfall_nuscenes | head -3            # converter alive?
find snowfall/snowfall -name '*.snow.npz' | wc -l     # progress, of 34149
tail -f logs/pipeline/<stamp>.log                     # driver log
nvidia-smi 2>/dev/null; uptime                        # (no GPU here; CPU load)
```

### What it costs (measured on the real download, this CPU box)

| stage | measured | full split |
|---|---|---|
| snowfall converter | 1.7 s/scan, 12 jobs, ~18.6 GB RSS | ~13 h for 34149 keyframes |
| trainer | 0.85–0.9 s/step, ~8 GB peak RSS | ~4.5–6.5 h per epoch |
| full run | | **~45–65 h** (10 epochs, 28130 train + 6019 valid) |

So a full 10-epoch run is a 2–3 day job, not an overnight one. To get a signal
faster, lower `--epochs` or train on a scene subset: one epoch on two scenes
already reaches **snow IoU 0.459**. `SNOWFALL_THREADS=1` is **required** on the
converter (each worker process otherwise spawns 16 numpy threads and exhausts
RAM); the driver sets it for you.

### Resuming a run

The trainer checkpoints per epoch, so an interrupted 45-hour run resumes with
`-p <log dir>` (point `-ac`/`-dc` at that same log dir's copies):

```bash
cd networks/train/tasks/semantic
LOGDIR=<repo>/logs/pipeline/<stamp>-run/log/logs/<stamp>snowfall
python3 train.py -d <root> -ac "$LOGDIR/arch_cfg.yaml" -dc "$LOGDIR/data_cfg.yaml" \
    -p "$LOGDIR"
```

`-p <log dir>` is what resumes: it sets the output directory to that folder (so
no new timestamped folder is made, and `train.py` will not re-copy the configs
onto themselves) and loads `FourDenoiseNet` plus the optimizer/scheduler state
from it, continuing at the next epoch. The trainer's real output directory is the
**nested** `<run>/log/logs/<stamp>snowfall/` — that is what both `-p` and
`infer.py -m` must be given.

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
3. **A 4-wide head: `0` ignored, `1` clean, `2` noise, `3` snow (raw 32).**
   Real lidarseg void (raw 0) and simulated snow get separate ids, so both stay
   measurable; the head widens automatically from `len(learning_map_inv)`. Plain
   nuScenes training is unaffected because raw 32 never occurs there. `content`
   must still sum to 1.0 (it is normalised to a loss weight), and snow = 0.10 is
   measured, not guessed — the simulator labels 8.6–11.7 % of points.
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
# interpreter with numpy + pyyaml
PY=/nix/store/ghnwx7w1ma6ar6kpwsgva7ksbyfq221q-python3-3.12.14-env/bin/python3
$PY tools/tests/run_all.py                 # all groups
$PY tools/tests/run_all.py encoding dror    # a subset
```

Thirteen groups (all 13 pass) run on a numpy-backed torch stub plus a synthetic nuScenes-lidarseg
corpus, so they need neither the dataset nor a torch install. Two of them
(`snowfall_ground`, `snowfall_sidecar`) additionally exercise the real simulator
and a third (`snowfall_real_scene`) drives it over a few real keyframes; those
need the sklearn interpreter and self-skip when it is missing — point at it with
`FOURDENOISE_SIM_PYTHON=/path/to/sim/python`. `real_data` runs against the
**actual download** and self-skips (exit 0) when it is absent — point it at a copy
with `FOURDENOISE_NUSCENES=/path/to/nuScenes`. It is the test that catches the
class of bug the synthetic fixture hid (see below).

The suite is run most usefully as:

```bash
FOURDENOISE_TESTDIR=/tmp/ftsnow \
FOURDENOISE_SIM_PYTHON=/nix/store/5197j874csn08av01rp2khfp81jyxgch-python3-3.12.14-env/bin/python3 \
/nix/store/ghnwx7w1ma6ar6kpwsgva7ksbyfq221q-python3-3.12.14-env/bin/python3 \
tools/tests/run_all.py
```

It covers the raw↔xentropy encoding contract, `infer.py`'s write path, the
parser/trainer wiring and class weights, DROR behaviour preservation against the
original inner loop, the `--weather` filter, the snowfall sidecar round trip and
its use by the parser, the DROR-on-synthetic-snow timing/scoring path, and static
guards against the silent regressions this migration fixed (sensor resolution,
DROR's projection input, repo-root-anchored config defaults, the lidarseg path in
the shell drivers, the sidecar pair rule, and resumable training). Everything is
written under `$FOURDENOISE_TESTDIR` (default `/tmp/fourdenoise_nusc_tests`).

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
