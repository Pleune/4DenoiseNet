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

```
# 1. convert (writes <repo>/snowfall/<scene>/<token>.snow.{npz,labels.bin})
#    ~1.5 s/scan over 12 processes; 34149 keyframes is hours, so run it in the
#    background.
python3 tools/make_snowfall_nuscenes.py \
    --root <nuScenes root> --out-root <repo>/snowfall --version v1.0-trainval \
    --cache-dir <repo>/tools/.cache/snowfall_particles --jobs 12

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
~13 % of a float32 copy. The BASELINE (`DROR_infer.py`) takes the same
`--snowfall-dir` flag and runs on the same augmented cloud, so the two are
comparable. Use `tools/wait_and_train.sh` for an unattended
convert-then-train run; it refuses to train when the conversion is incomplete.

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

Seven groups run on a numpy-backed torch stub plus a synthetic nuScenes-lidarseg
corpus, so they need neither the dataset nor a torch install. The eighth,
`real_data`, runs against the **actual download** and self-skips (exit 0) when it
is absent — point it at a copy with `FOURDENOISE_NUSCENES=/path/to/nuScenes`. It
is the test that catches the class of bug the synthetic fixture hid (see below).

They cover the raw↔xentropy encoding contract, `infer.py`'s write path, the
parser/trainer wiring and class weights, DROR behaviour preservation against the
original inner loop, the `--weather` filter, and static guards against the silent
regressions this migration fixed. Everything is written under
`$FOURDENOISE_TESTDIR` (default `/tmp/fourdenoise_nusc_tests`).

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
