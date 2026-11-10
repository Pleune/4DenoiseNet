# Vendored third-party code

Both directories below are **partial vendored copies** of upstream repositories,
imported with `git subtree`, so the upstream commit history is preserved and
`git subtree pull` can bring in newer revisions. They are *not* submodules:
`git submodule status` is empty here.

Only the code needed to corrupt / augment LiDAR point clouds is vendored. The
rest of each upstream repository (demos, GUIs, configs, datasets, weights) is
deliberately absent — see *What was left out* below.

## `LiDAR_snow_sim` — synthetic snowfall and wet ground

* Upstream: https://github.com/SysCV/LiDAR_snow_sim
* Imported from: `git subtree split -P tools` of commit
  `af376b3abcb31df6a02cd724be96418525dd8ed8`
* Imported with: `git subtree add --prefix=third_party/LiDAR_snow_sim <split-branch>`
* Licence: **CC BY-NC 4.0** (`tools/` files carry
  `__license__ = "CC BY-NC 4.0 ..."`; see `../../../LICENCE.md` for this repo's
  MIT terms, which do **not** apply to this directory)

Paper: *LiDAR Snowfall Simulation for Robust 3D Object Detection*, Hahner et al.,
CVPR 2022 (oral), https://arxiv.org/abs/2203.15118 — cited as reference [12] of
the original 4DenoiseNet paper, whose SnowyKITTI labels were produced by this
kind of simulation.

Vendored files (upstream path → here):

| Upstream | Here | Role |
|---|---|---|
| `tools/snowfall/simulation.py` | `snowfall/simulation.py` | main snowfall model: `augment()`, `process_single_channel()`, beam/particle occlusion geometry |
| `tools/snowfall/geometry.py` | `snowfall/geometry.py` | tangent/angle geometry helpers used by the model |
| `tools/snowfall/sampling.py` | `snowfall/sampling.py` | samples snowflake particle disks; writes them to `~/Downloads/snowflakes` |
| `tools/snowfall/precompute.py` | `snowfall/precompute.py` | driver that applies the model over a whole split |
| `tools/wet_ground/*.py` | `wet_ground/*.py` | wet-ground / laser-parameter estimation used by `augment()` |

### The annotation it produces

`augment(pc, particle_file_prefix, beam_divergence, ...)` takes an N-by-5
`(x, y, z, intensity, channel)` array and returns `(stats, aug_pc)`. The fifth
column is the per-point label:

| value | meaning |
|---|---|
| `0` | unaffected |
| `1` | attenuated — intensity reduced, position kept |
| `2` | replaced by a snowflake — position scaled toward the sensor |

## `OpenPCDet` — KITTI-style calibration reader

* Upstream: https://github.com/MartinHahner/OpenPCDet
* Imported from: `git subtree split -P pcdet/utils` of commit
  `0b8c57e321751b4712c233d008c8cbbed06419f5` (the revision `LiDAR_snow_sim`
  pinned as a submodule); the split tip is `857f1be085d50a30b4bc057f76446d2c11c3fdad`
  and carries the full 32-commit ancestry of upstream's `pcdet/utils`
* Licence: Apache-2.0

Only two of the ten files are kept, **flattened** out of upstream's `pcdet/utils/`
into this directory (the directory-per-package level is dropped because nothing
else from `pcdet` is vendored — a follow-up commit does the trim, exactly as for
`LiDAR_snow_sim`):

| Upstream | Here |
|---|---|
| `pcdet/utils/calibration_kitti.py` | `calibration_kitti.py` |
| `pcdet/utils/__init__.py` (empty) | `__init__.py` (empty) |

`simulation.py` imports this **at module scope**, but only *uses* it inside
`augment(..., only_camera_fov=True)` (`snowfall/simulation.py`, around line 533),
where it clips the cloud to a forward-facing camera FOV. nuScenes' LIDAR_TOP is
360°, so callers should pass `only_camera_fov=False`; the dependency then does
nothing but must still import cleanly. `calibration_kitti.py` is numpy-only.

## Import-path fixes applied after import

Upstream ran these files as scripts from its repository root, so they referred to
`tools.snowfall.*`, `tools.wet_ground.*` and `lib.OpenPCDet.pcdet.utils.*`. Since
only part of the tree is vendored, three files needed their imports rewritten:

* `snowfall/simulation.py` — added a small bootstrap that prepends
  `third_party/LiDAR_snow_sim` and `third_party` to `sys.path`, then imports
  `OpenPCDet.calibration_kitti`, `snowfall.geometry`, `wet_ground.planes`,
  `wet_ground.augmentation`.
* `snowfall/precompute.py` — same bootstrap; imports `snowfall.simulation`,
  `snowfall.sampling`, `OpenPCDet.calibration_kitti`.
* `wet_ground/augmentation.py` — upstream's `try: from utils import ...` /
  `except ModuleNotFoundError: from tools.wet_ground...` fallback was replaced
  with the plain `from wet_ground....` form.

Nothing else in the vendored files was modified.

## What was left out

From `LiDAR_snow_sim`: `pointcloud_viewer.py` (PyQt GUI, 122 KB), `teaser.gif`
(6.6 MB), `calib/`, `splits/`, and the entire `lib/` submodule tree
(`OpenPCDet` at full size, `LiDAR_fog_sim`, `cadc_devkit`, `LISA`, `pa_aug`) —
those exist for the GUI and for upstream's SeeingThroughFog workflow.
`lib/LiDAR_fog_sim` was not needed: the snowfall and wet-ground models are
self-contained in `tools/`.

From `OpenPCDet`: the other eight `pcdet/utils/*.py` modules, `pcdet/` model and
dataset code, `tools/`, `data/dense/pkl/*.pkl` (110 MB of cached infos), and the
rest of the repository.

## Running it

Needs `numpy`, `scipy`, `matplotlib`, `scikit-learn` (`RANSACRegressor`, used by
`wet_ground/planes.py`) and `tqdm`. It is **not** on the test path:
`tools/tests/` runs on numpy alone and does not import `third_party/`.

`sampling.py` is a long precompute job that writes particle disks to
`~/Downloads/snowflakes` (hardcoded `SAVE_DIR`). `precompute.py` additionally
hardcodes upstream's SeeingThroughFog paths (`LIDAR_FOLDER`, `SPLIT_FOLDER`) and
its HDL-64 calibration; those must be adapted before it can drive nuScenes'
HDL-32E.
