#!/usr/bin/env python3
"""Parser-contract test for MAN TruckScenes, run against REAL data on CPU.

The point of this test is the TRAINING CONTRACT, not the geometry: the TruckScenes
parser must hand ``modules/trainer.py`` exactly what the nuScenes parser hands it
(16 fields, or 17 with a radar vector in ``radar_mode: end``), on the arch's
64 x 1920 grid, with labels that land inside the xentropy class space, and with
radar behaviour identical to the nuScenes path for ``use_radar`` /
``radar_mode`` / ``radar_empty`` / ``radar_shuffle``.

Everything is CPU-only and the whole file SKIPS (exit 0) when the data is not on
the machine, mirroring tools/tests/test_truckscenes_real.py:

  TRUCKSCENES_ROOT      TruckScenes root (default /mnt/TruckScenes/man-truckscenes)
  TRUCKSCENES_SNOWFALL  mirror holding <mirror>/snowfall/<scene>/<token>.snow.npz
                        + .snow.labels.bin (default /home/mitch/truck_snow)
  TRUCKSCENES_VERSION   release dir (default v1.2-trainval)

Only a PILOT split of at most 3 scenes -- the ones that actually have sidecars --
is ever instantiated, so nothing walks the 23,902-keyframe split.  One parsed
metadata database is shared by every dataset built here: v1.2-trainval costs
~7.7 GB and ~22 s per instance, so building the ablation variants without
``files_cfg['metadata']`` would swap the box.
"""

import json
import os
import sys

import numpy as np
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SEMANTIC = os.path.join(REPO, "networks", "train", "tasks", "semantic")
sys.path.insert(0, SEMANTIC)

ENV_ROOT = "TRUCKSCENES_ROOT"
ENV_SNOW = "TRUCKSCENES_SNOWFALL"
VERSION = os.environ.get("TRUCKSCENES_VERSION", "v1.2-trainval")
LABELS_CFG = os.path.join(REPO, "config", "labels",
                          "mantruckscenes-snowfall.yaml")
SPLIT_JSON = os.path.join(REPO, "config", "labels", "mantruckscenes_splits.json")
NUSCENES_CFG = os.path.join(REPO, "config", "labels", "nuscenes-lidarseg.yaml")
IMAGE_H, IMAGE_W = 64, 1920
MAX_POINTS = 100000
FAILED = []


def check(fn):
  """Run one assertion bundle, recording a failure instead of aborting."""
  try:
    fn()
  except Exception as exc:                     # noqa: BLE001 - test harness
    import traceback

    FAILED.append("{}: {}".format(type(exc).__name__, exc))
    print("  FAIL {}".format(exc))
    traceback.print_exc()


def find_root():
  if os.environ.get(ENV_ROOT):
    cand = os.environ[ENV_ROOT]
    return cand if os.path.isdir(os.path.join(cand, VERSION)) else None
  for cand in ("/mnt/TruckScenes/man-truckscenes",
               "/run/media/mitch/TruckScenes/man-truckscenes",
               os.path.expanduser("~/data/truckscenes")):
    if os.path.isdir(os.path.join(cand, VERSION)):
      return cand
  return None


def find_mirror(root):
  """A directory holding ``snowfall/<scene>/<token>.snow.npz`` + labels."""
  cands = []
  if os.environ.get(ENV_SNOW):
    cands.append(os.environ[ENV_SNOW])
  cands += ["/home/mitch/truck_snow", os.path.join(root, "truck_snow")]
  for cand in cands:
    tree = os.path.join(cand, "snowfall")
    if not os.path.isdir(tree):
      continue
    for scene in sorted(os.listdir(tree)):
      entries = os.listdir(os.path.join(tree, scene))
      if any(e.endswith(".snow.npz") for e in entries) and any(
          e.endswith(".snow.labels.bin") for e in entries):
        return cand
  return None


def pilot_scenes(mirror, limit=3):
  tree = os.path.join(mirror, "snowfall")
  out = []
  for scene in sorted(os.listdir(tree)):
    entries = os.listdir(os.path.join(tree, scene))
    pairs = sum(1 for e in entries if e.endswith(".snow.npz")
                and e.replace(".snow.npz", ".snow.labels.bin") in entries)
    if pairs:
      out.append(scene)
    if len(out) >= limit:
      break
  return out


def main():
  import yaml
  from dataset.mantruckscenes import parser as mp
  from dataset.mantruckscenes import radar_image as ts_radar
  from dataset.mantruckscenes import ts_image as ts_img
  from dataset.nuscenes import radar as nusc_radar
  from tasks.semantic.modules.trainer import split_batch

  root = find_root()
  if not root:
    print("SKIP: no TruckScenes {} (set {} to a root)".format(VERSION, ENV_ROOT))
    return 0
  mirror = find_mirror(root)
  if not mirror:
    print("SKIP: no snowfall mirror (set {} to a dir holding "
          "snowfall/<scene>/*.snow.npz)".format(ENV_SNOW))
    return 0
  scenes = pilot_scenes(mirror)
  if not scenes:
    print("SKIP: {} has no scene with a complete sidecar pair".format(mirror))
    return 0
  print("TruckScenes root :", root)
  print("snowfall mirror  :", mirror)
  print("pilot scenes     :", scenes)

  cfg = yaml.safe_load(open(LABELS_CFG))
  nusc = yaml.safe_load(open(NUSCENES_CFG))
  files = dict(cfg["files"])
  files["version"] = VERSION
  files["snowfall_dir"] = mirror              # the pilot mirror, not the cfg default
  # The trainer hands the parser the sensor from the ARCH config, so build the
  # arch-equivalent sensor here: the TruckScenes grid (tools/tests/
  # test_truckscenes_registration.py measured 64 x 1920 at +/-45 deg) with
  # means 0 / stds 1 so a zero-filled radar channel must read 0 rather than some
  # dataset-specific constant.  Production constants are written by
  # tools/make_run_configs.py and are not this test's concern.
  sensor = dict(cfg["sensor"])
  sensor.update({"img_prop": {"height": IMAGE_H, "width": IMAGE_W},
                 "fov_up": ts_img.FOV_UP, "fov_down": ts_img.FOV_DOWN,
                 "img_means": [0.0] * 7, "img_stds": [1.0] * 7,
                 "use_radar": True, "radar_mode": "image"})

  from dataset.mantruckscenes import metadata as ts_meta
  meta = ts_meta.TruckScenes(dataroot=root, version=VERSION)
  files["metadata"] = meta                    # shared, see module docstring

  def dataset(**extra):
    s = dict(sensor)
    s.update(extra)
    return mp.TruckScenes(root=root, scenes=scenes, labels=cfg["labels"],
                          color_map=cfg["color_map"],
                          learning_map=cfg["learning_map"],
                          learning_map_inv=cfg["learning_map_inv"],
                          sensor=s, version=VERSION, files_cfg=dict(files),
                          gt=True)

  # ---------------------------------------------------------------- config
  def check_configs():
    assert cfg["name"] == "mantruckscenes", cfg["name"]
    assert cfg["version"] == VERSION, cfg["version"]
    assert cfg["files"]["snowfall_dir"], cfg["files"].get("snowfall_dir")
    assert cfg["files"]["lidar_channel"] == "LIDAR_TOP_FRONT"
    assert cfg["files"]["label_dtype"] == "uint8"
    assert cfg["files"]["split_file"] == os.path.relpath(SPLIT_JSON, REPO), \
        cfg["files"]["split_file"]
    # The CLASS SPACE must be identical to nuScenes -- same label list, same
    # colour map, both directions of the remap.  `content` is deliberately NOT
    # compared: it is a per-dataset pixel-frequency prior, and TruckScenes snow
    # covers 1.4% of pixels where nuScenes' augmented config says 16.5%.
    for key in ("labels", "color_map", "learning_map", "learning_map_inv"):
      assert cfg[key] == nusc[key], "class space differs for {}".format(key)
    assert cfg["learning_map"][32] == 2 and cfg["learning_map"][1] == 1
    assert abs(cfg["content"][32] - 0.014109) < 1e-4 and \
        abs(cfg["content"][1] - 0.985891) < 1e-4, cfg["content"]
    assert cfg["content"][255] == 0.0, cfg["content"]
    # The radar channel NAMES tools/make_run_configs.py writes must be the ones
    # the loader indexes.  dataset/mantruckscenes/parser.py::_build_radar_index
    # SKIPS a channel the metadata bucket does not carry, so a wrong name raises
    # nothing: it indexes 0 keyframes and a --radar run trains on zero-filled
    # radar channels while its config looks like a real radar run.  The metadata
    # module owns the list, and the run config must agree with it.
    sys.path.insert(0, os.path.join(REPO, "tools"))
    import make_run_configs as mrc
    from dataset.mantruckscenes.metadata import RADAR_CHANNELS as META_CH
    profile = mrc.DATASET_PROFILES["mantruckscenes"]
    assert list(profile["sensor"]["radar_channels"]) == list(META_CH), \
        (profile["sensor"]["radar_channels"], list(META_CH))
    assert profile.get("radar_channels_module") == "dataset.mantruckscenes.metadata", \
        profile.get("radar_channels_module")
    assert list(sensor.get("radar_channels", META_CH)) == list(META_CH), \
        sensor.get("radar_channels")
    splits = json.load(open(SPLIT_JSON))
    train, valid = splits["train"], splits["valid"]
    assert len(train) > 0 and len(valid) > 0, (len(train), len(valid))
    assert train == sorted(train), "train list must be sorted"
    assert not (set(train) & set(valid)), "train/valid overlap"
    print("  splits {} train / {} valid, class space == nuscenes"
          .format(len(train), len(valid)))
  check(check_configs)

  # ------------------------------------------------------- sizes / determinism
  def check_sizes():
    p1 = mp.Parser(root=root, train_sequences=scenes, valid_sequences=scenes,
                   test_sequences=[], split="train", labels=cfg["labels"],
                   color_map=cfg["color_map"],
                   learning_map=cfg["learning_map"],
                   learning_map_inv=cfg["learning_map_inv"],
                   sensor=sensor, max_points=MAX_POINTS, batch_size=1,
                   workers=0, gt=True, files=dict(files))
    p2 = mp.Parser(root=root, train_sequences=scenes, valid_sequences=scenes,
                   test_sequences=[], split="train", labels=cfg["labels"],
                   color_map=cfg["color_map"],
                   learning_map=cfg["learning_map"],
                   learning_map_inv=cfg["learning_map_inv"],
                   sensor=sensor, max_points=MAX_POINTS, batch_size=1,
                   workers=0, gt=True, files=dict(files))
    assert p1.get_train_size() > 0, p1.get_train_size()
    assert p1.get_valid_size() > 0, p1.get_valid_size()
    assert p1.get_train_size() == p2.get_train_size()
    assert p1.get_valid_size() == p2.get_valid_size()
    assert p1.get_n_classes() == len(cfg["learning_map_inv"]), \
        p1.get_n_classes()
    # 4DenoiseNet's nuscenes-snowfall space is 3 xentropy classes: 0 unlabelled,
    # 1 clean, 2 noise; raw 32 (snow) folds into 2 and raw 1 into 1.
    assert p1.get_n_classes() == 3, p1.get_n_classes()
    for api in ("get_original_class_string", "get_xentropy_class_string",
                "to_original", "to_xentropy", "to_color"):
      assert callable(getattr(p1, api, None)), api
    print("  sizes {} train / {} valid, deterministic, {} classes"
          .format(p1.get_train_size(), p1.get_valid_size(),
                  p1.get_n_classes()))
    return p1
  parser = check(check_sizes) or None
  if parser is None:
    parser = mp.Parser(root=root, train_sequences=scenes, valid_sequences=scenes,
                       test_sequences=[], split="train", labels=cfg["labels"],
                       color_map=cfg["color_map"],
                       learning_map=cfg["learning_map"],
                       learning_map_inv=cfg["learning_map_inv"],
                       sensor=sensor, max_points=MAX_POINTS, batch_size=1,
                       workers=0, gt=True, files=dict(files))
  ds = parser.valid_dataset

  # ---------------------------------------------------------- batch contract
  def check_batch():
    batch = parser.get_train_batch()
    assert len(batch) == 16, len(batch)
    in_vol, pre_in_vol, proj_mask, proj_labels, path_seq, path_name, radar, \
        radar_motion = split_batch(batch)
    assert radar is None, "image mode must not emit a 17th radar vector"
    assert radar_motion is None, \
        "no motion plane when sensor.radar_motion is off (test_radar_motion covers the plane)"
    assert in_vol.shape == (1, 7, IMAGE_H, IMAGE_W), in_vol.shape
    # The pre-frame is stacked radar-free on purpose (dataset/nuscenes/parser.py
    # :1364 stacks it with with_radar=False because forward() only reads the
    # geometry channels from it), so it is 5 channels deep, not 7.
    assert pre_in_vol.shape == (1, 5, IMAGE_H, IMAGE_W), pre_in_vol.shape
    assert proj_mask.shape == (1, IMAGE_H, IMAGE_W), proj_mask.shape
    assert proj_labels.shape == (1, IMAGE_H, IMAGE_W), proj_labels.shape
    assert batch[4].shape == (1, MAX_POINTS), batch[4].shape
    seq = path_seq[0] if isinstance(path_seq, (list, tuple)) else path_seq
    name = path_name[0] if isinstance(path_name, (list, tuple)) else path_name
    assert seq in scenes and name.endswith(".label"), (seq, name)
    assert float(proj_mask.sum()) > 0, "no valid pixel in the batch"
    assert np.isfinite(in_vol.numpy()).all(), "non-finite input"
    assert (in_vol.numpy()[0, 0] > 0).any(), "range channel is all zero"
    print("  batch {} mask {:.0f} px  {}".format(tuple(in_vol.shape),
                                                 float(proj_mask.sum()),
                                                 path_seq))
  check(check_batch)

  # ------------------------------------------------------------- class space
  def check_labels():
    noise_seen = False
    for i in range(min(3, len(ds))):
      item = ds[i]
      for value in np.unique(item[4].numpy()):          # unprojected raw ids
        if int(value) == -1:                           # max_points padding
          continue
        assert int(value) in cfg["learning_map"], \
            "raw label {} is not in learning_map".format(int(value))
      for value in np.unique(item[3].numpy()):          # projected xentropy
        assert 0 <= int(value) < parser.get_n_classes(), value
    for i in range(len(ds)):
      if 2 in set(int(v) for v in np.unique(ds[i][3].numpy())):
        noise_seen = True
        break
    assert noise_seen, "no projected raw-32 noise pixel anywhere in the pilot"
    print("  labels inside xentropy range; snow class 2 present")
  check(check_labels)

  # ----------------------------------------------------------- radar channel
  def check_radar_channels():
    # The radar block must contribute exactly what the shared nuScenes radar
    # projection contributes -- project_radar returns (rcs, velocity, mask) and
    # the shared _stack_channels appends the first two, so a radar run is 7
    # channels deep for BOTH datasets.
    merged = np.zeros((len(nusc_radar.RADAR_FIELDS), 4), dtype=np.float32)
    merged[nusc_radar.COL_X, :] = [1.0, 2.0, 3.0, 4.0]
    merged[nusc_radar.COL_Z, :] = 0.5
    merged[nusc_radar.COL_RCS, :] = 10.0
    projected = nusc_radar.project_radar(merged, IMAGE_H, IMAGE_W,
                                         ts_img.FOV_UP, ts_img.FOV_DOWN)
    assert len(projected) == 3, len(projected)
    scene, start = ds.index_mapping[0]
    token = ds.sample_tokens[scene][start]
    stack, _pre, _mask, _pl, _ul, item_scene, name = ds[0][:7]
    assert item_scene == scene, (item_scene, scene)
    assert stack.shape == (7, IMAGE_H, IMAGE_W), stack.shape
    rcs, vel = ds._radar_images(scene, token)
    assert rcs.shape == (IMAGE_H, IMAGE_W) and vel.dtype == np.float32
    print("  radar block {} channels (project_radar -> {})  stack {}  "
          "{} px occupied".format(2, ["rcs", "velocity", "mask"],
                                  tuple(stack.shape), int((rcs != 0).sum())))
  check(check_radar_channels)

  # --------------------------------------------------------- radar plausibility
  def check_radar_values():
    scene, token = next(iter(ds.radar_index))
    merged = ds._radar_merged_points(scene, token)
    assert merged is not None and len(merged) > 0, "no radar points"
    # One (18, n) matrix per radar channel, concatenated by _radar_images.
    joined = np.concatenate([m for m in merged], axis=1)
    assert joined.shape[0] == len(nusc_radar.RADAR_FIELDS), joined.shape
    n = joined.shape[1]
    assert n > 100, n
    assert np.isfinite(joined).all(), "non-finite radar values"
    rcs = joined[nusc_radar.COL_RCS, :]
    assert rcs.min() > -60 and rcs.max() < 60, (float(rcs.min()),
                                               float(rcs.max()))
    vx, vy = joined[nusc_radar.COL_VX_COMP, :], joined[nusc_radar.COL_VY_COMP, :]
    assert abs(vx).max() < 60 and abs(vy).max() < 60
    rcs_img, vel_img = ds._radar_images(scene, token)
    assert (rcs_img != 0).sum() > 0, "radar projects to zero pixels"
    assert np.isfinite(vel_img).all()
    print("  radar {} pts, {} px rcs, |v| max {:.2f} m/s"
          .format(n, int((rcs_img != 0).sum()), float(np.abs(vel_img).max())))
  check(check_radar_values)

  # ------------------------------------------------------- radar-empty ablation
  def check_radar_empty():
    empty = dataset(use_radar=True, radar_mode="image", radar_empty=True)
    assert empty.radar_index == {}, len(empty.radar_index)
    assert empty._radar_merged_points(*next(iter(ds.radar_index))) == []
    stack = empty[0][0]
    assert stack.shape == (7, IMAGE_H, IMAGE_W), tuple(stack.shape)
    assert float(stack[5:].abs().sum()) == 0.0, "radar channels not zero-filled"
    # raw 0 with means 0 / stds 1 IS the zero-fill, so the normalised planes
    # must re-denormalise to raw 0.
    assert np.allclose(stack[5:].numpy(), 0.0)
    radar_stack = ds[0][0]
    assert torch.equal(radar_stack[:5], stack[:5]), \
        "radar-empty must leave the lidar block untouched"
    assert float(radar_stack[5:].abs().sum()) > 0.0, \
        "radar run itself produced empty channels"
    print("  radar-empty: lidar block identical ({} px), radar planes zero"
          .format(int(float(empty[0][2].sum()))))
  check(check_radar_empty)

  # ------------------------------------------------------ radar-shuffle ablation
  def check_radar_shuffle():
    a = dataset(use_radar=True, radar_mode="image", radar_shuffle=True)
    b = dataset(use_radar=True, radar_mode="image", radar_shuffle=True)
    scene, token = next(iter(a.radar_index))
    ref_rcs, _ref_vel = ds._radar_images(scene, token)
    rcs_a, vel_a = a._radar_images(scene, token)
    rcs_b, _ = b._radar_images(scene, token)
    assert not np.array_equal(rcs_a, ref_rcs), \
        "shuffle left this keyframe's radar in place"
    assert np.array_equal(rcs_a, rcs_b), "shuffle is not deterministic"
    assert (rcs_a != 0).sum() > 0, "shuffled radar projected nothing"
    assert np.isfinite(vel_a).all()
    print("  radar-shuffle: deterministic, {} px differ from the real frame"
          .format(int((rcs_a != ref_rcs).sum())))
  check(check_radar_shuffle)

  # --------------------------------------------------------- temporal pre-frame
  def check_temporal():
    stack, pre, _m, _pl, _ul, _s, _n = ds[0][:7]
    assert pre.shape == (5, IMAGE_H, IMAGE_W), tuple(pre.shape)
    assert not np.array_equal(pre.numpy(), stack[:5].numpy()), \
        "pre-frame equals the keyframe (the temporal branch would train on nothing)"
    assert float((pre[0] > 0).sum()) > 0, "pre-frame range channel is empty"
    print("  temporal pre-frame differs; sweep index {} entries"
          .format(len(ds.sweep_index)))
  check(check_temporal)

  # ------------------------------------------------------------ radar-end mode
  def check_radar_end():
    end_sensor = dict(sensor, img_means=[0.0] * 5, img_stds=[1.0] * 5,
                      use_radar=True, radar_mode="end")
    end = mp.TruckScenes(root=root, scenes=scenes, labels=cfg["labels"],
                         color_map=cfg["color_map"],
                         learning_map=cfg["learning_map"],
                         learning_map_inv=cfg["learning_map_inv"],
                         sensor=end_sensor, version=VERSION,
                         files_cfg=dict(files), gt=True)
    item = end[0]
    assert len(item) == 17, len(item)
    assert item[0].shape == (5, IMAGE_H, IMAGE_W), item[0].shape
    vec = item[16]
    assert vec.shape == (nusc_radar.RADAR_END_DIM,), vec.shape
    assert float(vec.abs().sum()) > 0, "radar vector is all zero"
    _in, _pre, _m, _pl, _seq, _name, radar, motion = split_batch(item)
    assert motion is None, "no radar_motion flag, so no plane field"
    assert radar is not None and radar.shape == (nusc_radar.RADAR_END_DIM,)
    assert ts_radar.IMG_SHAPE != (IMAGE_H, IMAGE_W), \
        "the polar radar grid is not the arch grid"
    print("  radar-end vector dim {} nonzero".format(vec.shape[0]))
  check(check_radar_end)

  if FAILED:
    print("FAILURES:")
    for line in FAILED:
      print("  -", line)
    return 1
  print("MANN PARSER OK")
  return 0


if __name__ == "__main__":
  sys.exit(main())
