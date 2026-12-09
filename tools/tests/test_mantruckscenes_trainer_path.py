#!/usr/bin/env python3
# This file is covered by the LICENSE file in the root of this project.
"""Guard: the MAN TruckScenes parser must hand ``modules/trainer.py`` loaders.

Why this file exists
--------------------
``tasks.semantic.modules.trainer`` treats the split getters as iterables of
BATCHES:

    trainer.py:367  self.train_epoch(train_loader=self.parser.get_train_set(), ...)
    trainer.py:406  self.validate(val_loader=self.parser.get_valid_set(), ...)
    trainer.py:450  for i, batch in enumerate(train_loader): ...

The nuScenes parser answers that contract with its DataLoaders
(``dataset/nuscenes/parser.py:1504`` ``get_train_set -> self.trainloader``,
``:1510`` ``get_valid_set -> self.validloader``).  The TruckScenes parser
returned the raw ``Dataset`` objects instead, so one "batch" was one
*un-batched* sample tuple: ``KNN_conv`` received a ``(7, 1, 6, 1920)`` view of a
single range image and died on the very first iteration with

    RuntimeError: shape '[7, 1, 6, 1920]' is invalid for input of size 13440

i.e. the ``mann`` channel could not train at all.  Nothing caught it because
every other TruckScenes test exercises the loader, the raster or the batch
contract through ``dataset[idx]`` -- never through the trainer's iteration.

Two halves
----------
1. STATIC, always runs (no data, no torch): the three ``get_*_set`` methods must
   return the loader attributes, and ``get_*_size`` must count batches (trainer
   uses it as ``steps_per_epoch`` at trainer.py:265).
2. REAL DATA, SKIPS (exit 0) when the download or a torch interpreter is
   absent: build the Parser the way ``trainer.py`` does, assert the getters
   return ``DataLoader`` instances, and pull one batch out of each to check the
   stacked ``(B, C, 64, 1920)`` range image plus the mask/label planes on the
   arch's 64 x 1920 grid.

Environment
-----------
  TRUCKSCENES_ROOT     root holding ``samples/`` and a release dir
                       (default /mnt/TruckScenes/man-truckscenes)
  TRUCKSCENES_VERSION  release dir to read (default v1.2-mini: its metadata is
                       a few MB, versus ~7.7 GB / ~22 s for v1.2-trainval, and
                       the extracted ``samples/`` tree is shared between
                       releases so real PCDs are still decoded)
"""
import os
import re
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TRAIN = os.path.join(REPO, "networks", "train")
SEMANTIC = os.path.join(TRAIN, "tasks", "semantic")
for _p in (TRAIN, SEMANTIC):
  if _p not in sys.path:
    sys.path.insert(0, _p)

ENV_ROOT = "TRUCKSCENES_ROOT"
ENV_VERSION = "TRUCKSCENES_VERSION"
VERSION = os.environ.get(ENV_VERSION, "v1.2-mini")
LABELS_CFG = os.path.join(REPO, "config", "labels", "mantruckscenes-snowfall.yaml")
IMAGE_H, IMAGE_W = 64, 1920
BATCH_SIZE = 2
MAX_POINTS = 100000
# What the getters must return, checked on the source so half 1 needs no data.
SET_GETTERS = {"get_train_set": "train_loader",
               "get_valid_set": "valid_loader",
               "get_test_set": "test_loader"}
# The dataset attributes are the bug: returning them hands out raw samples.
DATASET_ATTRS = {"get_train_set": "train_dataset",
                 "get_valid_set": "valid_dataset",
                 "get_test_set": "test_dataset"}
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
  cands = []
  if os.environ.get(ENV_ROOT):
    cands.append(os.environ[ENV_ROOT])
  cands += ["/mnt/TruckScenes/man-truckscenes",
            "/run/media/mitch/TruckScenes/man-truckscenes",
            os.path.expanduser("~/data/truckscenes")]
  for cand in cands:
    if os.path.isdir(os.path.join(cand, VERSION)):
      return cand
  return None


# --------------------------------------------------------------- static half
def check_static():
  """The getters must return the loaders, whatever the data situation is."""
  import inspect

  from dataset.mantruckscenes import parser as mp
  from tasks.semantic.modules import trainer as tr

  src = inspect.getsource(mp.Parser)
  for name, want in SET_GETTERS.items():
    body = re.search(r"def {}\(self\):\n(.*?)\n  def |\Z".format(name), src, re.S)
    assert body, "Parser.{} not found".format(name)
    returned = re.findall(r"return self\.(\w+)", body.group(1))
    assert returned == [want], "{} returns {}, expected self.{}".format(
        name, returned, want)
    # The dataset attribute is exactly the regression this file guards.
    assert DATASET_ATTRS[name] not in returned, \
        "{} must not return the Dataset".format(name)

  # The trainer really iterates these, so a Dataset would be a shape bug, not
  # a style one.  Pin the call sites this guard is derived from.
  trsrc = inspect.getsource(tr)
  assert "train_loader=self.parser.get_train_set()" in trsrc, \
      "trainer no longer feeds get_train_set() to train_epoch()"
  assert "val_loader=self.parser.get_valid_set()" in trsrc, \
      "trainer no longer feeds get_valid_set() to validate()"
  assert "for i, batch in enumerate(train_loader)" in trsrc, \
      "train_epoch() no longer iterates the loader"

  # get_*_size() is trainer.py:265's steps_per_epoch, so it must count batches
  # like the nuScenes parser does (len(self.trainloader)), not scans.
  nusc = open(os.path.join(SEMANTIC, "dataset", "nuscenes", "parser.py")).read()
  assert re.search(r"def get_train_size\(self\):\s*return len\(self\.trainloader\)",
                   nusc), "nuScenes get_train_size() contract changed"
  for name, want in (("get_train_set", "trainloader"),
                     ("get_valid_set", "validloader")):
    body = re.search(r"def {}\(self\):\s*return self\.(\w+)".format(name), nusc)
    assert body and body.group(1) == want, \
        "nuScenes {} no longer returns self.{}".format(name, want)
  for name, want in (("get_train_size", "train_loader"),
                     ("get_valid_size", "valid_loader"),
                     ("get_test_size", "test_loader")):
    body = re.search(r"def {}\(self\):\n(.*?)\n  def |\Z".format(name), src, re.S)
    assert body, "Parser.{} not found".format(name)
    assert "self.{}".format(want) in body.group(1), \
        "{} must count {} batches".format(name, want)
    assert "self.{}dataset".format(want.split("_")[0]) not in body.group(1), \
        "{} must not count scans".format(name)
  print("  static: get_*_set -> loaders, get_*_size -> batch counts, "
        "trainer call sites intact")


# ---------------------------------------------------------------- data half
def pick_scenes(meta, lidar_channel, limit=1, min_scans=4):
  """Scene NAMES whose keyframe PCDs are actually on disk."""
  out = []
  for record in meta.scene_records():
    name = record["name"]
    n = 0
    for sample in meta.samples_of_scene(record["token"]):
      row = meta.keyframes.get(sample["token"], {}).get(lidar_channel)
      if row and os.path.isfile(meta.data_path(row["filename"])):
        n += 1
    if n >= min_scans:
      out.append((name, n))
    if len(out) >= limit:
      break
  return out


def one_batch(loader, label):
  """First batch of a loader, with the stacked-image contract asserted."""
  batch = next(iter(loader))
  # torch's default collate turns the dataset's tuple into a list.
  assert isinstance(batch, (tuple, list)), \
      "{} yields {}, expected a sequence of tensors".format(
          label, type(batch).__name__)
  assert len(batch) >= 16, "{} yields {} fields, expected >= 16" \
      .format(label, len(batch))
  in_vol, pre_vol, mask, labels = batch[0], batch[1], batch[2], batch[3]
  for name, t in (("in_vol", in_vol), ("pre_vol", pre_vol)):
    assert t.dim() == 4, "{} is {} -- a batched range image must be " \
        "(B, C, H, W); {} dims means the Dataset was iterated, not the " \
        "DataLoader".format(name, tuple(t.shape), t.dim())
    assert t.shape[0] == BATCH_SIZE, "{} has batch {} of {}".format(
        name, t.shape[0], BATCH_SIZE)
    assert t.shape[-2:] == (IMAGE_H, IMAGE_W), \
        "{} is {}, expected {} x {} range image".format(
            name, tuple(t.shape), IMAGE_H, IMAGE_W)
  for name, t in (("proj_mask", mask), ("proj_labels", labels)):
    assert t.shape == (BATCH_SIZE, IMAGE_H, IMAGE_W), \
        "{} is {}, expected ({}, {}, {})".format(
            name, tuple(t.shape), BATCH_SIZE, IMAGE_H, IMAGE_W)
  assert int(mask.sum()) > 0, "{} projects no pixels".format(label)
  # The exact unpack trainer.py does per batch.
  from tasks.semantic.modules.trainer import split_batch

  unpacked = split_batch(batch)
  # 8 fields: the six historical ones, path_name, the `radar_mode: end` vector
  # (None here -- this fixture is image mode) and the radar-velocity plane
  # (None -- `sensor.radar_motion` is off, so the emitter adds no field).
  assert len(unpacked) == 8, "split_batch returned {} fields".format(len(unpacked))
  assert unpacked[0] is in_vol and unpacked[1] is pre_vol
  assert unpacked[0].shape[-2:] == (IMAGE_H, IMAGE_W)
  return batch, int(mask.sum())


def knn_forward(batch, label):
  """Feed the batched batch to the block that used to crash.

  ``KNN_conv`` is written for one frame at a time (the ``center`` slot is a
  plain column index), so the batch is sliced to ``B = 1`` -- still a 4-D
  ``(1, C, 64, 1920)`` tensor, which is what the raw-Dataset bug broke: the
  block got a 3-D view and ``F.unfold`` died with
  ``shape '[7, 1, 6, 1920]' is invalid for input of size 13440``.
  """
  from modules.FourDenoiseNet import KNNConvBlock

  in_vol, pre_vol, mask = batch[0][:1], batch[1][:1], batch[2][:1]
  # `pre_chans` is pinned to 3 because KNN_conv slices pre_inputs[:, 1:4].
  block = KNNConvBlock(in_chans=in_vol.shape[1], out_size=32, pre_chans=3)
  out = block.KNN_conv(in_vol, pre_vol, mask=mask, pre_mask=mask)
  assert out is not None, "{} produced no output".format(label)
  first = out[0] if isinstance(out, tuple) else out
  assert first.dim() == 4 and first.shape[0] == 1, \
      "{} -> KNN_conv output {}".format(label, tuple(first.shape))
  assert first.shape[-2:] == (IMAGE_H, IMAGE_W), \
      "{} -> KNN_conv output {}".format(label, tuple(first.shape))
  return tuple(first.shape)


def main():
  import yaml

  try:
    import torch
    from torch.utils.data import DataLoader
  except ImportError:
    print("SKIP: no torch in this interpreter (the loader contract needs the "
          "real DataLoader)")
    check(check_static)
    return 1 if FAILED else 0

  root = find_root()
  if not root:
    print("SKIP: no TruckScenes {} (set {} to a root)".format(VERSION, ENV_ROOT))
    check(check_static)
    return 1 if FAILED else 0
  print("TruckScenes root :", root)
  print("version          :", VERSION)

  check(check_static)

  from dataset.mantruckscenes import metadata as ts_meta
  from dataset.mantruckscenes import parser as mp
  from dataset.mantruckscenes import ts_image as ts_img

  cfg = yaml.safe_load(open(LABELS_CFG))
  files = dict(cfg["files"])
  files["version"] = VERSION
  # This guard is about the trainer's iteration path, not the snowfall sidecar:
  # mini scenes have no mirror, and a missing one only warns (and labels the
  # scan all-clean), so leave it unset rather than pointing at an absent dir.
  files["snowfall_dir"] = None

  meta = ts_meta.TruckScenes(dataroot=root, version=VERSION)
  lidar_channel = files.get("lidar_channel", "LIDAR_TOP_FRONT")
  picked = pick_scenes(meta, lidar_channel)
  if not picked:
    print("SKIP: no scene in {} has {} keyframe scans on disk".format(VERSION,
                                                                     lidar_channel))
    return 1 if FAILED else 0
  scenes = [name for name, _ in picked]
  print("pilot scenes     :", picked)

  # The arch's grid and 5 radar-free channels; means 0 / stds 1 so the
  # normalisation is the identity and the asserts read the raw geometry.
  sensor = dict(cfg["sensor"])
  sensor.update({"img_prop": {"height": IMAGE_H, "width": IMAGE_W},
                 "fov_up": ts_img.FOV_UP, "fov_down": ts_img.FOV_DOWN,
                 "img_means": [0.0] * 5, "img_stds": [1.0] * 5,
                 "use_radar": False})

  def parser(split):
    return mp.Parser(root=root, train_sequences=scenes, valid_sequences=scenes,
                     test_sequences=[], split=split, labels=cfg["labels"],
                     color_map=cfg["color_map"],
                     learning_map=cfg["learning_map"],
                     learning_map_inv=cfg["learning_map_inv"],
                     sensor=sensor, max_points=MAX_POINTS,
                     batch_size=BATCH_SIZE, workers=0, gt=True,
                     files=dict(files), version=VERSION)

  # One shared metadata database: the Parser builds train AND valid from it.
  files["metadata"] = meta
  p = parser("train")

  def check_getters():
    train_set, valid_set, test_set = (p.get_train_set(), p.get_valid_set(),
                                      p.get_test_set())
    assert isinstance(train_set, DataLoader), \
        "get_train_set() -> {} ; trainer.py:367 iterates it as a DataLoader" \
        .format(type(train_set).__name__)
    assert isinstance(valid_set, DataLoader), \
        "get_valid_set() -> {} ; trainer.py:406 iterates it as a DataLoader" \
        .format(type(valid_set).__name__)
    assert test_set is None, \
        "get_test_set() -> {} with no test scenes; the trainer's infer path " \
        "must not be handed a Dataset here".format(type(test_set).__name__)
    # Batching must actually have happened: drop_last keeps floor(n / B).
    n_train = len(p.train_dataset)
    assert len(train_set) == n_train // BATCH_SIZE, \
        "train loader has {} batches for {} scans at batch_size={}" \
        .format(len(train_set), n_train, BATCH_SIZE)
    assert len(train_set) != n_train, \
        "batch_size={} makes loader and dataset the same length; the guard " \
        "would not distinguish them".format(BATCH_SIZE)
    # steps_per_epoch (trainer.py:265) must be the batch count, not the scan count.
    assert p.get_train_size() == len(train_set), \
        "get_train_size()={} != {} loader batches".format(p.get_train_size(),
                                                          len(train_set))
    assert p.get_valid_size() == len(valid_set)
    assert p.get_test_size() == 0, p.get_test_size()
    print("  getters: DataLoader x2, {} train batches over {} scans, "
          "get_train_size == batch count".format(len(train_set), n_train))
  check(check_getters)

  def check_train_batch():
    batch, px = one_batch(p.get_train_set(), "train batch")
    print("  train batch: {} px -> {}".format(px, tuple(batch[0].shape)))
    print("  KNN_conv:    {} -> {}".format(tuple(batch[0][:1].shape),
                                          knn_forward(batch, "train batch")))
  check(check_train_batch)

  def check_valid_batch():
    batch, px = one_batch(p.get_valid_set(), "valid batch")
    print("  valid batch: {} px -> {}".format(px, tuple(batch[0].shape)))
  check(check_valid_batch)

  # split='valid' is what eval_checkpoint.py:478 runs; a valid-only Parser must
  # still hand out a loader and never raise on the absent train/test splits.
  def check_valid_split():
    v = parser("valid")
    assert isinstance(v.get_valid_set(), DataLoader), \
        type(v.get_valid_set()).__name__
    assert len(v.get_valid_set()) == len(v.valid_dataset) // BATCH_SIZE
    assert v.get_valid_size() == len(v.get_valid_set())
    assert v.get_train_size() == 0, v.get_train_size()
    assert v.get_test_size() == 0, v.get_test_size()
    one_batch(v.get_valid_set(), "valid-only batch")
    print("  split=valid: loader handed out, {} batches, no train/test crashes"
          .format(len(v.get_valid_set())))
  check(check_valid_split)

  if FAILED:
    print("\nFAILURES ({}):".format(len(FAILED)))
    for f in FAILED:
      print("  - {}".format(f))
    return 1
  print("\nOK  mantruckscenes trainer path: get_*_set() -> DataLoader, "
        "{} x {} range images arrive batched and feed KNN_conv".format(
            IMAGE_H, IMAGE_W))
  return 0


if __name__ == "__main__":
  sys.exit(main())
