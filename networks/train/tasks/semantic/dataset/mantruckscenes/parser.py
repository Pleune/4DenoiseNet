"""MAN TruckScenes loader for the 4DenoiseNet semantic training task.

`networks/train/tasks/semantic/trainer.py` loads
``dataset/<name>/parser.py`` and instantiates ``Parser``; this module is that
parser for ``name: mantruckscenes`` (the pipeline calls the dataset ``mann``).

Design: everything that is NOT TruckScenes-specific is inherited from
:class:`dataset.nuscenes.parser.NuScenes`, so the radar fusion, snowfall
sidecar, temporal pre-frame, radar-empty / radar-shuffle ablations and the
16(+1)-tuple batch layout are the SAME code the nuScenes runs use.  Only the
four things that genuinely differ are overridden:

* **metadata** -- TruckScenes ships no ``lidarseg`` table and names scenes like
  ``scene-0044384af3d8494e913fb8b14915239e-11``, so the keyframe index is built
  from :class:`dataset.mantruckscenes.metadata.TruckScenes` instead of
  ``common.dataset_paths.build_index``.
* **scan files** -- ``samples/<channel>/*.pcd`` are ``binary_compressed``
  (liblzf) PCDs, not ``.pcd.bin`` float32 dumps, so ``_open_scan`` decodes them
  through :mod:`dataset.mantruckscenes.pcd` instead of ``np.fromfile``.
* **labels** -- there is no per-point ground truth.  The converter
  (``tools/make_snowfall_truckscenes.py``) writes ``<token>.snow.labels.bin``
  with raw id ``CLEAN_RAW_ID = 1`` for every clean return and raw id
  ``SNOW_RAW_ID = 32`` for the simulated snow, and the labels cfg folds ``32``
  into the noise slot exactly like the nuScenes snowfall class space.  A scan
  with no sidecar is therefore all-clean (see ``_open_label``).
* **radar** -- the returns live in PCDs with fields
  ``x, y, z, vrel_x, vrel_y, vrel_z, rcs``.  They are packed into the SAME
  ``(18, N)`` matrix layout ``dataset.nuscenes.radar`` uses, which is what lets
  the inherited :meth:`_radar_images` / :meth:`_radar_end_vector` (i.e.
  ``project_radar`` and ``aggregate_radar_points``) run unchanged: the radar
  channels of a mann run are produced by the identical code path as a nuScenes
  run, so the ``--radar`` / ``--radar-empty`` ablations stay comparable.

Deliberate deviations, all recorded here so a reader does not have to guess:

* **No calibrated beam ladder.**  ``beam_elevations()`` returns ``None``, so
  both the LiDAR range image and the radar range image use the uniform-angle
  mapping -- the same mapping the already-tested
  :mod:`dataset.mantruckscenes.ts_image` uses.  TruckScenes' measured 41-line
  ladder (``config/snowfall/sensor_calib_truckscenes.yaml``) is used by the
  converter for beam assignment; feeding it to the projection here would
  require ring ids the TruckScenes PCDs do not carry.
* **Intensity domain.**  TruckScenes PCD intensity is already normalised to
  ``[0, 1]`` (observed ``0.0039 .. 0.839``, i.e. exact ``k / 255`` values),
  while nuScenes ``.pcd.bin`` remission is ``0 .. 255``.  Scans are therefore
  read as ``remission = round(intensity * 255)``, matching
  ``tools/make_snowfall_truckscenes.py``'s ``to_remission()`` so a sidecar's
  stored remission and the clean points it sits among share one domain.
  ``img_means``/``img_stds`` must be measured in that domain (see
  ``tools/make_run_configs.py --dataset mantruckscenes``).
* **Vertical velocity is dropped.**  ``vrel_z`` exists on TruckScenes radar but
  nuScenes radar reports none, and the shared ``project_radar`` /
  ``aggregate_radar_points`` feature definitions use only ``vx_comp``/
  ``vy_comp``.  Keeping the shared definition (rather than inventing a
  truckscenes-specific one) is what keeps the radar channel semantics and
  ``RADAR_END_DIM`` identical across the two datasets.
"""

import math
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

# ``common.laserscan`` lives in networks/train, not in the task directory the
# trainer runs from.  ts_image.py already needs it, and importing this module
# from anywhere else (a test, a script) must not depend on the caller's cwd,
# so make sure that root is on the path.  Harmless when it already is.
_TRAIN_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__),
                                           "..", "..", "..", ".."))
if _TRAIN_ROOT not in sys.path:
  sys.path.insert(0, _TRAIN_ROOT)

from dataset.mantruckscenes import metadata as ts_meta
from dataset.mantruckscenes import pcd as ts_pcd
from dataset.mantruckscenes import radar_image as ts_radar      # noqa: F401
from dataset.mantruckscenes import ts_image as ts_img
from dataset.nuscenes import radar as nusc_radar
from dataset.nuscenes import sidecar as snowfall_sidecar
from dataset.nuscenes.parser import NuScenes, NuScenesWeather

__all__ = ["TruckScenes", "Dataset", "Parser", "DEFAULT_VERSION",
           "CLEAN_RAW_ID", "SNOW_RAW_ID", "DEFAULT_LIDAR_CHANNEL",
           "RADAR_END_DIM"]

# metadata.py defaults to the mini release; the pipeline runs trainval.
DEFAULT_VERSION = "v1.2-trainval"

# The channel the range-image space is built around.  TruckScenes' reference
# lidar; the conversion tool and ts_image.py use the same one.
DEFAULT_LIDAR_CHANNEL = ts_img.DEFAULT_REFERENCE

# Raw label ids written by tools/make_snowfall_truckscenes.py.  The labels cfg's
# learning_map folds SNOW_RAW_ID into the noise slot, so no new class entries
# are needed (same trick as the nuScenes snowfall class space).
CLEAN_RAW_ID = 1
SNOW_RAW_ID = 32

# TruckScenes PCD intensity is normalised [0, 1]; nuScenes remission is [0, 255].
INTENSITY_SCALE = 255.0

# Width of the ``radar_mode: end`` aggregate.  It is re-exported from the module
# that BUILDS the vector (dataset.nuscenes.radar.aggregate_radar_points, which
# this parser reuses verbatim) so tools/make_run_configs.py can size the head
# from the TruckScenes module without reaching into the nuScenes package.
RADAR_END_DIM = int(nusc_radar.RADAR_END_DIM)


class TruckScenes(NuScenes):
  """TruckScenes equivalent of :class:`dataset.nuscenes.parser.NuScenes`.

  Constructor signature is identical, so the ``Parser`` below (and
  ``trainer.py``) can swap datasets by name alone.
  """

  def __init__(self, root, scenes, labels, color_map, learning_map,
               learning_map_inv, sensor, version=DEFAULT_VERSION,
               files_cfg=None, max_points=40000, gt=True, transform=False):
    super(NuScenes, self).__init__()

    self.root = os.path.abspath(root)
    self.scenes = [str(s) for s in scenes]
    self.labels = labels
    self.color_map = color_map
    self.learning_map = learning_map
    self.learning_map_inv = learning_map_inv
    self.sensor = sensor
    self.sensor_img_H = sensor["img_prop"]["height"]
    self.sensor_img_W = sensor["img_prop"]["width"]
    self.sensor_img_means = torch.tensor(sensor["img_means"], dtype=torch.float)
    self.sensor_img_stds = torch.tensor(sensor["img_stds"], dtype=torch.float)
    self.sensor_fov_up = sensor["fov_up"]
    self.sensor_fov_down = sensor["fov_down"]

    # ---- radar flags: validated exactly like the nuScenes parser ----------
    self.use_radar = bool(sensor.get("use_radar", False))
    self.radar_mode = (str(sensor.get("radar_mode", "image")).strip().lower())
    if not self.use_radar:
      self.radar_mode = None
    elif self.radar_mode not in ("image", "end"):
      raise ValueError("sensor.radar_mode must be 'image' or 'end', got "
                       "{!r}".format(sensor.get("radar_mode")))
    self.radar_empty = bool(sensor.get("radar_empty", False))
    if self.radar_empty and not self.use_radar:
      raise ValueError("sensor.radar_empty is only meaningful together with "
                       "sensor.use_radar")
    self.radar_shuffle = bool(sensor.get("radar_shuffle", False))
    if self.radar_shuffle:
      if not self.use_radar:
        raise ValueError("sensor.radar_shuffle is only meaningful together "
                         "with sensor.use_radar")
      if self.radar_mode != "image":
        raise ValueError("sensor.radar_shuffle applies to the two radar IMAGE "
                         "channels, so sensor.radar_mode must be 'image', got "
                         "{!r}".format(self.radar_mode))
      if self.radar_empty:
        raise ValueError("sensor.radar_shuffle and sensor.radar_empty are "
                         "mutually exclusive ablations: shuffling shuffles "
                         "real radar content, empty declares there is none")
    self.radar_end_dim = (int(sensor.get("radar_end_dim",
                                         nusc_radar.RADAR_END_DIM))
                          if self.radar_mode == "end" else None)
    if self.radar_mode == "end" and self.radar_end_dim != nusc_radar.RADAR_END_DIM:
      raise ValueError("sensor.radar_end_dim={} but the shared aggregation "
                       "produces {} features".format(
                           self.radar_end_dim, nusc_radar.RADAR_END_DIM))
    # TruckScenes default radar channels: the six units of the platform.
    self.radar_channels = list(sensor.get("radar_channels",
                                          ts_meta.RADAR_CHANNELS))
    # Beam fill / pre-frame radar, validated exactly like the nuScenes parser
    # (dataset/nuscenes/radar.beam_fill, `_radar_preframe_channels`): the
    # velocity channel becomes beam-filled over the return's footprint, and
    # `radar_valid` / the `(velocity_prev, radar_valid_prev)` pre-frame pair
    # are appended.  With TruckScenes' 100 ms keyframe spacing -- or the sweep
    # pre-frames -- the pre-frame radar is a genuinely different measurement,
    # which is what makes the temporal pair carry velocity.  Both default off,
    # so a plain mann run stays the historical 7-channel stack.
    self.radar_beam_fill = bool(sensor.get("radar_beam_fill", False))
    if self.radar_beam_fill and self.radar_mode != "image":
      raise ValueError("sensor.radar_beam_fill needs sensor.radar_mode "
                       "'image', got {!r}".format(self.radar_mode))
    self.radar_preframe = bool(sensor.get("radar_preframe", False))
    if self.radar_preframe and not self.radar_beam_fill:
      raise ValueError("sensor.radar_preframe needs sensor.radar_beam_fill: "
                       "the pre-frame pair is beam-filled with the pre-frame "
                       "lidar depth, and without beam fill there is no fill "
                       "semantics to mirror")
    # Radar-velocity plane (`sensor.radar_motion`), parsed like the nuScenes
    # parser because the emitter lives in the inherited
    # :py:`NuScenes.__getitem__`.  Mann is the family this was built for: its
    # runs set `files.ego_compensate_pre_frame: true`, so the pre-frame grid is
    # already in the current lidar reference frame and the offsets are a plain
    # `pos_cur - vrel * dt`.
    self.radar_motion = bool(sensor.get("radar_motion", False))
    if self.radar_motion and not self.use_radar:
      raise ValueError("sensor.radar_motion needs sensor.use_radar: true -- "
                       "the offsets come from the radar records' positions "
                       "and Doppler velocities")
    # ---- radar channel dilation (sensor.radar_dilate_az_px) --------------
    # A radar return lands in ONE angular cell even though the beam is degrees
    # wide, so the raster under-represents its footprint.  `radar_dilate_az_px`
    # (pixels of azimuth, 0 = off) smears each rasterized hit over an elliptical
    # kernel after rasterization; `radar_dilate_row_px` is the row/elevation
    # radius and defaults to `az_px // radar_image.DEFAULT_DILATE_ROW_DIV`
    # (min 1) because the 64 x 1920 grid samples elevation ~6x coarser than
    # azimuth.  See :py:`dataset.mantruckscenes.radar_image.dilate_hits`.
    self.radar_dilate_az_px, self.radar_dilate_row_px = ts_radar.resolve_dilate(
        sensor.get("radar_dilate_az_px", 0), sensor.get("radar_dilate_row_px"))
    if self.radar_dilate_az_px > 0 and self.radar_mode != "image":
      raise ValueError("sensor.radar_dilate_az_px dilates the radar IMAGE "
                       "channels, so sensor.radar_mode must be 'image', got "
                       "{!r}".format(self.radar_mode))

    if self.use_radar:
      expected = 5 + (2 if self.radar_mode == "image" else 0) \
          + (1 if self.radar_beam_fill else 0) \
          + (2 if self.radar_preframe else 0)
      if len(self.sensor_img_means) != expected or len(self.sensor_img_stds) != expected:
        raise ValueError("radar image mode needs {} normalisation constants "
                         "(range, x, y, z, intensity, rcs, velocity, "
                         "radar_valid, velocity_prev, radar_valid_prev as the "
                         "sensor flags declare), got "
                         "{} means / {} stds"
                         .format(expected, len(self.sensor_img_means),
                                 len(self.sensor_img_stds)))

    self.max_points = max_points
    self.gt = gt
    self.transform = transform
    self.version = version or DEFAULT_VERSION
    files_cfg = dict(files_cfg or {})
    # ``metadata`` lets one already-parsed metadata database be shared by several
    # datasets: v1.2-trainval costs ~7.7 GB and ~22 s per instance, so an
    # ablation suite that builds four datasets in one process would swap.  It is
    # removed from the config on purpose -- the parser keeps it out of
    # ``self.files_cfg`` so DataLoader workers never pickle it, and a normal
    # training run (which never passes it) behaves exactly as before.
    shared_meta = files_cfg.pop("metadata", None)
    self.files_cfg = files_cfg
    if files_cfg.get("version"):
      self.version = str(files_cfg["version"])
    self.scan_feature_dim = int(files_cfg.get("scan_feature_dim", 5))
    self.scan_use_channels = int(files_cfg.get("scan_use_channels", 4))
    self.label_dtype = dtype_of(files_cfg.get("label_dtype", "uint8"))
    self.label_has_instance = bool(files_cfg.get("label_has_instance", False))
    self.label_ext = files_cfg.get("label_ext", ".label")
    self.lidar_channel = files_cfg.get("lidar_channel", DEFAULT_LIDAR_CHANNEL)
    # ---- 360 deg lidar merge (files.lidar_merge) -------------------------
    # TruckScenes ships six lidars (`metadata.LIDAR_CHANNELS`) but only
    # `files.lidar_channel` -- LIDAR_TOP_FRONT -- is projected by default, which
    # leaves a blind sector of roughly 60 deg behind the truck.  With
    # `lidar_merge: true` the OTHER channels of the SAME keyframe are read, put
    # into the reference sensor's frame with the same join the radar path uses
    # (`metadata.records(token, ..., reference=...)`, i.e. calibrated_sensor
    # @ ego_pose @ inverse), and appended to the reference cloud.  The key lives
    # in `files:` (data_cfg.yaml) rather than `sensor:` because it changes WHAT IS
    # READ, not how the channels are normalised -- the same home as
    # `temporal_source`.
    # Consequence a run config must follow: a merged keyframe is ~260k points, so
    # `dataset.max_points` has to rise above the 40000 default or the parent
    # `__getitem__` raises ValueError; tools/make_run_configs.py --lidar-merge
    # writes both keys together.
    self.lidar_merge = bool(files_cfg.get("lidar_merge", False))
    self.lidar_merge_channels = [chan for chan in ts_meta.LIDAR_CHANNELS
                                 if chan != self.lidar_channel]
    if self.lidar_merge and not self.lidar_merge_channels:
      raise ValueError("files.lidar_merge found no channel to merge besides "
                       "files.lidar_channel={!r}".format(self.lidar_channel))
    # See the module docstring: no ring column exists in a TruckScenes PCD, so
    # the projection keeps the uniform-angle mapping (beams disabled).
    self._beams = False

    self.temporal_source = str(files_cfg.get("temporal_source", "keyframe"))
    self.temporal_mode = str(files_cfg.get("temporal_mode", "full"))
    if self.temporal_source not in ("keyframe", "sweep"):
      raise ValueError("files.temporal_source must be 'keyframe' or 'sweep', "
                       "got {!r}".format(files_cfg.get("temporal_source")))
    if self.temporal_mode not in ("full", "none"):
      raise ValueError("files.temporal_mode must be 'full' or 'none', got {!r}"
                       .format(files_cfg.get("temporal_mode")))
    self.ego_compensate = bool(files_cfg.get("ego_compensate_pre_frame", False))

    self.snowfall_dir = files_cfg.get("snowfall_dir")
    self.snowfall_raw_id = int(files_cfg.get("snowfall_raw_id", SNOW_RAW_ID))
    self.snowfall_fraction = float(files_cfg.get("snowfall_fraction", 1.0))

    self.dataset_size = 0
    self.index_mapping = {}
    self.scan_files = {}
    self.label_files = {}
    self.sample_tokens = {}
    self.keyframe_ts = {}
    self.item_scene = []
    # sample token per indexed scan file, so `_open_scan` can join the OTHER
    # lidar channels of the same keyframe (files.lidar_merge).  Sweep pre-frame
    # files are not in it -- a sweep has no sample row -- and stay reference-only.
    self._token_by_scan = {}
    # Reference-channel point count of the scan `_open_scan` last loaded, set
    # only when merging; `_open_label` validates the snowfall sidecar against it
    # instead of against the merged length.
    self._merge_reference_points = None
    self.n_snow_scans = 0
    self.nclasses = len(self.learning_map_inv)

    if not os.path.isdir(self.root):
      raise ValueError("Dataset root does not exist: {}! Exiting...".format(self.root))
    print("TruckScenes root exists! Using data from %s" % self.root)

    assert isinstance(self.labels, dict)
    assert isinstance(self.color_map, dict)
    assert isinstance(self.learning_map, dict)
    assert isinstance(self.scenes, list)

    # ---- metadata --------------------------------------------------------
    # Loads scene/sample/sample_data/calibrated_sensor/sensor/ego_pose.  That
    # is a ~2.5 M row parse on v1.2-trainval (~20 s); it happens once in the
    # parent process and the loader workers inherit it copy-on-write.
    self.meta = shared_meta if shared_meta is not None \
        else ts_meta.TruckScenes(dataroot=self.root, version=self.version)

    # TruckScenes stores every PCD in the SENSOR frame, and LIDAR_TOP_FRONT
    # is mounted pitched ~56 deg down off the vehicle z axis (calibrated
    # rotation pitch 56.2).  Training geometry therefore needs the sensor ->
    # keyframe-ego map; metadata.records(..., reference=None) hands exactly
    # that matrix per record, so build it once from the reference calib.
    self._ref_sensor2ego = ts_meta.transform_of(
        self.meta.reference_record(next(iter(self.meta.keyframes)),
                                   self.lidar_channel)["calibrated_sensor"])

    self.scene_descriptions = {row["name"]: row.get("description", "")
                               for row in self.meta.scene_records()}

    # ---- keyframe index --------------------------------------------------
    # TruckScenes has no lidarseg, so `common.dataset_paths.build_index` (which
    # pairs scans with label files) cannot be used; the reference channel's
    # keyframe row per sample is the index.  Paths are absolute, which keeps
    # `_pre_frame`'s os.path.join(root, sweep_path) correct for sweeps too.
    dataset_index = 0
    for scene in self.scenes:
      record = self.meta.scene(scene)          # raises KeyError on a bad split
      samples = self.meta.samples_of_scene(record["token"])
      scans, tokens, stamps = [], [], []
      for sample in samples:
        bucket = self.meta.keyframes.get(sample["token"], {})
        row = bucket.get(self.lidar_channel)
        if row is None:
          continue
        path = self.meta.data_path(row["filename"])
        if not os.path.isfile(path):
          continue
        scans.append(path)
        tokens.append(sample["token"])
        stamps.append(int(row.get("timestamp", sample.get("timestamp", 0))))
        self._token_by_scan[path] = sample["token"]
      if not scans:
        print("WARNING: scene {} has no {} keyframes for version {}"
              .format(scene, self.lidar_channel, self.version))
        continue
      for start_index in range(len(scans)):
        self.index_mapping[dataset_index] = (scene, start_index)
        dataset_index += 1
      self.dataset_size += len(scans)
      self.scan_files[scene] = scans
      # No shipped per-point labels: `_open_label` derives them (see below),
      # so the list carries None and nothing ever opens a label file.
      self.label_files[scene] = [None] * len(scans)
      self.sample_tokens[scene] = tokens
      self.keyframe_ts[scene] = stamps

    # ---- temporal --------------------------------------------------------
    self.sweep_index = {}
    self.ego_poses = {}
    if self.temporal_mode == "none":
      print("temporal: DISABLED (files.temporal_mode=none) -- every pre-frame "
            "is a duplicate of its own scan")
    else:
      if self.temporal_source == "sweep":
        self.sweep_index = self._build_sweep_index()
        hits = sum(1 for scene in self.scenes
                   for token in self.sample_tokens.get(scene, [])
                   if token in self.sweep_index)
        if hits == 0:
          print("WARNING: files.temporal_source=sweep but NO {} sweep was "
                "found before any keyframe of the {} keyframes in this split; "
                "every pre-frame falls back to the previous keyframe."
                .format(self.lidar_channel, self.dataset_size))
        else:
          print("temporal: sweeps/{} pre-frames available for {} of {} "
                "keyframes".format(self.lidar_channel, hits, self.dataset_size))
      if self.ego_compensate:
        if self.temporal_source == "sweep":
          print("ego compensation: NOT applied -- sweep pre-frames are ~100 ms "
                "old on TruckScenes (< 0.5 m of ego motion) and that path is "
                "deprecated; use files.ego_compensate_pre_frame=false to say "
                "so explicitly")
        else:
          self.ego_poses = self._build_ego_poses()
          missing = sum(1 for scene in self.scenes
                        for token in self.sample_tokens.get(scene, [])
                        if token not in self.ego_poses)
          if not self.ego_poses:
            print("WARNING: ego_compensate_pre_frame is on but NO ego pose was "
                  "found for the {} keyframes of {} -- pre-frames are projected "
                  "uncompensated".format(self.dataset_size, self.version))
          elif missing:
            print("ego compensation: {} keyframe(s) of this split have no "
                  "ego_pose row and fall back to an uncompensated pre-frame"
                  .format(missing))
          else:
            print("ego compensation: pre-frame mapped into the current ego "
                  "frame for {} keyframes".format(self.dataset_size))
      elif self.temporal_source == "keyframe":
        print("ego compensation: OFF (files.ego_compensate_pre_frame=false) -- "
              "the 100 ms-old keyframe pre-frame is projected as-is")

    # ---- radar index -----------------------------------------------------
    # Keys are (scene, sample token) exactly like the nuScenes parser, so the
    # inherited radar_shuffle permutation (sorted keys, coprime shift) and the
    # radar-empty short-circuit behave identically.  Only the channel NAMES are
    # stored: the sensor->reference transform is cheap to recompute per item
    # and keeping it out of the index stops the parent's copy being duplicated
    # into every loader worker.
    self.radar_index = {}
    if self.use_radar and not self.radar_empty:
      self._build_radar_index()
    elif self.radar_empty:
      print("radar-empty ablation: radar channels present (radar_mode={}) but "
            "no radar file read -- every radar cell is raw 0, normalised to "
            "the constant (0 - mean) / std of the radar constants"
            .format(self.radar_mode))
    self._radar_shuffle_map = {}
    if self.radar_shuffle and self.radar_index:
      keys = sorted(self.radar_index.keys())
      n = len(keys)
      shift = 7919 // math.gcd(7919, n)
      self._radar_shuffle_map = {k: keys[(i + shift) % n]
                                 for i, k in enumerate(keys)}
      print("radar-shuffle ablation: every keyframe consumes the radar of "
            "the keyframe {:d} steps away in global sorted order "
            "(shift {:d} of {:d} keyframes) -- same radar statistics, zero "
            "spatial correspondence".format(shift, shift, n))

    # ---- snowfall sidecars ----------------------------------------------
    # Keyed by SAMPLE TOKEN, mirroring tools/make_snowfall_truckscenes.py's
    # output_paths(): <snowfall_dir>/snowfall/<scene-name>/<token>.snow.npz
    # (+ .snow.labels.bin), the same layout dataset.nuscenes.sidecar reads.
    self.snow_sidecar_by_scan = {}
    self.snow_sidecar_by_key = {}
    if self.snowfall_dir:
      for scene, scans in self.scan_files.items():
        for scan_file, token in zip(scans, self.sample_tokens[scene]):
          sc, lbl = snowfall_sidecar.mirror_paths(self.snowfall_dir, scene, token)
          # Require BOTH files, exactly like the nuScenes parser: a crash
          # between the converter's two writes must not look like a usable
          # keyframe and then fail mid-epoch in _open_label.
          if os.path.isfile(sc) and os.path.isfile(lbl):
            self.snow_sidecar_by_scan[scan_file] = (sc, lbl)
            self.snow_sidecar_by_key[(scene, token)] = (sc, lbl)
      self.n_snow_scans = len(self.snow_sidecar_by_scan)
      if self.n_snow_scans == 0:
        print("WARNING: files.snowfall_dir={} is set but NO sidecar was found "
              "for the {} keyframes in this split; training will see plain "
              "TruckScenes only.".format(self.snowfall_dir, self.dataset_size))
      elif self.n_snow_scans < self.dataset_size // 10:
        print("WARNING: only {} of {} keyframes have a snowfall sidecar; this "
              "is close to plain TruckScenes training"
              .format(self.n_snow_scans, self.dataset_size))
      else:
        print("snowfall: {} of {} keyframes have a sidecar (raw id {})"
              .format(self.n_snow_scans, self.dataset_size, self.snowfall_raw_id))
    self._snow_field_cache = {}

    print("Using {} keyframes from {} scenes".format(self.dataset_size, len(self.scenes)))

    # weather index (reporting only).  TruckScenes descriptions are
    # 'weather.clear;area.parking;daytime.noon;...' -- the same substring
    # matching NuScenesWeather does, so the class is reused as-is.
    self.weather = NuScenesWeather(self.scene_descriptions)

  # ------------------------------------------------------------------ index
  def _build_radar_index(self):
    """(scene, sample_token) -> tuple of radar channel names present on disk."""
    index = {}
    for scene in self.scenes:
      record = self.meta.scene(scene)
      for sample in self.meta.samples_of_scene(record["token"]):
        token = sample["token"]
        bucket = self.meta.keyframes.get(token, {})
        channels = [ch for ch in self.radar_channels if ch in bucket]
        if not channels:
          continue
        # Filter out rows whose file is not extracted: a missing radar PCD
        # must degrade to "no return in that cell", not to an OSError in the
        # middle of an epoch.
        usable = []
        for ch in channels:
          path = self.meta.data_path(bucket[ch]["filename"])
          if os.path.isfile(path):
            usable.append(ch)
        if usable:
          index[(scene, token)] = tuple(usable)
    self.radar_index = index
    print("radar: indexed {} keyframes with {} radar channel(s) each"
          .format(len(index), len(self.radar_channels)))

  def _build_sweep_index(self):
    """sample_token -> (timestamp, absolute sweep path) for the pre-frame.

    Same shape as ``dataset.nuscenes.parser.lidar_sweep_index``: the nearest
    non-keyframe row of the reference channel strictly before the keyframe.
    TruckScenes sweeps sit ~100 ms behind their keyframe (the platform logs at
    10 Hz with 4 sweep buffers), so the pre-frame is far closer than the 100 ms
    of a keyframe-to-keyframe step... it is closer in time than nuScenes'
    500 ms keyframe spacing, which is the point of sweep mode.
    """
    keyframe_ts = {}
    for scene in self.scenes:
      for token, ts in zip(self.sample_tokens.get(scene, []),
                           self.keyframe_ts.get(scene, [])):
        keyframe_ts[token] = ts
    out = {}
    # TruckScenes' sample_data.json has NO "channel" column (see metadata.py:
    # channel_by_calib maps calibrated_sensor_token -> sensor "channel"), and
    # the keyframe flag is spelled "is_key_frame".  Sweep rows do carry a
    # sample_token, so the nearest sweep of the reference channel strictly
    # before the keyframe is selectable exactly like nuScenes'
    # lidar_sweep_index; the sweeps/ prefix keeps the 2.6M-row scan cheap.
    for row in self.meta.tables["sample_data"]:
      if row.get("is_key_frame"):
        continue
      filename = row.get("filename", "")
      if not filename.startswith("sweeps/"):
        continue
      if self.meta.channel_by_calib.get(row.get("calibrated_sensor_token")) \
          != self.lidar_channel:
        continue
      token = row.get("sample_token")
      ts = int(row.get("timestamp", 0))
      cur = keyframe_ts.get(token)
      if cur is None or ts >= cur:
        continue
      prev = out.get(token)
      if prev is None or prev[0] < ts:
        out[token] = (ts, self.meta.data_path(row["filename"]))
    return out

  def _build_ego_poses(self):
    """sample_token -> ego_pose row of that sample (for pre-frame compensation)."""
    out = {}
    for scene in self.scenes:
      for token in self.sample_tokens.get(scene, []):
        sample = self.meta.sample_by_token.get(token)
        if sample is None:
          continue
        pose = self.meta.pose_by_token.get(sample.get("ego_pose_token", ""))
        if pose is not None:
          out[token] = pose
    return out

  # ------------------------------------------------------------------- scan
  def _read_scan(self, scan_file):
    """Reference-channel scan as float32 ``(N, 3)`` xyz + ``(N,)`` remission.

    The reference channel IS the range-image frame, so its record transform is
    the identity and no extrinsics are applied here (see
    :func:`dataset.mantruckscenes.metadata.sensor_to_reference_transform`).
    Intensity is rescaled into the nuScenes remission domain (module docstring).
    """
    try:
      array, _meta = ts_pcd.read_pcd(scan_file, fields=ts_img.LIDAR_FIELDS)
    except ts_pcd.PcdFormatError as exc:
      raise ValueError("unreadable TruckScenes scan {}: {}".format(scan_file, exc))
    points = np.ascontiguousarray(array[:, :3], dtype=np.float32)
    remissions = np.ascontiguousarray(
        np.rint(array[:, 3] * INTENSITY_SCALE), dtype=np.float32)
    return points, remissions

  def _merge_lidar(self, scan_file, points, remissions, ego_transform=None):
    """Append the other TruckScenes lidars of this keyframe (360 deg coverage).

    Returns ``(points, remissions, reference_count)``.  ``reference_count`` is
    the number of REFERENCE-channel points handed in, which is what
    ``scan.points_to_drop`` and the snowfall sidecar are indexed by: the merge
    happens AFTER both, so neither index is disturbed and the sidecar still binds
    to the reference cloud.

    A scan file with no sample row (a sweep pre-frame) is returned unmerged.
    A channel whose PCD is missing or unreadable is skipped with a warning: one
    broken side radar must not fail the frame, and the remaining coverage is
    still better than the blind sector.
    """
    token = self._token_by_scan.get(scan_file)
    if token is None:
      return points, remissions, int(points.shape[0])
    try:
      records = self.meta.records(token, self.lidar_merge_channels,
                                  reference=None)
    except KeyError as exc:
      # `records` needs the sample's reference-channel keyframe to build the
      # join; the index already requires that row, so this is defensive only.
      print("WARNING: lidar merge skipped {}: {}".format(token, exc))
      return points, remissions, int(points.shape[0])
    extra_points, extra_rem = [], []
    for record in records:
      try:
        array, _meta = ts_pcd.read_pcd(record["path"],
                                      fields=ts_img.LIDAR_FIELDS)
      except (OSError, ts_pcd.PcdFormatError) as exc:
        print("WARNING: lidar merge skipped {} of {}: {}"
              .format(record["channel"], token, exc))
        continue
      if array.shape[0] == 0:
        continue
      pts = nusc_radar.apply_transform(array[:, :3],
                                      record["transform"]).astype(np.float32)
      if ego_transform is not None:
        # The reference cloud was ego-warped before the merge, so the side
        # clouds need the same warp to stay in one frame.
        pts = nusc_radar.apply_transform(pts, ego_transform).astype(np.float32)
      extra_points.append(pts)
      extra_rem.append(np.ascontiguousarray(
          np.rint(array[:, 3] * INTENSITY_SCALE), dtype=np.float32))
    if not extra_points:
      return points, remissions, int(points.shape[0])
    return (np.concatenate([points] + extra_points, axis=0),
            np.concatenate([remissions] + extra_rem, axis=0),
            int(points.shape[0]))

  def _open_scan(self, scan, scan_file, sidecar_file=None, extra_points=None,
                 ego_transform=None):
    """Fill `scan` from a ``binary_compressed`` PCD, applying its sidecar.

    Mirrors the nuScenes loader: the sidecar stores only the DIFFERENCE, so the
    clean cloud is read raw and reconstructed; ``extra_points`` (snow borrowed
    onto a sweep pre-frame) and ``ego_transform`` (pre-frame compensation) are
    applied before drop_points, and drop_points must be recorded on the scan so
    `_open_label` can drop the same rows from the labels.

    With ``files.lidar_merge`` the other five lidars are appended LAST -- after
    the sidecar reconstruction, after ego compensation and after drop_points --
    so every index the sidecar and ``scan.points_to_drop`` carry stays
    reference-indexed.  `set_points` then sees one cloud, so the flip, the DA
    jitter and the random rotation are applied to the merged points as a unit.
    """
    points, remissions = self._read_scan(scan_file)
    if sidecar_file is not None:
      # `reconstruct` wants the nuScenes 5-column layout (x, y, z, remission,
      # ring).  TruckScenes has no ring, so the fifth column is zeros; the
      # sidecar's checksum covers xyz and the point count only, so it still
      # binds the sidecar to THIS scan.
      raw = np.empty((points.shape[0], 5), dtype=np.float32)
      raw[:, :3] = points
      raw[:, 3] = remissions
      raw[:, 4] = 0.0
      augmented, _label = snowfall_sidecar.reconstruct(raw,
                                                       sidecar_file=sidecar_file)
      points = augmented[:, :3]
      remissions = augmented[:, 3]
    # Raw and sidecar-reconstructed points are in the reference SENSOR frame;
    # `ego_transform` is an EGO-frame map (pre-ego -> current ego), so compose
    # sensor->ego first and the pre-frame warp on top when there is one.
    pre_map = (ego_transform @ self._ref_sensor2ego if ego_transform is not None
               else self._ref_sensor2ego)
    points = nusc_radar.apply_transform(points, pre_map).astype(np.float32)
    if extra_points is not None and extra_points.shape[0]:
      extra = nusc_radar.apply_transform(extra_points[:, :3], pre_map)
      points = np.concatenate([points, extra], axis=0)
      remissions = np.concatenate([remissions, extra_points[:, 3]], axis=0)
    if scan.drop_points is not False:
      scan.points_to_drop = np.random.randint(
          0, len(points) - 1, int(len(points) * scan.drop_points))
      points = np.delete(points, scan.points_to_drop, axis=0)
      remissions = np.delete(remissions, scan.points_to_drop)
    self._merge_reference_points = None
    if self.lidar_merge:
      points, remissions, reference = self._merge_lidar(
          scan_file, points, remissions, ego_transform=ego_transform)
      if reference != points.shape[0]:
        self._merge_reference_points = reference
    # rings=None: no calibrated beams (see module docstring).
    scan.set_points(np.ascontiguousarray(points),
                    np.ascontiguousarray(remissions), rings=None)

  def _open_label(self, scan, label_file, snow_label_file=None):
    """Label the cloud: sidecar labels, else everything clean.

    TruckScenes ships no lidarseg, so ``label_file`` is always None here.  With
    a sidecar the stored raw ids are ``CLEAN_RAW_ID``/``SNOW_RAW_ID``; without
    one every return is clean, i.e. the noise class is simply absent from that
    scan.  A plain (non-snowfall) mann run therefore learns an all-clean
    label space -- correct for a clean TruckScenes run, and the reason mann runs
    are normally started with a converted mirror.
    """
    if snow_label_file is not None:
      # A sidecar was written BEFORE `_open_scan` removed scan.points_to_drop,
      # so it is a PRE-drop array and must be thinned the same way.
      label = np.fromfile(snow_label_file, dtype=self.label_dtype).reshape((-1))
      if scan.drop_points is not False:
        label = np.delete(label, scan.points_to_drop)
      # A sidecar describes the REFERENCE cloud, which is what it was written
      # against, so it is validated against the reference count and NOT against
      # the merged length: with files.lidar_merge the appended points were added
      # after the sidecar was reconstructed and after drop_points, so they are
      # absent from the stored array.
      reference = (self._merge_reference_points
                   if self._merge_reference_points is not None
                   else scan.points.shape[0])
      if label.shape[0] != reference:
        raise ValueError("label file {} has {} rows but the reference scan has "
                         "{} points (after drop_points)"
                         .format(snow_label_file, label.shape[0], reference))
      if label.shape[0] < scan.points.shape[0]:
        # TruckScenes ships no point labels for the five non-reference lidars, and
        # the snowfall mirror only ever injected snow into the reference channel.
        # Those returns are REAL echoes, so they take the clean class -- never
        # noise, which would teach the network that a side radar is snow.
        pad = np.full(scan.points.shape[0] - label.shape[0], CLEAN_RAW_ID,
                      dtype=self.label_dtype)
        label = np.concatenate([label, pad])
    else:
      # No sidecar: derive the array from the FINAL cloud.  `scan.points` is
      # already post-drop, so dropping again would index past the end -- the
      # pre-drop indices are stale here (IndexError on a training run with
      # transform=True, i.e. drop_points on).
      label = np.full(scan.points.shape[0], CLEAN_RAW_ID, dtype=self.label_dtype)
    if label.shape[0] != scan.points.shape[0]:
      raise ValueError("label file {} has {} rows but the scan has {} points "
                       "(after drop_points)".format(snow_label_file,
                                                    label.shape[0],
                                                    scan.points.shape[0]))
    scan.set_label(label)

  # ------------------------------------------------------------------ radar
  def _radar_dilated(self, planes, valid_index=None):
    """Smear the radar image channels over their beam footprint (sensor key).

    `planes` are the planes the nuScenes loader returns, i.e. ALREADY normalized
    (occupancy-normalized when `sensor.radar_norm` is active).  Dilation runs
    here -- after rasterization, after normalization -- so a dilated pixel carries
    the MEAN of the hit values around it, and every pixel no kernel reaches keeps
    its previous value exactly.  That includes the empty-cell constant, which is
    produced by normalization BEFORE rasterization and must not be spread or
    renormalized.

    `valid_index` names the channel that marks "this cell is a measurement"
    (channel 2 of the beam-filled stack, channel 1 of the pre-frame pair).  A hit
    is only a cell that flag marks as MEASURED (1.0): :py:`radar.beam_fill` uses
    0.5 for values beamed IN, and re-dilating those would double the footprint of
    an inference.  With no valid channel -- the legacy 2-plane stack -- a hit is
    any cell that differs from the empty-cell constant.
    """
    if self.radar_dilate_az_px <= 0 or not planes:
      return planes
    planes = list(planes)
    index = (valid_index if valid_index is not None and valid_index < len(planes)
             else None)
    if index is not None:
      hit = (planes[index] >= 1.0 - 1e-6).astype(np.float32)
    else:
      hit = (~np.isclose(planes[0], self._radar_occupancy_background(0))
             ).astype(np.float32)
    if not hit.any():
      # Ablated or empty radar: nothing to spread, and the empty constant stays.
      return planes
    covered = None
    for channel in range(len(planes)):
      if channel == index:
        continue
      planes[channel], covered = ts_radar.dilate_hits(
          planes[channel], hit, self.radar_dilate_az_px,
          self.radar_dilate_row_px)
    if index is not None and covered is not None:
      # A dilated cell is a measurement OF THE SAME return, so the valid flag
      # becomes 1.0 there; the measured cells already were.
      planes[index] = np.where(covered, 1.0, planes[index]).astype(np.float32)
    return tuple(planes)

  def _radar_images(self, scene, token, aug=None, lidar_depth=None):
    """Parent radar range images, dilated when sensor.radar_dilate_az_px is set."""
    planes = super()._radar_images(scene, token, aug=aug, lidar_depth=lidar_depth)
    return self._radar_dilated(planes,
                               valid_index=2 if len(planes) >= 3 else None)

  def _radar_preframe_channels(self, scene, pre_sample_token, ego_transform,
                               pre_depth, aug=None):
    """Parent pre-frame radar pair, dilated with the same kernel."""
    planes = super()._radar_preframe_channels(scene, pre_sample_token,
                                              ego_transform, pre_depth, aug=aug)
    return self._radar_dilated(planes, valid_index=1)

  def _radar_records(self, scene, token):
    """Radar keyframe records of one sample, in the keyframe EGO frame.

    ``reference=None`` maps every radar sensor into the sample's ego frame
    (truck heading at the keyframe, z up off the vehicle) instead of the
    LIDAR_TOP_FRONT sensor frame, which is pitched 56 deg down.  The LiDAR
    range image is built from points in that SAME ego frame (see
    ``_open_scan``), so the radar raster still lands pixel-for-pixel on it.
    """
    key = (scene, token)
    if self.radar_shuffle and self._radar_shuffle_map:
      key = self._radar_shuffle_map.get(key, key)
    channels = self.radar_index.get(key, ())
    if not channels:
      return []
    return self.meta.radar_records(key[1], channels=channels,
                                   reference=None)

  def _radar_merged_raw(self, key):
    """Radar returns as nuScenes-layout ``(18, N)`` matrices (cached by the base).

    Producing the SAME matrix layout the nuScenes loader hands to
    ``project_radar``/``aggregate_radar_points`` is what keeps the radar channels
    and the end-vector of a mann run defined identically to a nuScenes run:
    positions get the full sensor->reference transform, velocities only the
    rotation (a direction), and the augmentation the LiDAR cloud got is applied by
    the inherited :meth:`_augment_radar` -- outside the cache, so radar and points
    share one draw per item.

    ``vrel_z`` is dropped (nuScenes radar reports no vertical velocity and the
    shared features use only vx/vy).  Unreadable files warn and are skipped so one
    bad PCD cannot kill an epoch.  The ``COL_VX_COMP``/``COL_VY_COMP`` columns are
    the ego-compensated relative velocity, which is what the `radar_motion` plane
    needs to project a return backwards in time.
    """
    scene, token = key
    if self.radar_empty:
      return []
    merged_points = []
    for record in self._radar_records(scene, token):
      try:
        array, _meta = ts_pcd.read_pcd(record["path"], fields=ts_radar.RADAR_FIELDS)
      except (OSError, ts_pcd.PcdFormatError) as exc:
        print("WARNING: could not read radar {}: {}".format(record["path"], exc))
        continue
      if array.shape[0] == 0:
        continue
      xyz = nusc_radar.apply_transform(array[:, :3], record["transform"])
      vel = nusc_radar.rotate_vectors(array[:, 3:6], record["transform"])
      merged = np.zeros((len(nusc_radar.RADAR_FIELDS), array.shape[0]),
                        dtype=np.float32)
      merged[nusc_radar.COL_X, :] = xyz[:, 0]
      merged[nusc_radar.COL_Y, :] = xyz[:, 1]
      merged[nusc_radar.COL_Z, :] = xyz[:, 2]
      merged[nusc_radar.COL_VX_COMP, :] = vel[:, 0]
      merged[nusc_radar.COL_VY_COMP, :] = vel[:, 1]
      merged[nusc_radar.COL_RCS, :] = array[:, 6]
      merged_points.append(merged)
    return merged_points

  def beam_elevations(self):
    """No calibrated beam ladder for TruckScenes -> uniform mapping."""
    return None


# ---------------------------------------------------------------- helpers
def dtype_of(name):
  if isinstance(name, str):
    return getattr(np, name)
  return name


class Parser:
  """Same constructor and API as :class:`dataset.nuscenes.parser.Parser`.

  ``trainer.py`` builds this with keyword arguments only, so swapping the
  dataset is a matter of the ``name`` field in the data cfg; the DataLoader
  settings are identical (drop_last=True, no pin_memory) so a mann run batches
  exactly like a nuScenes run.
  """

  def __init__(self, root, train_sequences, valid_sequences, test_sequences,
               split, labels, color_map, learning_map, learning_map_inv,
               sensor, max_points, batch_size, workers, gt=True,
               shuffle_train=False, files=None, version='v1.0-trainval'):
    # === dataset config ===
    self.root = root
    self.train_sequences = train_sequences
    self.valid_sequences = valid_sequences
    self.test_sequences = test_sequences
    self.split = split
    self.labels = labels
    self.color_map = color_map
    self.learning_map = learning_map
    self.learning_map_inv = learning_map_inv
    self.sensor = sensor
    self.max_points = max_points
    self.batch_size = batch_size
    self.workers = workers
    self.gt = gt
    self.shuffle_train = shuffle_train
    self.files = files or {}
    self.version = version or self.files.get('version', 'v1.0-trainval')
    if 'version' in self.files and self.files['version']:
      self.version = self.files['version']

    self.nclasses = len(self.learning_map_inv)

    kwargs = dict(root=root, labels=labels, color_map=color_map,
                  learning_map=learning_map,
                  learning_map_inv=learning_map_inv, sensor=sensor,
                  version=self.version, files_cfg=self.files,
                  max_points=max_points, gt=gt)

    self.train_dataset = None
    self.valid_dataset = None
    self.test_dataset = None
    self.train_loader = None
    self.valid_loader = None
    self.test_loader = None

    if split == 'train':
      self.train_dataset = TruckScenes(scenes=self.train_sequences, transform=True, **kwargs)
      self.train_loader = DataLoader(self.train_dataset, batch_size=self.batch_size,
                                     shuffle=self.shuffle_train, num_workers=self.workers,
                                     drop_last=True)
      assert len(self.train_dataset) > 0, "Empty train split"
      self.train_iter = iter(self.train_loader)
      self.valid_dataset = TruckScenes(scenes=self.valid_sequences, **kwargs)
      self.valid_loader = DataLoader(self.valid_dataset, batch_size=self.batch_size,
                                     shuffle=False, num_workers=self.workers, drop_last=True)
    elif split == 'valid':
      self.valid_dataset = TruckScenes(scenes=self.valid_sequences, **kwargs)
      self.valid_loader = DataLoader(self.valid_dataset, batch_size=self.batch_size,
                                     shuffle=False, num_workers=self.workers, drop_last=True)
    elif split == 'test':
      self.test_dataset = TruckScenes(scenes=self.test_sequences, **kwargs)
      self.test_loader = DataLoader(self.test_dataset, batch_size=self.batch_size,
                                    shuffle=False, num_workers=self.workers, drop_last=True)

    if split in ['train', 'valid'] and self.test_sequences:
      self.test_dataset = TruckScenes(scenes=self.test_sequences, **kwargs)
      self.test_loader = DataLoader(self.test_dataset, batch_size=self.batch_size,
                                    shuffle=False, num_workers=self.workers, drop_last=True)

  def get_train_batch(self):
    return next(self.train_iter)

  def get_train_set(self):
    # The trainer iterates this as a DataLoader (`for i, batch in
    # enumerate(train_loader)` in modules/trainer.py::train_epoch), exactly as
    # the nuScenes parser returns `self.trainloader`.  Returning the dataset
    # instead yields one un-batched sample per iteration, so KNN_conv receives
    # a (7, 1, 6, 1920) view of a single range image and dies with
    # "invalid input size" on the very first batch.
    return self.train_loader

  def get_valid_batch(self):
    return iter(self.valid_loader).next()

  def get_valid_set(self):
    # See get_train_set: modules/trainer.py::validate() iterates a loader.
    return self.valid_loader

  def get_test_batch(self):
    return iter(self.test_loader).next()

  def get_test_set(self):
    # See get_train_set: a set getter must hand out a loader, never a dataset.
    return self.test_loader

  # The size getters count ITERATIONS, not scans, exactly like the nuScenes
  # parser (`len(self.trainloader)`).  modules/trainer.py:265 feeds this into
  # warmupLR as `steps_per_epoch`, so a sample count would stretch the warmup
  # and the lr_decay slope by a factor of batch_size.  0 when the split has no
  # loader, rather than a TypeError on len(None).
  def get_train_size(self):
    return len(self.train_loader) if self.train_loader is not None else 0

  def get_valid_size(self):
    return len(self.valid_loader) if self.valid_loader is not None else 0

  def get_test_size(self):
    return len(self.test_loader) if self.test_loader is not None else 0

  def get_n_classes(self):
    return self.nclasses

  def get_original_class_string(self, idx):
    return self.labels[idx]

  def get_xentropy_class_string(self, idx):
    return self.labels[self.learning_map_inv[idx]]

  def to_original(self, label):
    return NuScenes.map(label, self.learning_map_inv)

  def to_xentropy(self, label):
    return NuScenes.map(label, self.learning_map)

  def to_color(self, label):
    return NuScenes.map(NuScenes.map(label, self.learning_map_inv), self.color_map)


# Back-compatible alias: a TruckScenes run has no `lidarseg`-style class
# table, but the trainer and the scripts reference the nuScenes names.
Dataset = TruckScenes
