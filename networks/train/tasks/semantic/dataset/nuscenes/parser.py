# This file is covered by the LICENSE file in the root of this project.
#
# nuScenes-lidarseg dataset parser.
#
# Drop-in sibling of dataset/kitti/parser.py: it exposes exactly the same
# `Parser` / Dataset surface and returns the same 16-tuple per item, so
# trainer.py, user.py and FourDenoiseNet need no dataset-specific code.
#
# Differences from KITTI (all handled here):
#   * Scenes are strings ("scene-0001"), not zero-padded integer sequences.
#   * Scans are one flat folder (samples/LIDAR_TOP) instead of per-sequence dirs.
#   * Labels are FLAT (lidarseg/<version>/<sample_data_token>_lidarseg.bin) and
#     stored as uint8, one class id per point (no instance bits).
#   * Scan stems are log+timestamp names, NOT the sample token, so both scan and
#     label paths come from the metadata tables (shared build_index helper).
#   * Only 2Hz keyframes carry labels.
#   * The "previous" frame is the previous *keyframe in the same scene*.

import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset
from common.laserscan import LaserScan, SemLaserScan
from common.dataset_paths import build_index
from dataset.nuscenes import sidecar as snowfall_sidecar
from dataset.nuscenes import radar as nusc_radar

EXTENSIONS_SCAN = ['.pcd.bin', '.bin']
EXTENSIONS_LABEL = ['_lidarseg.bin', '.label']


def is_scan(filename):
  return any(filename.endswith(ext) for ext in EXTENSIONS_SCAN)


def is_label(filename):
  return any(filename.endswith(ext) for ext in EXTENSIONS_LABEL)


def build_sample_data_index(sample_data_tbl, calib_by_token, channel_by_calib,
                            channels, lidar_channel='LIDAR_TOP'):
  """One pass over the ``sample_data`` table -> radar buckets + lidar map.

  Returns ``(radar_by_key, lidar_token_by_sample)``:
    * ``radar_by_key``: ``(sample_token, channel) -> [sample_data records]`` in
      table order, i.e. exactly the hits
      :func:`dataset.nuscenes.radar.find_radar_files` collects, so a lookup
      that prefers ``is_key_frame`` rows yields the same record;
    * ``lidar_token_by_sample``: ``sample_token -> keyframe LIDAR_TOP record``,
      the calibration anchor for the radar->lidar transform.

  ``find_radar_files()`` scans the WHOLE table per (sample_token, channel), so
  calling it once per keyframe per channel costs 34149 x 2 x ~1.3M iterations
  (~9e10) on the real 1.35 GB ``sample_data.json`` -- startup burned hours of
  100 % CPU without ever reaching an epoch.  Here the table is walked once and
  only rows of the requested channels are bucketed, so the dict stays small
  while every lookup is O(1).
  """
  wanted = set(channels)
  radar_by_key = {}
  lidar_token_by_sample = {}
  for sd in sample_data_tbl:
    channel = nusc_radar.channel_of_record(sd, calib_by_token, channel_by_calib)
    if channel in wanted:
      radar_by_key.setdefault((sd.get("sample_token"), channel), []).append(sd)
    elif channel == lidar_channel and sd.get("is_key_frame"):
      lidar_token_by_sample[sd["sample_token"]] = sd
  return radar_by_key, lidar_token_by_sample


# Classes that trigger the horizontal-flip augmentation in `my_collate`.
# KITTI flipped frames containing moving vehicles (classes 12/5/8); here the
# only meaningful "interesting" class is the positive weather-noise class (2).
# NOTE: `my_collate` is not wired into the DataLoaders (same as upstream), so
# this is only used if a caller passes collate_fn=my_collate explicitly.
FLIP_CLASSES = [2]


def my_collate(batch):
    data = [item[0] for item in batch]
    project_mask = [item[1] for item in batch]
    proj_labels = [item[2] for item in batch]
    data = torch.stack(data, dim=0)
    project_mask = torch.stack(project_mask, dim=0)
    proj_labels = torch.stack(proj_labels, dim=0)

    to_augment_unique = torch.tensor([], dtype=torch.long)
    for cls in FLIP_CLASSES:
        hits = (proj_labels == cls).nonzero()
        if hits.numel() > 0:
            to_augment_unique = torch.cat((to_augment_unique, torch.unique(hits[:, 0])), dim=0)
    to_augment_unique = torch.unique(to_augment_unique)

    for k in to_augment_unique:
        data = torch.cat((data, torch.flip(data[k.item()], [2]).unsqueeze(0)), dim=0)
        proj_labels = torch.cat((proj_labels, torch.flip(proj_labels[k.item()], [1]).unsqueeze(0)), dim=0)
        project_mask = torch.cat((project_mask, torch.flip(project_mask[k.item()], [1]).unsqueeze(0)), dim=0)

    return data, project_mask, proj_labels


def _load_json(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(
            "nuScenes metadata table not found: {}\n"
            "Pass --dataset pointing at the nuScenes root that contains "
            "<version>/sample.json, <version>/scene.json, ...".format(path))
    with open(path, 'r') as f:
        return json.load(f)


class NuScenesWeather:
    """scene name -> weather description index (from scene.json).

    Used only for *reporting*: snow-only / rain-only metrics come from the one
    trained noise-vs-clean model, filtered by these scene lists.
    """

    def __init__(self, scene_descriptions, keywords=None):
        # scene_descriptions: {scene_name: description}
        self.descriptions = scene_descriptions
        self.keywords = keywords or {
            'snow': ['snow', 'snowy'],
            'rain': ['rain', 'rainy', 'wet'],
            'fog': ['fog', 'foggy', 'mist'],
        }

    def scenes_matching(self, key):
        kws = self.keywords.get(key, [key])
        out = []
        for name, desc in self.descriptions.items():
            d = (desc or '').lower()
            if any(kw in d for kw in kws):
                out.append(name)
        return sorted(out)

    def key_for(self, scene_name):
        """Return the first weather keyword group matching this scene, else 'clear'."""
        d = (self.descriptions.get(scene_name, '') or '').lower()
        for key, kws in self.keywords.items():
            if any(kw in d for kw in kws):
                return key
        return 'clear'


class NuScenes(Dataset):

  def __init__(self, root,             # nuScenes dataroot
               scenes,                 # list of scene names for this split
               labels,                 # label dict
               color_map,              # colors dict bgr
               learning_map,           # raw -> xentropy
               learning_map_inv,       # xentropy -> raw
               sensor,                 # sensor params
               version="v1.0-trainval",
               files_cfg=None,         # the `files:` block from the data yaml
               max_points=40000,
               gt=True,
               transform=False):

    self.root = root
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

    # ---- optional radar fusion ------------------------------------------
    # With `use_radar` the projection carries TWO extra channels APPENDED after
    # the historical five:
    #     range, x, y, z, intensity, rcs, velocity
    # so the model's input width grows from 5 to 7 and `img_means`/`img_stds`
    # must have the two radar constants concatenated onto them.  Appending keeps
    # index 4 = lidar intensity and indices 5/6 = the radar pair, so the five
    # existing normalisation constants keep addressing the same channels.  With
    # the flag off the tensor is byte-for-byte what it always was, so existing
    # configs, checkpoints and tests keep working.
    self.use_radar = bool(sensor.get("use_radar", False))
    self.radar_channels = list(sensor.get("radar_channels",
                                          [nusc_radar.RADAR_REF_CHANNEL]))
    expected = 5 + (2 if self.use_radar else 0)
    if self.sensor_img_means.numel() != expected or \
            self.sensor_img_stds.numel() != expected:
        raise ValueError(
            "sensor.img_means/img_stds have {} entries but use_radar={} "
            "requires {} channels (range, x, y, z, intensity{}). "
            "APPEND the two radar constants to both lists in the ARCH "
            "config's `dataset.sensor` block."
            .format(self.sensor_img_means.numel(), self.use_radar, expected,
                    ", rcs, velocity" if self.use_radar else ""))
    self.max_points = max_points
    self.gt = gt
    self.transform = transform
    self.version = version

    files_cfg = files_cfg or {}
    self.files_cfg = files_cfg
    self.scan_feature_dim = int(files_cfg.get("scan_feature_dim", 5))
    self.scan_use_channels = int(files_cfg.get("scan_use_channels", 4))
    self.label_dtype = _dtype(files_cfg.get("label_dtype", "uint8"))
    self.label_has_instance = bool(files_cfg.get("label_has_instance", False))
    self.label_ext = files_cfg.get("label_ext", "_lidarseg.bin")

    # ---- synthetic snowfall (tools/make_snowfall_nuscenes.py) -----------
    # When `snowfall_dir` is set, scans whose sidecar exists are REPLACED by
    # their augmented version and the sidecar's own annotation is folded into
    # the labels as raw 32 (see config/labels/nuscenes-lidarseg.yaml).  Scans
    # without a sidecar are left untouched, which is what makes it possible to
    # mix augmented and plain scenes in one split.
    self.snowfall_dir = files_cfg.get("snowfall_dir")
    self.snowfall_raw_id = int(files_cfg.get("snowfall_raw_id", 32))
    self.snowfall_fraction = float(files_cfg.get("snowfall_fraction", 1.0))
    # NOTE a sidecar indexes an input ordered by RING, but that does NOT make
    # `scan_use_channels` matter: `_open_scan` reads the raw file at
    # `scan_feature_dim` width on its own (the ring column is needed only to
    # reconstruct, and `set_points` takes just xyz + intensity).  So snowfall
    # works with `scan_use_channels: 4`, which is what the network sees.

    self.dataset_size = 0
    self.index_mapping = {}
    self.scan_files = {}
    self.label_files = {}
    self.sample_tokens = {}
    self.item_scene = []
    self.n_snow_scans = 0

    self.nclasses = len(self.learning_map_inv)

    if not os.path.isdir(self.root):
        raise ValueError("Dataset root does not exist: {}! Exiting...".format(self.root))
    print("nuScenes root exists! Using data from %s" % self.root)

    assert isinstance(self.labels, dict)
    assert isinstance(self.color_map, dict)
    assert isinstance(self.learning_map, dict)
    assert isinstance(self.scenes, list)

    # ---- metadata-driven keyframe index (SHARED with Layout) ------------
    # `build_index` is the single source of truth for scan/label paths: real
    # nuScenes names scans after a log+timestamp, not after the token, and keeps
    # lidarseg files flat, so paths can only come from the metadata tables.
    # Layout (used by DROR_infer.py, evaluate_iou.py, utils/visualize.py) calls
    # the same function, so the two can no longer disagree.
    scenes_tbl = _load_json(os.path.join(self.root, self.version, "scene.json"))
    self.scene_descriptions = {s["name"]: s.get("description", "")
                               for s in scenes_tbl}
    by_scene = build_index(self.root, self.version, self.scenes, gt=self.gt,
                           lidar_channel=self.files_cfg.get("lidar_channel",
                                                            "LIDAR_TOP"))

    dataset_index = 0
    for scene in self.scenes:
        entries = by_scene.get(scene, [])
        if len(entries) == 0:
            print("WARNING: scene {} has no LIDAR_TOP keyframes for version {}".format(scene, self.version))
            continue
        scan_files = [e[2] for e in entries]
        label_files = [e[3] for e in entries]
        tokens = [e[1] for e in entries]
        if self.gt:
            assert len(scan_files) == len(label_files)
        n_used_files = len(scan_files)
        for start_index in range(n_used_files):
            self.index_mapping[dataset_index] = (scene, start_index)
            dataset_index += 1
        self.dataset_size += n_used_files
        self.scan_files[scene] = scan_files
        self.label_files[scene] = label_files
        self.sample_tokens[scene] = tokens

    # ---- optional radar: metadata index keyed by SAMPLE TOKEN ------------
    # Radar records live in sample_data.json just like the lidar ones (one row
    # per channel per sweep), so they are found by (sample_token, channel)
    # rather than by a path template.  Only built when the flag is on, so a
    # lidar-only run never reads radar.json.
    self.radar_index = {}
    if self.use_radar:
        self._build_radar_index()

    # Count which keyframes actually have a sidecar, so a run that silently
    # augmented nothing is visible at startup rather than after an epoch.
    if self.snowfall_dir:
        # Key on the SAMPLE TOKEN: make_snowfall_nuscenes.py mirrors the
        # dataset under <snowfall_dir>/snowfall/<scene>/<token>.snow.npz, so
        # the sidecar name is not derivable from the scan file name (real
        # scan stems are '<log>__LIDAR_TOP__<timestamp>', not tokens).
        self.snow_sidecar_by_scan = {}
        self.snow_sidecar_by_key = {}
        for scene, scans in self.scan_files.items():
            for scan_file, token in zip(scans, self.sample_tokens[scene]):
                sc, lbl = snowfall_sidecar.mirror_paths(self.snowfall_dir,
                                                        scene, token)
                # Require BOTH files, matching evaluate_iou.snowfall_paths() and
                # DROR_infer.snowfall_sidecar_for().  Testing the sidecar alone
                # let a crash between the converter's two writes look like a
                # usable keyframe, and the mismatch then surfaced as a
                # FileNotFoundError in _open_label() part-way through an epoch
                # instead of at startup.
                if os.path.isfile(sc) and os.path.isfile(lbl):
                    self.snow_sidecar_by_scan[scan_file] = (sc, lbl)
                    self.snow_sidecar_by_key[(scene, token)] = (sc, lbl)
        self.n_snow_scans = len(self.snow_sidecar_by_scan)
        if self.n_snow_scans == 0:
            print("WARNING: files.snowfall_dir={} is set but NO sidecar was "
                  "found for the {} keyframes in this split; training will "
                  "see plain nuScenes only.".format(self.snowfall_dir,
                                                     self.dataset_size))
        elif self.n_snow_scans < self.dataset_size // 10:
            # Below 10 % coverage the run is effectively plain training while
            # still reporting a snow class, so make it impossible to miss.
            print("WARNING: only {} of {} keyframes have a snowfall sidecar; "
                  "this is close to plain nuScenes training"
                  .format(self.n_snow_scans, self.dataset_size))
        else:
            print("snowfall: {} of {} keyframes have a sidecar (raw id {})"
                  .format(self.n_snow_scans, self.dataset_size,
                          self.snowfall_raw_id))
    else:
        self.snow_sidecar_by_scan = {}

    print("Using {} keyframes from {} scenes".format(self.dataset_size, len(self.scenes)))

    # weather index (reporting only)
    self.weather = NuScenesWeather(self.scene_descriptions)

  # ---------------------------------------------------------------------
  def _build_radar_index(self):
    """Map (scene, sample_token) -> radar file info for each requested channel.

    Reads the metadata tables the parser already trusts and resolves everything
    through calibrated_sensor/ego_pose, so NOTHING is derived from a filename.
    """
    ver_dir = os.path.join(self.root, self.version)
    sample_data_tbl = _load_json(os.path.join(ver_dir, "sample_data.json"))
    calib_tbl = _load_json(os.path.join(ver_dir, "calibrated_sensor.json"))
    pose_tbl = _load_json(os.path.join(ver_dir, "ego_pose.json"))
    sensor_tbl = _load_json(os.path.join(ver_dir, "sensor.json"))
    calib_by_token = {c["token"]: c for c in calib_tbl}
    pose_by_token = {p["token"]: p for p in pose_tbl}
    # Real sample_data records carry NO `channel`: it is on sensor.json, reached
    # through calibrated_sensor.json.  Resolving it here once keeps every
    # channel lookup correct on the real download (see radar.channel_of_record).
    channel_by_calib = nusc_radar.channel_by_calibrated_sensor(calib_tbl,
                                                              sensor_tbl)

    # Single pass over sample_data for both the radar buckets and the lidar
    # reference records; see build_sample_data_index for why a per-keyframe
    # find_radar_files() scan is unusable at real-download size.
    lidar_channel = self.files_cfg.get("lidar_channel", "LIDAR_TOP")
    radar_by_key, lidar_token_by_sample = build_sample_data_index(
        sample_data_tbl, calib_by_token, channel_by_calib,
        self.radar_channels, lidar_channel)

    n_missing = 0
    for scene in self.scenes:
        for token in self.sample_tokens.get(scene, []):
            lidar_sd = lidar_token_by_sample.get(token)
            if lidar_sd is None:
                n_missing += 1
                continue
            per_channel = []
            for channel in self.radar_channels:
                # Same records find_radar_files() would return, and the same
                # keyframe preference: the keyframe record when present, the
                # sweeps otherwise.
                hits = radar_by_key.get((token, channel), [])
                if not hits:
                    continue
                keyframes = [sd for sd in hits if sd.get("is_key_frame")]
                sd = (keyframes or hits)[0]
                calib = calib_by_token.get(sd["calibrated_sensor_token"])
                pose = pose_by_token.get(sd["ego_pose_token"])
                lidar_calib = calib_by_token.get(
                    lidar_sd["calibrated_sensor_token"])
                lidar_pose = pose_by_token.get(lidar_sd["ego_pose_token"])
                if None in (calib, pose, lidar_calib, lidar_pose):
                    continue
                T = nusc_radar.radar_to_lidar_matrix(
                    calib, pose, lidar_calib, lidar_pose)
                per_channel.append({
                    "path": os.path.join(self.root, sd["filename"]),
                    "T": T,
                    "channel": channel,
                })
            if per_channel:
                self.radar_index[(scene, token)] = per_channel

    total = sum(len(self.sample_tokens.get(s, [])) for s in self.scenes)
    if not self.radar_index:
        print("WARNING: use_radar=True but no radar sample_data was found for "
              "the {} keyframes in this split; the two radar channels will be "
              "all zeros. Check that samples/RADAR_* is extracted and that "
              "radar_channels={} matches the download."
              .format(total, self.radar_channels))
    else:
        print("radar: {} of {} keyframes have {} channel(s) [{}]"
              .format(len(self.radar_index), total, len(self.radar_channels),
                      ", ".join(self.radar_channels)))
        if n_missing:
            print("radar: {} keyframes had no lidar reference record and were "
                  "left radar-less".format(n_missing))

  def _radar_images(self, scene, token):
    """(rcs, velocity) range images for one keyframe, in the lidar frame.

    Returns two (H, W) float32 arrays, zero where radar saw nothing.  Several
    returns in one cell are collapsed to the highest-RCS one (see
    dataset/nuscenes/radar.project_radar).
    """
    entries = self.radar_index.get((scene, token), [])
    if not entries:
        return (np.zeros((self.sensor_img_H, self.sensor_img_W), np.float32),
                np.zeros((self.sensor_img_H, self.sensor_img_W), np.float32))
    rcs_imgs, vel_imgs = [], []
    for entry in entries:
        try:
            points = nusc_radar.read_radar_file(entry["path"])
        except (OSError, nusc_radar.RadarFormatError) as exc:
            # A single unreadable radar file must not kill a training epoch.
            print("WARNING: could not read radar {}: {}".format(
                entry["path"], exc))
            continue
        if points.shape[1] == 0:
            continue
        xyz = nusc_radar.apply_transform(
            points[[nusc_radar.COL_X, nusc_radar.COL_Y, nusc_radar.COL_Z],
                   :].T, entry["T"])
        # Velocities are a DIRECTION, so only the rotation applies.  Rotating
        # positions without the velocity vector would leave the channel looking
        # the wrong way -- a silent geometric bug.  Radar reports no vertical
        # velocity, so the z component is zero; rotating the padded 3-vector
        # (rather than a 2-vector) is what makes the result correct, because
        # the rotation mixes x and y with z.
        vel_xy = points[[nusc_radar.COL_VX_COMP, nusc_radar.COL_VY_COMP], :].T
        vel3 = np.zeros((vel_xy.shape[0], 3), dtype=np.float64)
        vel3[:, :2] = vel_xy
        vel3 = nusc_radar.rotate_vectors(vel3, entry["T"])
        vel = vel3[:, :2]
        merged = points.copy()
        merged[[nusc_radar.COL_X, nusc_radar.COL_Y, nusc_radar.COL_Z], :] = \
            xyz.T
        merged[[nusc_radar.COL_VX_COMP, nusc_radar.COL_VY_COMP], :] = vel.T
        rcs, v, _mask = nusc_radar.project_radar(
            merged, self.sensor_img_H, self.sensor_img_W,
            self.sensor_fov_up, self.sensor_fov_down)
        rcs_imgs.append(rcs)
        vel_imgs.append(v)
    if not rcs_imgs:
        return (np.zeros((self.sensor_img_H, self.sensor_img_W), np.float32),
                np.zeros((self.sensor_img_H, self.sensor_img_W), np.float32))
    # Merge channels: keep the strongest RCS per cell, and the velocity of that
    # same return is not tracked across channels, so average the non-empty ones.
    rcs = np.maximum.reduce(rcs_imgs)
    stacked = np.stack(vel_imgs)
    occupied = stacked != 0.0
    counts = occupied.sum(axis=0)
    vel = np.where(counts > 0, stacked.sum(axis=0) / np.maximum(counts, 1), 0.0)
    return rcs.astype(np.float32), vel.astype(np.float32)

  def _stack_channels(self, proj_range, proj_xyz, proj_remission, scene,
                      sample_token):
    """Assemble the (C, H, W) normalised input tensor for one keyframe.

    Lidar-only (the default) this is the historical 5 channels::

        range, x, y, z, intensity

    With ``use_radar`` the two radar channels are APPENDED::

        range, x, y, z, intensity, rcs, velocity

    Radar is appended (not inserted) so that ``img_means``/``img_stds`` can be
    extended by simply concatenating the two radar constants onto the existing
    five -- index 4 stays the lidar intensity, and indices 5/6 are the new
    radar channels.  Inserting the radar pair in the middle would silently
    normalise RCS with the *intensity* constants while leaving the real radar
    constants addressing the wrong channel.

    The network does not consume the tensor positionally: ``NN.forward`` selects
    the geometry channels plus the radar channels by index (see the
    ``geom_idx``/``radar_idx`` block there), so the lidar intensity at index 4
    is ignored by the KNN branch exactly as it always was.
    """
    lidar = [proj_range.unsqueeze(0).clone(),
             proj_xyz.clone().permute(2, 0, 1),
             proj_remission.unsqueeze(0).clone()]
    if self.use_radar:
        rcs, vel = self._radar_images(scene, sample_token)
        radar = [torch.from_numpy(rcs).unsqueeze(0),
                 torch.from_numpy(vel).unsqueeze(0)]
        proj = torch.cat(lidar + radar)
        if proj.shape[0] != 7:
            raise ValueError(
                "use_radar expects a 7-channel stack (range, x, y, z, "
                "intensity, rcs, velocity) but built {} channels"
                .format(proj.shape[0]))
    else:
        proj = torch.cat(lidar)
    return (proj - self.sensor_img_means[:, None, None]) / \
        self.sensor_img_stds[:, None, None]
  def _make_scan(self, DA=False, flip_sign=False, rot=False, drop_points=False,
                 jitter_x=0, jitter_y=0, jitter_z=0):
    if self.gt:
        return SemLaserScan(self.color_map,
                            project=True,
                            H=self.sensor_img_H,
                            W=self.sensor_img_W,
                            fov_up=self.sensor_fov_up,
                            fov_down=self.sensor_fov_down,
                            DA=DA, flip_sign=flip_sign, drop_points=drop_points,
                            jitter_x=jitter_x, jitter_y=jitter_y, jitter_z=jitter_z,
                            feature_dim=self.scan_feature_dim,
                            use_channels=self.scan_use_channels,
                            label_dtype=self.label_dtype,
                            label_has_instance=self.label_has_instance,
                            label_ext=self.label_ext)
    return LaserScan(project=True,
                     H=self.sensor_img_H,
                     W=self.sensor_img_W,
                     fov_up=self.sensor_fov_up,
                     fov_down=self.sensor_fov_down,
                     DA=DA, rot=rot, flip_sign=flip_sign, drop_points=drop_points,
                     jitter_x=jitter_x, jitter_y=jitter_y, jitter_z=jitter_z,
                     feature_dim=self.scan_feature_dim,
                     use_channels=self.scan_use_channels)

  def _open_scan(self, scan, scan_file, sidecar_file=None):
    """Fill `scan`/`scan from `scan_file`, applying its sidecar when present.

    The sidecar path bypasses ``open_scan``'s file reader because the augmented
    cloud no longer exists on disk: the sidecar stores only the DIFFERENCE (see
    dataset/nuscenes/sidecar.py), so the original scan is read raw -- ring
    column INCLUDED, which is why snowfall requires
    ``scan_use_channels == scan_feature_dim`` -- and then reconstructed.
    """
    if sidecar_file is None:
      scan.open_scan(scan_file)
      return
    # Read ALL stored columns (not `scan_use_channels`): the ring column is
    # what `augment` masked on, so the sidecar's index is only valid against an
    # array carrying it.
    raw = np.fromfile(scan_file, dtype=np.float32)
    raw = raw.reshape((-1, self.scan_feature_dim))
    augmented, _label = snowfall_sidecar.reconstruct(
        raw, sidecar_file=sidecar_file)
    points = augmented[:, :3]
    remissions = augmented[:, 3]
    # Mirror open_scan's drop_points handling EXACTLY (including storing
    # `points_to_drop`, which `_open_label` and `open_label` both consume) --
    # otherwise the transform's point dropping is applied to the cloud but the
    # labels keep their original length and set_label raises.
    if scan.drop_points is not False:
      scan.points_to_drop = np.random.randint(
          0, len(points) - 1, int(len(points) * scan.drop_points))
      points = np.delete(points, scan.points_to_drop, axis=0)
      remissions = np.delete(remissions, scan.points_to_drop)
    # set_points applies the same flip/jitter/rotation flags open_scan would
    # have, and projects, so the two paths stay equivalent.
    scan.set_points(np.ascontiguousarray(points),
                    np.ascontiguousarray(remissions))

  def _open_label(self, scan, label_file, snow_label_file=None):
    """Fill `scan`'s labels from `label_file` (or the augmented copy)."""
    if snow_label_file is None:
      scan.open_label(label_file)
      return
    label = np.fromfile(snow_label_file, dtype=self.label_dtype)
    label = label.reshape((-1))
    # Mirror open_label: the training transform may have dropped points from the
    # cloud, and the labels must lose the same ones or `_store_sem_label`
    # raises "Scan and Label don't contain same number of points".
    if scan.drop_points is not False:
      label = np.delete(label, scan.points_to_drop)
    scan.set_label(label)

  def __getitem__(self, dataset_index):
    scene, start_index = self.index_mapping[dataset_index]

    DA = False
    flip_sign = False
    rot = False
    drop_points = False
    jitter_x = jitter_y = jitter_z = 0
    if self.transform:
        if random() > 0.5:
            if random() > 0.5:
                DA = True
                jitter_x = _uniform(-5, 5)
                jitter_y = _uniform(-3, 3)
                jitter_z = _uniform(-1, 0)
            if random() > 0.5:
                flip_sign = True
            if random() > 0.5:
                rot = True
            drop_points = _uniform(0, 0.5)

    scan_file = self.scan_files[scene][start_index]
    label_file = self.label_files[scene][start_index] if self.gt else None

    snow_paths = self.snow_sidecar_by_scan.get(scan_file)
    snow_sidecar_file, snow_label_file = snow_paths if snow_paths else (None, None)

    scan = self._make_scan(DA=DA, flip_sign=flip_sign, rot=rot, drop_points=drop_points,
                           jitter_x=jitter_x, jitter_y=jitter_y, jitter_z=jitter_z)
    self._open_scan(scan, scan_file, snow_sidecar_file)

    if self.gt:
        self._open_label(scan, label_file, snow_label_file)
        scan.sem_label = self.map(scan.sem_label, self.learning_map)
        scan.proj_sem_label = self.map(scan.proj_sem_label, self.learning_map)

    unproj_n_points = scan.points.shape[0]
    # KITTI's 150k padding hid this, but nuScenes keyframes vary a lot in size
    # (~25k..45k points).  Fail loudly instead of silently corrupting the
    # scan<->label correspondence or exploding with a broadcast error.
    if unproj_n_points > self.max_points:
        raise ValueError(
            "Scan {} has {} points which exceeds dataset.max_points={}. "
            "Raise max_points in the arch config (e.g. \"max_points: {}\")."
            .format(os.path.basename(scan_file), unproj_n_points, self.max_points,
                    int(round(unproj_n_points * 1.5, -3))))
    unproj_xyz = torch.full((self.max_points, 3), -1.0, dtype=torch.float)
    unproj_xyz[:unproj_n_points] = torch.from_numpy(scan.points)
    unproj_range = torch.full([self.max_points], -1.0, dtype=torch.float)
    unproj_range[:unproj_n_points] = torch.from_numpy(scan.unproj_range)
    unproj_remissions = torch.full([self.max_points], -1.0, dtype=torch.float)
    unproj_remissions[:unproj_n_points] = torch.from_numpy(scan.remissions)
    if self.gt:
        unproj_labels = torch.full([self.max_points], -1.0, dtype=torch.int32)
        unproj_labels[:unproj_n_points] = torch.from_numpy(scan.sem_label.astype(np.int32))
    else:
        unproj_labels = []

    proj_range = torch.from_numpy(scan.proj_range).clone()
    proj_xyz = torch.from_numpy(scan.proj_xyz).clone()
    proj_remission = torch.from_numpy(scan.proj_remission).clone()
    proj_mask = torch.from_numpy(scan.proj_mask)
    if self.gt:
        proj_labels = torch.from_numpy(scan.proj_sem_label).clone()
        proj_labels = proj_labels * proj_mask
    else:
        proj_labels = []
    proj_x = torch.full([self.max_points], -1, dtype=torch.long)
    proj_x[:unproj_n_points] = torch.from_numpy(scan.proj_x)
    proj_y = torch.full([self.max_points], -1, dtype=torch.long)
    proj_y[:unproj_n_points] = torch.from_numpy(scan.proj_y)

    # The sample token is needed (not just the scan stem) to look up radar
    # records, which are keyed by sample in sample_data.json.
    sample_token = self.sample_tokens[scene][start_index]

    proj_full = self._stack_channels(proj_range, proj_xyz, proj_remission,
                                     scene, sample_token)

    # previous keyframe in the same scene (self-duplicate at the very start)
    if start_index > 0:
        pre_scan_file = self.scan_files[scene][start_index - 1]
        pre_sample_token = self.sample_tokens[scene][start_index - 1]
    else:
        pre_scan_file = self.scan_files[scene][start_index]
        pre_sample_token = sample_token
    pre_paths = self.snow_sidecar_by_scan.get(pre_scan_file)
    self._open_scan(scan, pre_scan_file,
                    pre_paths[0] if pre_paths else None)
    pre_proj_range = torch.from_numpy(scan.proj_range).clone()
    pre_proj_xyz = torch.from_numpy(scan.proj_xyz).clone()
    pre_proj_remission = torch.from_numpy(scan.proj_remission).clone()
    pre_proj_full = self._stack_channels(pre_proj_range, pre_proj_xyz,
                                         pre_proj_remission, scene,
                                         pre_sample_token)

    # Zero the LIDAR channels outside the lidar mask (historical behaviour: the
    # mask is the lidar's valid-return mask, so range/xyz/intensity are only
    # meaningful where a lidar point landed).  The radar channels must NOT be
    # masked by it: radar sees cells lidar cannot, which is the entire point of
    # adding them, and zeroing them with the lidar mask silently discards that
    # complementary coverage.  Their own occupancy is already encoded by the
    # value zero (no radar return -> the zero-mean normalisation constant).
    if self.use_radar:
        lidar_chans = proj_full.shape[0] - 2
        masked = proj_full.clone()
        masked[:lidar_chans] = proj_full[:lidar_chans] * proj_mask.float()
        proj_full = masked
    else:
        proj_full = proj_full * proj_mask.float()

    # identifiers: path_seq = scene name, path_name = '<scan stem>.label'.
    # NOTE the stem is NOT the sample token on real nuScenes: scans are named
    # '<log>__LIDAR_TOP__<timestamp>.pcd.bin', so the stem is that whole string.
    # It is still a stable unique key, and every writer/reader derives the
    # prediction file name the same way (Layout.scan_token), so pairing holds.
    token = os.path.basename(scan_file).replace(".pcd.bin", "").replace(".bin", "")
    path_seq = scene
    path_name = token + ".label"

    return proj_full, pre_proj_full, proj_mask, proj_labels, unproj_labels, path_seq, path_name, proj_x, proj_y, proj_range, \
           unproj_range, proj_xyz, unproj_xyz, proj_remission, unproj_remissions, unproj_n_points

  def __len__(self):
    return self.dataset_size

  @staticmethod
  def map(label, mapdict):
    maxkey = 0
    nel = 1
    for key, data in mapdict.items():
      if isinstance(data, list):
        nel = len(data)
      if key > maxkey:
        maxkey = key
    if nel > 1:
      lut = np.zeros((maxkey + 100, nel), dtype=np.int32)
    else:
      lut = np.zeros((maxkey + 100), dtype=np.int32)
    for key, data in mapdict.items():
      try:
        lut[key] = data
      except IndexError:
        print("Wrong key ", key)
    return lut[label]


class Parser():
  def __init__(self, root, train_sequences, valid_sequences, test_sequences,
               split, labels, color_map, learning_map, learning_map_inv,
               sensor, max_points, batch_size, workers, gt=True,
               shuffle_train=False, files=None, version="v1.0-trainval"):
    super(Parser, self).__init__()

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
    self.version = version or self.files.get("version", "v1.0-trainval")

    if "version" in self.files and self.files["version"]:
        self.version = self.files["version"]

    self.nclasses = len(self.learning_map_inv)

    kwargs = dict(root=self.root, labels=self.labels, color_map=self.color_map,
                  learning_map=self.learning_map,
                  learning_map_inv=self.learning_map_inv,
                  sensor=self.sensor, version=self.version,
                  files_cfg=self.files, max_points=max_points, gt=self.gt)

    if self.split == 'train':
      self.train_dataset = NuScenes(scenes=self.train_sequences, transform=True, **kwargs)
      self.trainloader = torch.utils.data.DataLoader(
          self.train_dataset, batch_size=self.batch_size,
          shuffle=self.shuffle_train, num_workers=self.workers, drop_last=True)
      assert len(self.trainloader) > 0
      self.trainiter = iter(self.trainloader)

      self.valid_dataset = NuScenes(scenes=self.valid_sequences, **kwargs)
      self.validloader = torch.utils.data.DataLoader(
          self.valid_dataset, batch_size=self.batch_size,
          shuffle=False, num_workers=self.workers, drop_last=True)
      assert len(self.validloader) > 0
      self.validiter = iter(self.validloader)

    if self.split == 'valid':
      self.valid_dataset = NuScenes(scenes=self.valid_sequences, **kwargs)
      self.validloader = torch.utils.data.DataLoader(
          self.valid_dataset, batch_size=self.batch_size,
          shuffle=False, num_workers=self.workers, drop_last=True)
      assert len(self.validloader) > 0
      self.validiter = iter(self.validloader)

    if self.split == 'test':
      if self.test_sequences:
        self.test_dataset = NuScenes(scenes=self.test_sequences, **kwargs)
        self.testloader = torch.utils.data.DataLoader(
            self.test_dataset, batch_size=self.batch_size,
            shuffle=False, num_workers=self.workers, drop_last=True)
        assert len(self.testloader) > 0
        self.testiter = iter(self.testloader)

  def get_train_batch(self):
    return next(self.trainiter)

  def get_train_set(self):
    return self.trainloader

  def get_valid_batch(self):
    return next(self.validiter)

  def get_valid_set(self):
    return self.validloader

  def get_test_batch(self):
    return next(self.testiter)

  def get_test_set(self):
    return self.testloader

  def get_train_size(self):
    return len(self.trainloader)

  def get_valid_size(self):
    return len(self.validloader)

  def get_test_size(self):
    return len(self.testloader)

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
    label = NuScenes.map(label, self.learning_map_inv)
    return NuScenes.map(label, self.color_map)


def _dtype(name):
    if isinstance(name, str):
        return getattr(np, name)
    return name


# Local RNG helpers so the augmentation path matches KITTI exactly without
# importing the heavy `random` module for a couple of calls.
import random as _random


def random():
    return _random.random()


def _uniform(a, b):
    return _random.uniform(a, b)
