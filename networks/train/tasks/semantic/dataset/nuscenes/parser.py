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
from dataset.nuscenes import beams as nusc_beams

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


def build_lidar_sweep_index(sample_data_tbl, calib_by_token, channel_by_calib,
                            sample_ts=None, lidar_channel='LIDAR_TOP'):
  """One pass over ``sample_data`` -> ``sample_token -> (timestamp, filename)``.

  The value is the LIDAR_TOP SWEEP record whose timestamp is the largest one
  strictly BEFORE the keyframe record of the same ``sample_token`` -- i.e. the
  scan immediately preceding the keyframe.  In nuScenes a sweep row carries the
  ``sample_token`` of the keyframe it leads up to, and v1.0-trainval samples are
  annotated keyframes at 2 Hz while the sweeps of the same channel run at ~20 Hz
  (~50 ms apart), so this predecessor is ~50 ms old instead of ~500 ms.

  ``sample_ts`` (``sample token -> timestamp``, from ``sample.json``) is the
  anchor: it is what ``build_index`` sorts the keyframes by, so pairing against
  it cannot disagree with the keyframe list.  A row at or after its anchor is
  ignored rather than trusted -- the published semantics are "sweeps precede
  their sample", and a row that broke that would hand the network a FUTURE
  frame.
  """
  anchors = dict(sample_ts or {})
  sweeps = {}
  for sd in sample_data_tbl:
    if nusc_radar.channel_of_record(sd, calib_by_token, channel_by_calib) \
            != lidar_channel:
      continue
    token = sd.get("sample_token")
    ts = int(sd.get("timestamp", 0))
    if sd.get("is_key_frame"):
      if ts:
        anchors.setdefault(token, ts)
    elif ts:
      sweeps.setdefault(token, []).append((ts, sd.get("filename")))

  nearest = {}
  for token, candidates in sweeps.items():
    anchor = anchors.get(token)
    if not anchor:
      continue
    before = [c for c in candidates if c[0] < anchor]
    if before:
      nearest[token] = max(before, key=lambda c: c[0])
  return nearest


# Built once per (root, version, lidar_channel) and shared by every Dataset
# instance: `sample_data.json` is 1.28 GB on v1.0-trainval, and without this
# cache a train+valid pair would parse it twice in the parent and again in each
# DataLoader worker after fork.  The index covers EVERY sample of the version,
# not just this split's scenes, which is what makes the cache shareable.
_SWEEP_INDEX_CACHE = {}


def lidar_sweep_index(root, version, lidar_channel='LIDAR_TOP'):
  """Nearest-preceding LIDAR_TOP sweep per sample token (see above).

  Metadata only -- the sweep's own ``calibrated_sensor_token``/``ego_pose_token``
  are never needed here because the pre-frame is projected with the CURRENT
  scan's rig, exactly as the existing previous-keyframe path already does.
  """
  key = (root, version, lidar_channel)
  cached = _SWEEP_INDEX_CACHE.get(key)
  if cached is not None:
    return cached
  ver_dir = os.path.join(root, version)
  sample_data_tbl = _load_json(os.path.join(ver_dir, "sample_data.json"))
  calib_tbl = _load_json(os.path.join(ver_dir, "calibrated_sensor.json"))
  sensor_tbl = _load_json(os.path.join(ver_dir, "sensor.json"))
  samples_tbl = _load_json(os.path.join(ver_dir, "sample.json"))
  calib_by_token = {c["token"]: c for c in calib_tbl}
  channel_by_calib = nusc_radar.channel_by_calibrated_sensor(calib_tbl,
                                                            sensor_tbl)
  index = build_lidar_sweep_index(sample_data_tbl, calib_by_token,
                                  channel_by_calib,
                                  {s["token"]: int(s.get("timestamp", 0))
                                   for s in samples_tbl},
                                  lidar_channel)
  del sample_data_tbl, calib_tbl, sensor_tbl, samples_tbl
  _SWEEP_INDEX_CACHE[key] = index
  return index


# ---- ego poses of the LIDAR_TOP keyframes ------------------------------
# The temporal pre-frame is the PREVIOUS keyframe, i.e. ~0.5 s older, and at
# 10 m/s the ego has moved 5 m in that interval.  nuScenes stores every scan in
# its OWN sensor frame at its own ego pose, so feeding the two frames straight
# into KNNBlock/resBlock_pre compares a road surface 5 m behind itself and
# destroys the persistence cue the temporal branch is supposed to learn.  The
# poses needed to undo that are keyed by `sample_data.ego_pose_token` and are
# built ONCE per (root, version, lidar_channel): a Dataset instance would
# otherwise parse the 1.28 GB `sample_data.json` + 616 MB `ego_pose.json` twice
# (train + valid) and again in every forked loader worker.
#
# Only the ~34k LIDAR_TOP keyframes of the version are kept, because only those
# are ever scanned: 34k x (3x3 + 3) float64 is a few MB, whereas the full
# 2.6M-row `ego_pose` table is hundreds of MB.
_EGO_POSE_CACHE = {}


def build_lidar_keyframe_poses(lidar_token_by_sample, pose_by_token):
    """``sample_token -> (R, t)`` ego pose of that keyframe's LIDAR_TOP row.

    ``lidar_token_by_sample`` is what :func:`build_sample_data_index` returns
    (keyframe LIDAR_TOP records), so a radar run can fill the cache from the
    pass it already makes instead of parsing ``sample_data.json`` a second time.
    """
    poses = {}
    for sample_token, sd in lidar_token_by_sample.items():
        pose = pose_by_token.get(sd.get("ego_pose_token"))
        if pose is None:
            continue
        poses[sample_token] = (nusc_radar.quaternion_to_rotation(pose["rotation"]),
                               np.asarray(pose["translation"], dtype=np.float64))
    return poses


def lidar_keyframe_poses(root, version, lidar_channel='LIDAR_TOP'):
    """Ego pose of every LIDAR_TOP keyframe of `version`, keyed by sample token.

    The channel is resolved through calibrated_sensor/sensor -- never from the
    filename -- for the same reason :func:`build_sample_data_index` does: real
    ``sample_data`` rows carry no ``channel`` field.

    ``ego_pose.json`` is parsed AFTER ``sample_data.json`` is dropped, and only
    the rows whose token is referenced by a keyframe are kept, so the peak stays
    at one table instead of both at once.
    """
    key = (root, version, lidar_channel)
    cached = _EGO_POSE_CACHE.get(key)
    if cached is not None:
        return cached
    ver_dir = os.path.join(root, version)
    sample_data_tbl = _load_json(os.path.join(ver_dir, "sample_data.json"))
    calib_tbl = _load_json(os.path.join(ver_dir, "calibrated_sensor.json"))
    sensor_tbl = _load_json(os.path.join(ver_dir, "sensor.json"))
    calib_by_token = {c["token"]: c for c in calib_tbl}
    channel_by_calib = nusc_radar.channel_by_calibrated_sensor(calib_tbl,
                                                              sensor_tbl)
    by_sample = {}
    for sd in sample_data_tbl:
        if not sd.get("is_key_frame"):
            continue
        if nusc_radar.channel_of_record(sd, calib_by_token, channel_by_calib) \
                != lidar_channel:
            continue
        token = sd.get("sample_token")
        if token:
            by_sample[token] = sd.get("ego_pose_token")
    del sample_data_tbl, calib_tbl, sensor_tbl, calib_by_token, channel_by_calib

    wanted = set(by_sample.values())
    pose_tbl = _load_json(os.path.join(ver_dir, "ego_pose.json"))
    subset = {p["token"]: p for p in pose_tbl if p["token"] in wanted}
    del pose_tbl
    poses = build_lidar_keyframe_poses(
        {token: {"ego_pose_token": pose_token}
         for token, pose_token in by_sample.items()}, subset)
    del subset, by_sample
    _EGO_POSE_CACHE[key] = poses
    return poses


def _pose_pair(pose):
    """Normalise an ego pose into an ``(R, t)`` pair.

    nuScenes stores poses as ``(R, t)`` (see :func:`lidar_keyframe_poses`);
    MAN TruckScenes hands the raw ``ego_pose`` row through
    ``TruckScenes._build_ego_poses``, i.e. a dict with w-first ``rotation`` and
    ``translation``.  Both families reach :func:`ego_align_matrix`, so the
    dict form is converted here rather than duplicating the quaternion math in
    the TruckScenes parser.
    """
    if isinstance(pose, dict):
        return (nusc_radar.quaternion_to_rotation(pose["rotation"]),
                np.asarray(pose["translation"], dtype=np.float64))
    return pose


def ego_align_matrix(cur_pose, pre_pose):
    """4x4 mapping the PRE-frame's sensor frame into the CURRENT one.

    Both frames are the same physical sensor (LIDAR_TOP), so its
    ``calibrated_sensor`` transform cancels and only the two ego poses matter::

        R_pre p_pre + t_pre = R_cur p_cur + t_cur
        =>  p_cur = R_cur^T R_pre p_pre + R_cur^T (t_pre - t_cur)

    ``*_pose`` are ``(R, t)`` pairs as returned by :func:`lidar_keyframe_poses`
    (ego frame -> global frame, built from the w-first ``rotation`` quaternion),
    or ``ego_pose`` dicts, which :func:`_pose_pair` converts.
    """
    r_cur, t_cur = _pose_pair(cur_pose)
    r_pre, t_pre = _pose_pair(pre_pose)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = r_cur.T @ r_pre
    T[:3, 3] = r_cur.T @ (t_pre - t_cur)
    return T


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
    # `use_radar` turns radar on; `radar_mode` says WHERE it enters:
    #
    #   "image" (default)  the projection carries TWO extra channels APPENDED
    #                      after the historical five -- range, x, y, z,
    #                      intensity, rcs, velocity -- so the CNN input grows
    #                      from 5 to 7 and `img_means`/`img_stds` must have the
    #                      two radar constants concatenated onto them.
    #                      Appending keeps index 4 = lidar intensity and
    #                      indices 5/6 = the radar pair, so the five existing
    #                      normalisation constants keep addressing the same
    #                      channels.
    #   "end"              the projection STAYS the historical five channels and
    #                      the raw point values are aggregated into a
    #                      fixed-width per-scan vector instead (see
    #                      dataset/nuscenes/radar.aggregate_radar_points), which
    #                      the network concatenates to its dense/head input.
    #
    # With radar off, or with mode "end", the tensor is byte-for-byte what it
    # always was, so existing configs, checkpoints and tests keep working.
    self.use_radar = bool(sensor.get("use_radar", False))
    self.radar_mode = (str(sensor.get("radar_mode", "image"))
                       if self.use_radar else None)
    if self.radar_mode not in (None, "image", "end"):
        raise ValueError(
            "sensor.radar_mode must be \"image\" or \"end\", got {!r}".format(
                self.radar_mode))
    # `radar_empty` is the ABLATION of radar fusion, not a third mode: the flag
    # keeps whatever `radar_mode` says (normally "image"), so the channel count,
    # the ordering and the normalisation constants are exactly those of a --radar
    # run, and only the radar CONTENT is withheld.  Every radar cell then holds
    # what a keyframe with zero returns produces -- raw 0 -- which after the
    # radar-mode normalisation is the constant (0 - mean) / std.  No radar file
    # is opened at all (see the index build and `_radar_merged_points`), so the
    # ablation is also faster than a real radar run.  In mode "end" the same flag
    # zeroes the aggregated dense vector, which is the equivalent ablation there.
    self.radar_empty = bool(sensor.get("radar_empty", False))
    if self.radar_empty and not self.use_radar:
        raise ValueError(
            "sensor.radar_empty is an ablation of radar fusion and needs "
            "use_radar: true -- without it the input is the 5-channel lidar "
            "tensor and there is no radar channel to zero-fill")
    # `radar_shuffle` is the CONTENT ablation that `radar_empty` cannot make:
    # radar files ARE read and the architecture is byte-identical to --radar,
    # but every keyframe consumes the radar returns of a FAR-APART keyframe
    # (a deterministic global permutation).  Radar statistics are preserved,
    # spatial correspondence is destroyed.  If this scores like --radar, the
    # network was never using radar content; if it scores like --radar-empty,
    # the measured radar gain is real information.
    self.radar_shuffle = bool(sensor.get("radar_shuffle", False))
    if self.radar_shuffle and not self.use_radar:
        raise ValueError(
            "sensor.radar_shuffle is an ablation of radar fusion and needs "
            "use_radar: true -- without it there are no radar records to "
            "permute")
    if self.radar_shuffle and self.radar_empty:
        raise ValueError(
            "sensor.radar_shuffle and sensor.radar_empty are mutually "
            "exclusive: shuffle READS radar and mispairs it, empty reads no "
            "radar at all -- pick one ablation")
    if self.radar_shuffle and self.radar_mode != "image":
        raise ValueError(
            "sensor.radar_shuffle is defined for radar_mode='image' "
            "(got {!r}): mode 'end' aggregates into a per-scan vector whose "
            "temporal statistics the permutation would silently falsify"
            .format(self.radar_mode))
    self.radar_end_dim = (int(sensor.get("radar_end_dim",
                                         nusc_radar.RADAR_END_DIM))
                          if self.radar_mode == "end" else 0)
    if self.radar_mode == "end" and \
            self.radar_end_dim != nusc_radar.RADAR_END_DIM:
        raise ValueError(
            "sensor.radar_end_dim is {} but the aggregation produces {} "
            "features; regenerate the run config with --radar-end so the head "
            "width matches the vector width".format(
                self.radar_end_dim, nusc_radar.RADAR_END_DIM))
    # `radar_beam_fill` makes Doppler STRUCTURALLY reachable: a radar beam is
    # degrees wide but `project_radar` lands each return in ONE angular cell,
    # so the velocity channel is sparse.  The flag beam-fills each return over
    # its footprint (dataset/nuscenes/radar.beam_fill) gated by the lidar
    # depth, and adds a `radar_valid` channel that tells the network which
    # velocities are MEASURED (1.0) and which are INFERRED from a neighbouring
    # beam (0.5).  RCS stays raw: measurement vs inference must stay visible.
    # `radar_preframe` additionally rasterises the pre-frame's own radar onto
    # the PRE-frame's spherical grid and appends (velocity_prev,
    # radar_valid_prev) -- the temporal pair then carries velocity too.
    # Both default off: the stack is byte-identical to a legacy 7-channel run.
    self.radar_beam_fill = bool(sensor.get("radar_beam_fill", False))
    if self.radar_beam_fill and self.radar_mode != "image":
        raise ValueError(
            "sensor.radar_beam_fill is defined for radar_mode='image' "
            "(got {!r}): mode 'end' has no rasterised velocity channel to "
            "fill".format(self.radar_mode))
    self.radar_preframe = bool(sensor.get("radar_preframe", False))
    if self.radar_preframe and not self.radar_beam_fill:
        raise ValueError(
            "sensor.radar_preframe needs sensor.radar_beam_fill: the "
            "pre-frame pair is beam-filled with the pre-frame lidar depth, "
            "and a run without beam fill has no fill semantics to mirror")
    # `radar_motion` is the ONLY radar signal the network now consumes.  The
    # CNN channels (rcs/velocity at stack indices 5..9) measured WORSE than the
    # radar-free baseline on both the mann and the nuScenes pairs, so the model
    # side has been removed: `modules/FourDenoiseNet.NN` reads channels 0..3 and
    # ignores everything else.  What replaces it is a per-keyframe (3, H, W)
    # plane telling the TEMPORAL branch where each current return's radar
    # measurement sat at t-1, so the motion-guided attention can compare a moving
    # object against its own previous position instead of whatever happened to
    # occupy the bin (see dataset/nuscenes/radar.radar_motion_plane).
    #
    # It needs the radar RECORDS, hence `use_radar: true`, but it does NOT need
    # the radar CHANNELS: `radar_empty` (the ablation that reads no radar file)
    # simply yields the all-zero plane, which the model's zero-initialised gate
    # then ignores -- the degradation to the exact baseline is structural, not
    # learned.  `radar_mode` is irrelevant here for the same reason: the plane
    # rides on the batch as its own field, never as an input channel.
    self.radar_motion = bool(sensor.get("radar_motion", False))
    if self.radar_motion and not self.use_radar:
        raise ValueError(
            "sensor.radar_motion needs sensor.use_radar: true -- the offsets "
            "come from the radar records' positions and Doppler velocities, and "
            "without use_radar no radar record is indexed at all")
  # ------------------------------------------------------------------
  # Occupancy-aware normalisation of the two radar channels.
  #
  # OPTIONAL key, consulted only when use_radar and radar_mode == "image":
  #   radar_norm:
  #     mode: occupancy
  #     means: [8.56, -0.040]   # per-channel OCCUPIED-only moments (rcs, vel)
  #     stds:  [7.50, 1.492]
  #     clip:  3.0
  #
  # Without the key nothing here changes: the radar channels stay raw and the
  # uniform per-channel `(x - img_means) / img_stds` normalisation of the whole
  # stack does the work, exactly as before, so older configs and checkpoints
  # keep working.  With it, the parser scales the radar channels itself on the
  # cells the merge says received a return, and the config must hand those
  # channels the identity constants (0.0, 1.0) so the uniform pass is a no-op.
  #
  # Why: the full-image moments (rcs 0.0442 +/- 0.8169, velocity -0.0002 +/-
  # 0.1073) are dominated by the ~99.5% of cells that hold no return, so an
  # isolated return lands far outside 1 sigma -- a raw +/-13 m/s velocity is
  # ~121 sigma.  The CNN would receive impulse spikes rather than features.  The
  # occupied-only moments (rcs 8.56 +/- 7.50, velocity -0.040 +/- 1.492) put a
  # typical return near +/-1 sigma, and `clip` bounds the tail of the distribution.
  # ------------------------------------------------------------------
    self.radar_norm = None
    radar_norm = sensor.get("radar_norm")
    if radar_norm is not None:
        if not self.use_radar or self.radar_mode != "image":
            print("[radar] sensor.radar_norm ignored: it only applies to the "
                  "image-mode radar channels (use_radar={}, radar_mode={})"
                  .format(self.use_radar, self.radar_mode))
        else:
            mode = radar_norm.get("mode", "occupancy")
            if mode != "occupancy":
                raise ValueError(
                    "sensor.radar_norm.mode={!r}: the only implemented mode is "
                    "\"occupancy\", which scales the cells the radar merge says "
                    "received a return".format(mode))
            norm_means = [float(m) for m in radar_norm.get("means", [])]
            norm_stds = [float(s) for s in radar_norm.get("stds", [])]
            norm_clip = float(radar_norm.get("clip", 3.0))
            if len(norm_means) != 2 or len(norm_stds) != 2:
                raise ValueError(
                    "sensor.radar_norm needs 2 means and 2 stds, one per radar "
                    "channel (rcs, radial velocity), got {} and {}"
                    .format(len(norm_means), len(norm_stds)))
            if any(s <= 0.0 for s in norm_stds):
                raise ValueError(
                    "sensor.radar_norm.stds must all be > 0, got {}".format(norm_stds))
            if norm_clip <= 0.0:
                raise ValueError(
                    "sensor.radar_norm.clip must be > 0, got {}".format(norm_clip))
            self.radar_norm = {"mode": "occupancy", "means": norm_means,
                               "stds": norm_stds, "clip": norm_clip}
            print("[radar] occupancy normalisation ON: occupied moments "
                  "rcs {:.2f} +/- {:.2f}, velocity {:.3f} +/- {:.3f}, clip {}"
                  .format(norm_means[0], norm_stds[0], norm_means[1],
                          norm_stds[1], norm_clip))
    # The default is the FULL five-unit nuScenes radar rig, not the reference
    # channel alone.  RADAR_FRONT sees ~the front hemisphere only; the two side
    # and two rear units are what covers the rest of the surround, and a fusion
    # run built on the front unit alone trains a surround model on 1/5 of the
    # radar field -- which is also why the radar normalisation constants are now
    # measured over all five channels (tools/make_run_configs.py nuscenes
    # profile, `radar_aug`/`radar_plain`).  An explicit `radar_channels` in the
    # arch config remains authoritative -- `networks/fourdenoisenet.yml` ships
    # one (`["RADAR_FRONT"]`), so `tools/make_run_configs.py` overwrites that
    # key with `nusc_radar.RADAR_CHANNELS` for the nuScenes family whenever
    # --radar/--radar-end builds a run; a config written without those flags
    # keeps exactly what the tracked file says, radar or no radar.
    self.radar_channels = list(sensor.get("radar_channels",
                                          nusc_radar.RADAR_CHANNELS))
    radar_extra = 0
    if self.radar_mode == "image":
        radar_extra = 2 + (1 if self.radar_beam_fill else 0) \
            + (2 if self.radar_preframe else 0)
    expected = 5 + radar_extra
    if self.sensor_img_means.numel() != expected or \
            self.sensor_img_stds.numel() != expected:
        raise ValueError(
            "sensor.img_means/img_stds have {} entries but use_radar={} "
            "(radar_mode={!r}) requires {} channels (range, x, y, z, "
            "intensity{}). APPEND the radar constants to both lists in "
            "the ARCH config's `dataset.sensor` block, or use "
            "radar_mode: \"end\", which keeps the five lidar channels."
            .format(self.sensor_img_means.numel(), self.use_radar,
                    self.radar_mode, expected,
                    ", rcs, velocity" if self.radar_mode == "image" else ""))
    # With occupancy normalisation the radar constants must be the identity pair
    # (0.0, 1.0): the parser already scaled those channels, and non-identity
    # constants would rescale them a second time.  This is a config bug, but the
    # run is still interpretable, so it is reported rather than raised.
    if self.radar_norm is not None:
        for chan in range(5, expected):
            mean = float(self.sensor_img_means[chan])
            std = float(self.sensor_img_stds[chan])
            if mean != 0.0 or std != 1.0:
                print("[radar] WARNING: sensor.radar_norm scales channel {} "
                      "itself, but its config constant is ({}, {}) instead of "
                      "(0.0, 1.0) and will rescale it a second time"
                      .format(chan, mean, std))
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
    self.lidar_channel = files_cfg.get("lidar_channel", "LIDAR_TOP")

    # ---- calibrated beams -----------------------------------------------
    # The HDL-32E's 32 beams are NOT uniformly spaced, and its .pcd.bin keeps a
    # RING column, so a scan's rows must come from the measured beam ladder
    # rather than from a uniform band over [fov_down, fov_up].  The ladder is
    # derived from the scans themselves once and cached (see
    # dataset/nuscenes/beams.py); it is built lazily so a dataset pointed at a
    # root without scans (a stub config, a test fixture) never pays for it and
    # simply keeps the uniform mapping.
    self._beams = None
    # Raw radar matrices per (scene, token), read by BOTH radar consumers of one
    # item: `_radar_images` for the (now unused) CNN channels and
    # `_radar_motion_plane` for the velocity offsets.  See `_radar_merged_raw`;
    # the bound keeps a worker's memory flat while still covering that reuse.
    self._radar_raw_cache = {}

    # ---- temporal adjacency (what the pre-frame is) ----------------------
    # FourDenoiseNet.forward(x, pre_x) pairs the current scan with one earlier
    # scan through KNNBlock + resBlock_pre + MGABlock.  The published paper
    # pairs CONSECUTIVE scans of the same sweep (~10 Hz, dt ~ 0.1 s), while a
    # nuScenes-lidarseg keyframe is 2 Hz, so the previous keyframe is ~0.5 s
    # away -- the ego has moved metres and the object geometry no longer lines
    # up, which is what this option exists to fix.
    #
    #   "keyframe" (default) previous KEYFRAME in the same scene, i.e. today's
    #                      exact behaviour; byte-identical to every existing
    #                      run, checkpoint and test.
    #   "sweep"              nearest LIDAR_TOP SWEEP strictly before this
    #                      keyframe (~50 ms on v1.0-trainval), read straight
    #                      from sweeps/LIDAR_TOP via sample_data.json.
    #
    # Sweeps are only annotated indirectly (no lidarseg rows), which is fine:
    # the pre-frame contributes range/xyz/intensity through `geom_idx` and never
    # a label, and radar channels are not read for it either.
    self.temporal_source = str(files_cfg.get("temporal_source", "keyframe"))
    if self.temporal_source not in ("keyframe", "sweep"):
      raise ValueError(
        "files.temporal_source must be \"keyframe\" or \"sweep\", got {!r}"
        .format(self.temporal_source))
    # "none" duplicates the CURRENT scan as the pre-frame, i.e. the ablation of
    # Table III in the paper: the temporal branch still runs, but sees a scan
    # identical to the input, so whatever it contributes is measurable.
    self.temporal_mode = str(files_cfg.get("temporal_mode", "full"))
    if self.temporal_mode not in ("full", "none"):
      raise ValueError(
        "files.temporal_mode must be \"full\" or \"none\", got {!r}"
        .format(self.temporal_mode))
    # sample_token -> (timestamp, root-relative sweep filename); only built for
    # sweep mode, so a keyframe run never parses the 1.28 GB table again.
    self.sweep_index = {}
    # ---- ego compensation of the keyframe pre-frame ----------------------
    # OFF BY DEFAULT.  nuScenes `LIDAR_TOP/*.pcd.bin` keyframes are NOT in the
    # scanning ego frame: nearest-neighbour distances between STATIC points of
    # consecutive keyframes (raw ids 13, 24..30; 116 pairs over 120 sidecar
    # scenes) measure median 0.42 m uncompensated vs 1.01 m after applying the
    # ego_pose rigid transform -- raw wins 107 of 116 pairs.  Restricted to
    # non-planar structure (static.manmade / static.other / bicycle_rack, where
    # a 2.4 m shift cannot hide inside a flat surface) it is worse still: 0.93 m
    # raw vs 2.42 m compensated, 24 of 24 pairs.  The pre-frame therefore needs
    # NO transform, and mapping it by the (median 2.6 m, 1.3 deg) ego pose
    # destroys the alignment the temporal branch depends on.  Sweep back to
    # `files.ego_compensate_pre_frame: true` only for a dataset whose scans really
    # are ego-local (e.g. an on-device export); sweep pre-frames (~50 ms, so
    # <= 0.5 m of motion) are left alone either way -- that path is deprecated
    # and compensating it would cost two more metadata passes for one BEV cell.
    self.ego_compensate = bool(files_cfg.get("ego_compensate_pre_frame", False))
    # sample_token -> (R, t); filled after the radar index, which may already
    # have parsed the tables this would otherwise parse again.
    self.ego_poses = {}
    # Timestamps of the keyframes of each scene, so the dt between a keyframe
    # and whatever the pre-frame resolved to is checkable without re-reading
    # metadata (the tests use this, and it makes a wrong pairing visible).
    self.keyframe_ts = {}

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
                           lidar_channel=self.lidar_channel)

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
        self.keyframe_ts[scene] = [int(e[0]) for e in entries]

    if self.temporal_mode == "none":
      # The ablation feeds the current scan twice, so the sweep table would only
      # cost a 1.3 GB parse to build something nothing reads.
      print("temporal: DISABLED (files.temporal_mode=none) -- every pre-frame "
            "is a duplicate of its own scan")
    elif self.temporal_source == "sweep":
      self.sweep_index = lidar_sweep_index(self.root, self.version,
                                           self.lidar_channel)
      hits = sum(1 for scene in self.scenes
                 for token in self.sample_tokens.get(scene, [])
                 if token in self.sweep_index)
      if hits == 0:
        print("WARNING: files.temporal_source=sweep but NO {} sweep was "
              "found before any keyframe of the {} keyframes in this split; "
              "every pre-frame falls back to the previous keyframe. Check that "
              "sweeps/{} is extracted and that <version>/sample_data.json "
              "carries is_key_frame=false rows.".format(self.lidar_channel,
                                                         self.dataset_size,
                                                         self.lidar_channel))
      else:
        print("temporal: sweeps/{} pre-frames available for {} of {} "
              "keyframes".format(self.lidar_channel, hits, self.dataset_size))

    # ---- optional radar: metadata index keyed by SAMPLE TOKEN ------------
    # Radar records live in sample_data.json just like the lidar ones (one row
    # per channel per sweep), so they are found by (sample_token, channel)
    # rather than by a path template.  Only built when the flag is on, so a
    # lidar-only run never reads radar.json.
    #
    # The radar-empty ablation skips the index too: nothing can look a radar file
    # up, so sample_data.json/calibrated_sensor.json/ego_pose.json are not walked
    # for radar at all.  Ego poses for the pre-frame are unaffected -- the block
    # below parses them through its own path whenever compensation is on; the
    # radar pass merely used to warm `_EGO_POSE_CACHE`.
    self.radar_index = {}
    if self.use_radar and not self.radar_empty:
        self._build_radar_index()
    elif self.radar_empty:
        if self.radar_norm is not None:
            print("radar-empty ablation: radar channels present (radar_mode={}) "
                  "but no radar file read -- every cell carries the occupancy "
                  "background constant, exactly what a real radar run writes into "
                  "its empty cells".format(self.radar_mode))
        else:
            print("radar-empty ablation: radar channels present (radar_mode={}) "
                  "but no radar file read -- every radar cell is raw 0, "
                  "normalised to the constant (0 - mean) / std of the radar "
                  "constants".format(self.radar_mode))
    # Deterministic mispairing map (see the flag docs above).  SHIFT is the
    # step in the GLOBAL sorted (scene, token) order, reduced to be coprime
    # with the split size so the permutation is one full cycle with no fixed
    # points; sorting makes it identical in every worker and across restarts.
    self._radar_shuffle_map = {}
    if self.radar_shuffle and self.radar_index:
        import math
        keys = sorted(self.radar_index.keys())
        n = len(keys)
        shift = 7919 // math.gcd(7919, n)
        self._radar_shuffle_map = {k: keys[(i + shift) % n]
                                   for i, k in enumerate(keys)}
        print("radar-shuffle ablation: every keyframe consumes the radar of "
              "the keyframe {:d} steps away in global sorted order "
              "(shift {:d} of {:d} keyframes) -- same radar statistics, zero "
              "spatial correspondence".format(shift, shift, n))

    # ---- ego poses for the pre-frame compensation ------------------------
    # Built AFTER `_build_radar_index()` on purpose: the radar pass already
    # walks sample_data.json and ego_pose.json, and fills `_EGO_POSE_CACHE` from
    # what it found, so a radar fusion run pays nothing extra here.
    self.ego_poses = {}
    if self.temporal_mode == "none":
        pass  # the duplicate pre-frame is the current scan -> identity by definition
    elif self.temporal_source == "sweep":
        if self.ego_compensate:
            print("ego compensation: NOT applied -- files.temporal_source=sweep "
                  "pre-frames are ~50 ms old (< 0.5 m of ego motion) and that "
                  "path is deprecated; use files.ego_compensate_pre_frame=false "
                  "to say so explicitly")
    elif not self.ego_compensate:
        print("ego compensation: OFF (files.ego_compensate_pre_frame=false) -- "
              "nuScenes .pcd.bin keyframes are already in a shared global "
              "frame, so the 0.5 s-old pre-frame is projected as-is")
    else:
        self.ego_poses = lidar_keyframe_poses(self.root, self.version,
                                              self.lidar_channel)
        missing = sum(1 for scene in self.scenes
                      for token in self.sample_tokens.get(scene, [])
                      if token not in self.ego_poses)
        if not self.ego_poses:
            print("WARNING: ego_compensate_pre_frame is on but NO ego pose was "
                  "found for the {} LIDAR_TOP keyframes of {} -- pre-frames are "
                  "projected uncompensated".format(self.dataset_size,
                                                    self.version))
        elif missing:
            print("ego compensation: {} keyframe(s) of this split have no "
                  "ego_pose row and fall back to an uncompensated pre-frame"
                  .format(missing))
        else:
            print("ego compensation: pre-frame mapped into the current ego frame "
                  "for {} keyframes".format(self.dataset_size))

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
        self.snow_sidecar_by_key = {}
    # {sidecar_file: (M, 4) snow rows}; bounded below in `_snow_field`.
    self._snow_field_cache = {}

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

    # The ego-pose table the temporal compensation needs comes out of the SAME
    # two tables this pass just read, so stash it in the shared cache and let
    # `lidar_keyframe_poses()` return it instead of parsing 1.9 GB again.
    if self.ego_compensate:
        _EGO_POSE_CACHE.setdefault(
            (self.root, self.version, lidar_channel),
            build_lidar_keyframe_poses(lidar_token_by_sample, pose_by_token))

  _RADAR_RAW_CACHE_LIMIT = 8

  def _radar_merged_raw(self, key):
    """One keyframe's radar returns as ``(18, N)`` matrices in the LIDAR frame.

    Reading the PCDs (or, for TruckScenes, rendering the records) is the
    expensive half of a radar read, and a `radar_motion` item needs the same
    keyframe twice -- once for the CNN channels, once for the motion plane.  The
    raw matrices are therefore cached; augmentation stays OUTSIDE the cache (see
    `_radar_merged_points`) so radar and points still share one draw per item.
    Override this, not `_radar_merged_points`, to change how records become
    matrices.
    """
    raw = self._radar_raw_cache.get(key)
    if raw is not None:
      return raw
    raw = []
    for entry in self.radar_index.get(key, []):
      try:
        points = nusc_radar.read_radar_file(entry["path"])
      except (OSError, nusc_radar.RadarFormatError) as exc:
        # A single unreadable radar file must not kill a training epoch.
        print("WARNING: could not read radar {}: {}".format(entry["path"], exc))
        continue
      if points.shape[1] == 0:
        continue
      xyz = nusc_radar.apply_transform(
          points[[nusc_radar.COL_X, nusc_radar.COL_Y, nusc_radar.COL_Z], :].T,
          entry["T"])
      # Velocities are a DIRECTION, so only the rotation applies.  Rotating
      # positions without the velocity vector would leave the channel looking the
      # wrong way -- a silent geometric bug.  Radar reports no vertical velocity,
      # so z is zero; rotating the padded 3-vector (rather than a 2-vector) is
      # what makes the result correct, because the rotation mixes x, y and z.
      vel_xy = points[[nusc_radar.COL_VX_COMP, nusc_radar.COL_VY_COMP], :].T
      vel3 = np.zeros((vel_xy.shape[0], 3), dtype=np.float64)
      vel3[:, :2] = vel_xy
      vel3 = nusc_radar.rotate_vectors(vel3, entry["T"])
      merged = points.copy()
      merged[[nusc_radar.COL_X, nusc_radar.COL_Y, nusc_radar.COL_Z], :] = xyz.T
      merged[[nusc_radar.COL_VX_COMP, nusc_radar.COL_VY_COMP], :] = \
          vel3[:, :2].T
      raw.append(merged)
    if len(self._radar_raw_cache) >= self._RADAR_RAW_CACHE_LIMIT:
      self._radar_raw_cache.clear()
    self._radar_raw_cache[key] = raw
    return raw

  def _radar_merged_points(self, scene, token, aug=None):
    """Raw radar returns of one keyframe, merged into the LIDAR frame.

    Returns a list of ``(18, N)`` matrices -- one per radar-channel record --
    with the position rows transformed and the velocity rows rotated into the
    lidar frame.  Both radar paths consume this: ``_radar_images`` rasterises
    it, ``_radar_end_vector`` aggregates it, so the registration cannot differ
    between the two modes.

    Unreadable files warn and are skipped (one bad file must not kill a
    training epoch), and empty files contribute nothing, so a keyframe with no
    radar simply yields an empty list.

    With `sensor.radar_empty` the list is empty BY DECLARATION, before any file
    is opened: both radar consumers then produce their no-return output (zero
    range images / zero dense vector) without touching the radar directory.
    """
    if self.radar_empty:
        return []
    key = (scene, token)
    if self.radar_shuffle and self._radar_shuffle_map:
        key = self._radar_shuffle_map.get(key, key)
    return [self._augment_radar(m, aug) for m in self._radar_merged_raw(key)]

  @staticmethod
  def _augment_radar(merged, aug):
    """Put radar returns through the SAME augmentation `set_points` applied.

    The lidar cloud is jittered and mirrored by the training transform, but the
    radar files come off disk raw, so without this the rcs/velocity channels
    describe the UN-augmented scene while range/x/y/z describe the augmented
    one.  Measured on real keyframes: a worst-case KITTI jitter (5, 3, -1 m)
    moves the lidar image ~55 px and drops lidar/radar pixel agreement from
    0.420 to 0.509 (per-frame swing up to 0.53), and a mirror -- which KITTI
    applies freely -- collapses it to 0.257, i.e. an echo stops sitting on the
    object it came from for more than a third of the radar cells.

    A translation moves positions only; a mirror flips y for a DIRECTION too,
    so vy flips with the coordinates.  `rot` is deliberately absent: the
    semantic scan never applies it (`SemLaserScan` has no `rot` attribute, so
    `LaserScan.set_points` skips the block), and rotating radar alone would
    create the very mismatch this removes.
    """
    if not aug or not (aug["DA"] or aug["flip_sign"]):
      return merged
    merged = merged.copy()
    rows = [nusc_radar.COL_X, nusc_radar.COL_Y, nusc_radar.COL_Z]
    xyz = merged[rows, :].T
    if aug["flip_sign"]:
      xyz[:, 1] = -xyz[:, 1]
      merged[nusc_radar.COL_VY_COMP, :] = -merged[nusc_radar.COL_VY_COMP, :]
    if aug["DA"]:
      xyz += np.asarray(aug["jitter"], dtype=np.float64)
    merged[rows, :] = xyz.T
    return merged

  def _radar_end_vector(self, scene, token, aug=None):
    """Fixed-width aggregated radar vector for one keyframe (`radar_mode: end`).

    A ``(RADAR_END_DIM,)`` float32 vector built from the RAW returns (max/min/
    mean of x, y, z, rcs, radial velocity plus a density term).  Multiple
    channels are pooled into ONE point set, so the vector describes the scan
    rather than one sensor.  A keyframe with no radar returns all zeros -- the
    loader must never crash on a scan whose radar record is missing.
    """
    matrices = self._radar_merged_points(scene, token, aug=aug)
    if not matrices:
        return np.zeros(nusc_radar.RADAR_END_DIM, dtype=np.float32)
    if len(matrices) == 1:
        return nusc_radar.aggregate_radar_points(matrices[0])
    return nusc_radar.aggregate_radar_points(np.concatenate(matrices, axis=1))

  def _radar_project_merge(self, merged_points, with_depth=False):
    """Merge per-channel radar rasters into one raster set.

    Returns ``()`` when there is nothing to rasterise, else
    ``(rcs, velocity, mask)`` -- or ``(rcs, velocity, mask, depth)`` with
    ``with_depth=True``.  The merge rules are the ones `_radar_images` always
    used: strongest RCS per cell, and the mean non-zero velocity across the
    channels that occupy a cell.  ``with_depth`` additionally merges the
    per-cell NEAREST radar return depth (min over channels), which is the
    measurement-depth gate of ``radar.beam_fill``.
    """
    if not merged_points:
        return ()
    beams = self.beam_elevations()
    rcs_imgs, vel_imgs, mask_imgs, depth_imgs = [], [], [], []
    for merged in merged_points:
        if with_depth:
            rcs, v, mask, depth = nusc_radar.project_radar(
                merged, self.sensor_img_H, self.sensor_img_W,
                self.sensor_fov_up, self.sensor_fov_down,
                beam_elevations=beams, with_depth=True)
            depth_imgs.append(depth)
        else:
            rcs, v, mask = nusc_radar.project_radar(
                merged, self.sensor_img_H, self.sensor_img_W,
                self.sensor_fov_up, self.sensor_fov_down,
                beam_elevations=beams)
        rcs_imgs.append(rcs)
        vel_imgs.append(v)
        mask_imgs.append(mask)
    rcs = np.maximum.reduce(rcs_imgs)
    stacked = np.stack(vel_imgs)
    occupied = stacked != 0.0
    counts = occupied.sum(axis=0)
    vel = np.where(counts > 0, stacked.sum(axis=0) / np.maximum(counts, 1), 0.0)
    mask = np.maximum.reduce(mask_imgs)
    out = [rcs.astype(np.float32), vel.astype(np.float32),
           mask.astype(np.float32)]
    if with_depth:
        out.append(np.where(mask > 0.0, np.minimum.reduce(depth_imgs),
                            0.0).astype(np.float32))
    return tuple(out)

  def _radar_occupancy_background(self, channel):
    """Constant every EMPTY radar cell carries when `radar_norm` is active.

    An empty cell is not missing data but a definite observation -- no return at
    that bearing -- so it takes the value the occupied statistics imply for a
    zero reading, clipped exactly like a hit: `(0 - means[c]) / stds[c]`.  Both a
    `--radar` run (its empty cells) and a `--radar-empty` run (all cells) then
    carry the SAME number, which is what makes the ablation share one input
    geometry with the fusion run.

    `channel` is the index INSIDE the radar block (0 = rcs, 1 = radial velocity,
    2+ = the fill/valid indicators).  The valid indicators have no occupied
    moment of their own and stay on their raw 0 / 0.5 / 1.0 scale, so they return
    0.0.  Without `radar_norm` everything here is 0.0, i.e. the legacy zero-fill.
    """
    norm = getattr(self, "radar_norm", None)
    if norm is None or channel >= len(norm["means"]):
        return 0.0
    value = (0.0 - norm["means"][channel]) / norm["stds"][channel]
    return min(norm["clip"], max(-norm["clip"], value))

  def _radar_occupancy_scale(self, value, mask, channel):
    """Scale one rasterised radar channel with the OCCUPIED-only moments.

    Cells with `mask > 0` -- the cells the merge received a return for -- are
    centred on the occupied mean, divided by the occupied std and clipped to
    +/-clip, so a return lands near +/-1 sigma instead of +/-100.  Every other
    cell takes `_radar_occupancy_background`.  Occupancy is decided by the MASK,
    never by the value: a return with rcs exactly 0.0 is still a hit, and a
    beamed velocity resting on rcs == 0 must not be flattened into background.

    Returns `value` unchanged (the same object) when `radar_norm` is absent, so
    the legacy full-image path stays byte-for-byte identical.
    """
    norm = getattr(self, "radar_norm", None)
    if norm is None or channel >= len(norm["means"]):
        return value
    scaled = (value - norm["means"][channel]) / norm["stds"][channel]
    np.clip(scaled, -norm["clip"], norm["clip"], out=scaled)
    return np.where(mask > 0.0, scaled,
                    self._radar_occupancy_background(channel)).astype(np.float32)

  def _radar_images(self, scene, token, aug=None, lidar_depth=None):
    """(rcs, velocity[, radar_valid]) range images for one keyframe, lidar frame.

    Returns two (H, W) float32 arrays, zero where radar saw nothing -- or
    three when ``sensor.radar_beam_fill``: the velocity is then the
    BEAM-FILLED velocity (each return spread over its angular footprint where
    the lidar depth of the target cell agrees with the return's depth, see
    dataset/nuscenes/radar.beam_fill) and the third array is ``radar_valid``:
    1.0 measured, 0.5 beamed-in, 0.0 nothing.  RCS is deliberately NOT filled:
    the network must still be able to tell a measured cell from an inferred
    one, which is exactly what radar_valid says alongside the raw RCS.

    `sensor.radar_empty` returns the zero-filled arrays directly -- the same
    shapes, dtypes and arity a keyframe with zero returns would produce -- so
    the stack keeps the image-mode ordering (rcs at 5, velocity at 6,
    radar_valid at 7) and skips both the radar files and the beam-ladder
    lookup.  The ablation zeroes EVERY radar channel, fill included -- except
    under `sensor.radar_norm`, where the zero-fill carries the occupancy
    background constant instead (see `_radar_occupancy_background`) so the
    ablation and a real radar run agree on what an empty cell looks like.
    """
    H, W = self.sensor_img_H, self.sensor_img_W
    wide = self.radar_beam_fill
    arity = 3 if wide else 2
    if self.radar_empty:
        return tuple(np.full((H, W), self._radar_occupancy_background(ch),
                             np.float32) for ch in range(arity))
    raster = self._radar_project_merge(
        self._radar_merged_points(scene, token, aug=aug), with_depth=wide)
    if not raster:
        return tuple(np.full((H, W), self._radar_occupancy_background(ch),
                             np.float32) for ch in range(arity))
    rcs, vel, mask = raster[0], raster[1], raster[2]
    # Occupancy scaling happens HERE, inside the radar stacking path, before the
    # whole-stack `(x - img_means) / img_stds` in `_stack_channels`.  With
    # `radar_norm` the config constants for these channels are (0.0, 1.0), so
    # that pass is a no-op and the values below are what the CNN receives.
    rcs = self._radar_occupancy_scale(rcs, mask, 0)
    vel = self._radar_occupancy_scale(vel, mask, 1)
    if not wide:
        return rcs, vel
    # Beam fill runs on the ALREADY-scaled velocity: it averages neighbouring
    # hits, so a filled cell stays inside +/-clip, and a cell the ladder cannot
    # fill keeps its zero reading, i.e. the background constant.
    vel, valid = nusc_radar.beam_fill(vel, mask, lidar_depth,
                                      return_depth_img=raster[3])
    return rcs, vel, valid

  def _radar_preframe_channels(self, scene, pre_sample_token, ego_transform,
                               pre_depth, aug=None):
    """(velocity_prev, radar_valid_prev) on the PRE-frame's spherical grid.

    The pre-frame's OWN radar is rasterised -- the previous keyframe's radar
    reads (in sweep mode `_pre_frame` hands back the CURRENT sample token, so
    these are the current returns within ~50 ms of the sweep, the same
    static-field approximation the borrowed snow field uses).  Each channel's
    sensor->reference transform was built with THAT keyframe's own lidar ego
    pose, so the returns land in the pre-frame's RAW sensor frame: a static
    target sits in a different angular cell than in the keyframe grid,
    displaced purely by the ego motion between the two poses, and its velocity
    is ROTATED into that frame (a direction; `rotate_vectors` never
    translates).  When `ego_compensate_pre_frame` is on, `_open_scan` warped
    the pre CLOUD into the current rig frame, so the same warp is applied to
    the radar here -- radar and pre geometry stay in one frame either way.

    The beam fill runs with the PRE-frame lidar depth, so a velocity only
    spreads over cells the pre scan actually measured at the same distance.
    `radar_empty` zero-fills both channels, keeping the ablation stack exact --
    under `sensor.radar_norm` the velocity channel is zero-filled with the
    occupancy background constant instead, because it shares the radial-velocity
    statistics (`radar_valid_prev` keeps its raw 0/0.5/1.0 scale either way).
    """
    H, W = self.sensor_img_H, self.sensor_img_W
    if self.radar_empty:
        return (np.full((H, W), self._radar_occupancy_background(1), np.float32),
                np.zeros((H, W), np.float32))
    merged = self._radar_merged_points(scene, pre_sample_token, aug=aug)
    if ego_transform is not None:
        warped = []
        for m in merged:
            m = m.copy()
            pos = m[[nusc_radar.COL_X, nusc_radar.COL_Y, nusc_radar.COL_Z], :].T
            m[[nusc_radar.COL_X, nusc_radar.COL_Y, nusc_radar.COL_Z], :] = \
                nusc_radar.apply_transform(pos, ego_transform).T
            vel_xy = m[[nusc_radar.COL_VX_COMP, nusc_radar.COL_VY_COMP], :].T
            vel3 = np.zeros((vel_xy.shape[0], 3), dtype=np.float64)
            vel3[:, :2] = vel_xy
            vel3 = nusc_radar.rotate_vectors(vel3, ego_transform)
            m[[nusc_radar.COL_VX_COMP, nusc_radar.COL_VY_COMP], :] = vel3[:, :2].T
            warped.append(m)
        merged = warped
    raster = self._radar_project_merge(merged, with_depth=True)
    if not raster:
        return (np.full((H, W), self._radar_occupancy_background(1), np.float32),
                np.zeros((H, W), np.float32))
    _rcs, vel, mask, depth = raster
    # Same rule as `_radar_images`: scale on the merge's occupancy mask before
    # the fill averages neighbouring hits, so filled cells stay inside +/-clip.
    vel = self._radar_occupancy_scale(vel, mask, 1)
    return nusc_radar.beam_fill(vel, mask, pre_depth, return_depth_img=depth)

  def _radar_prev_tensor(self, vel_prev, valid_prev):
    """Normalised (2, H, W) tensor of the pre-frame radar pair.

    Normalisation uses the channels' own constants -- stack indices 8/9, the
    two appended positions (velocity_prev after radar_valid at 7):
    velocity_prev shares the velocity constants (same physical quantity),
    radar_valid_prev is a validity flag normalised with mean 0 / std 1 so
    {0.0, 0.5, 1.0} pass through unchanged -- the same convention as
    `radar_valid` itself.

    With `sensor.radar_norm` the velocity constants at index 8 are (0.0, 1.0), so
    this pass is a no-op and `velocity_prev` arrives already scaled to the
    occupied moments (clipped, background cells at the background constant).
    """
    prev = torch.from_numpy(np.stack([vel_prev, valid_prev]).astype(np.float32))
    return (prev - self.sensor_img_means[8:10, None, None]) / \
        self.sensor_img_stds[8:10, None, None]

  def _radar_motion_dt(self, scene, start_index, sample_token, pre_token):
    """Seconds between the current keyframe and the pre-frame it is paired with.

    Taken from the tables, not assumed: `self.keyframe_ts` is the keyframe
    timestamp list `build_index` fills (parallel to `self.sample_tokens`), and in
    sweep mode the pre-frame is a SWEEP whose own timestamp the sweep index
    carries, so a ~50 ms pre-frame is not charged a 500 ms dt.  Returns 0.0 when
    the pre-frame IS the current frame (scene start, or `temporal_mode: none`) --
    with nothing to look back at there is no motion to report, and the caller then
    emits the all-zero plane.

    Falls back to :data:`dataset.nuscenes.radar.RADAR_MOTION_DT` when the tables
    carry no usable pair of timestamps (a stub fixture, a split with no ego rows).
    """
    stamps = self.keyframe_ts.get(scene, [])
    if start_index >= len(stamps):
      return nusc_radar.RADAR_MOTION_DT
    cur_ts = stamps[start_index]
    if self.temporal_source == "sweep":
      sweep = self.sweep_index.get(sample_token)
      if sweep is not None:
        if sweep[0] < cur_ts:
          # dt = current - pre, which is what makes the plane's documented sign
          # hold: a target that has receded since the pre-frame reports drow < 0.
          return (cur_ts - sweep[0]) * 1e-6
        # The sweep is stamped at or after the keyframe, so it is not a look-back
        # at all.  Report dt = 0 (the caller emits the all-zero plane) rather than
        # the 0.5 s fallback, which would invent motion out of bad metadata.
        return 0.0
    if pre_token == sample_token:
      return 0.0
    try:
      pre_index = self.sample_tokens[scene].index(pre_token)
    except (ValueError, KeyError):
      return nusc_radar.RADAR_MOTION_DT
    if pre_index >= len(stamps):
      return nusc_radar.RADAR_MOTION_DT
    if stamps[pre_index] >= cur_ts:
      return 0.0                     # not a look-back: nothing to warp
    return (cur_ts - stamps[pre_index]) * 1e-6

  def _radar_motion_plane(self, scene, sample_token, start_index, pre_token,
                          aug=None, lidar_depth=None):
    """The ``(3, H, W)`` radar-velocity plane of one keyframe (see radar.py).

    Returns an all-zero plane whenever there is nothing to say: the flag is off,
    `radar_empty` reads no radar, the pre-frame is the current frame (dt <= 0), or
    the keyframe has no returns.  Zeros are the SAFE value by construction: the
    model's gate starts at 0 and an offset of 0 samples the pre-frame feature where
    it already is, so an absent radar plane cannot perturb the baseline.

    The two position conventions are keyed off `files.ego_compensate_pre_frame`
    exactly like `_open_scan` (see `radar.pre_frame_positions`): with compensation
    the pre grid already lives in the CURRENT reference frame, so
    ``pos_prev = pos_cur - vrel * dt`` directly; without it the pre grid is raw, so
    the backwards step is mapped through the inverse of `ego_align_matrix` -- into
    the PRE keyframe's sensor frame -- before binning.
    """
    H, W = self.sensor_img_H, self.sensor_img_W
    plane = np.zeros((3, H, W), dtype=np.float32)
    if not self.radar_motion or self.radar_empty:
      return plane
    dt = self._radar_motion_dt(scene, start_index, sample_token, pre_token)
    if dt <= 0.0:
      return plane
    merged = self._radar_merged_points(scene, sample_token, aug=aug)
    if not merged:
      return plane
    cols = np.concatenate(
        [m[[nusc_radar.COL_X, nusc_radar.COL_Y, nusc_radar.COL_Z,
            nusc_radar.COL_VX_COMP, nusc_radar.COL_VY_COMP, nusc_radar.COL_RCS], :]
         for m in merged if m.shape[1] > 0], axis=1)
    if cols.shape[1] == 0:
      return plane
    pos_cur = cols[[0, 1, 2], :].T
    # vrel = target minus ego.  `_radar_merged_raw`/`_radar_merged_points`
    # compensate it on purpose so the CNN velocity channel means "relative", which
    # is exactly what the pre-frame warp needs -- the pre grid is expressed in the
    # lidar frame, and the lidar moved with the vehicle.
    vrel = cols[[3, 4], :].T
    align = None
    if not self.ego_compensate and pre_token != sample_token:
      # None when a pose is missing from the table, in which case the plain
      # kinematic step is the best available answer (see pre_frame_positions).
      align = self._ego_align(pre_token, sample_token)
    pos_prev = nusc_radar.pre_frame_positions(pos_cur, vrel, dt, ego_align=align)
    plane, _measured = nusc_radar.radar_motion_plane(
        pos_cur, pos_prev, cols[5], H, W,
        self.sensor_fov_up, self.sensor_fov_down,
        beam_elevations=self.beam_elevations(),
        lidar_depth=None if lidar_depth is None
        else np.asarray(lidar_depth, dtype=np.float32),
        with_beam_fill=self.radar_beam_fill)
    return plane

  def _stack_channels(self, proj_range, proj_xyz, proj_remission, scene,
                      sample_token, with_radar=True, aug=None):
    """Assemble the (C, H, W) normalised input tensor for one scan.

    Lidar-only (the default) this is the historical 5 channels::

        range, x, y, z, intensity

    With ``use_radar`` and ``with_radar`` the radar channels are APPENDED::

        range, x, y, z, intensity, rcs, velocity

    with ``radar_beam_fill`` a third (radar_valid) follows, and with
    ``radar_preframe`` the pre-frame pair (velocity_prev, radar_valid_prev)
    follows last -- the 10-channel layout is
    ``range, x, y, z, intensity, rcs, velocity, radar_valid, velocity_prev,
    radar_valid_prev``.

    ``with_radar=False`` builds the five lidar channels even in radar image
    mode -- used for the PRE-frame, because ``NN.forward`` consumes only
    ``geom_idx`` (range+xyz) from it: stacking radar there would project a
    second radar range-image per item that nothing reads (in sweep mode the
    pre-frame even borrows the CURRENT sample token, so it would literally
    recompute the current frame's radar).  The slice math stays correct for a
    radar-free pre tensor: ``geom_idx`` addresses channels 0..3, which are the
    same in the 5- and the 7-channel layout, and normalisation here uses only
    the first five constants, so the geometry values are identical either way.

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
    if self.radar_mode == "image" and with_radar:
        raster = self._radar_images(
            scene, sample_token, aug=aug,
            lidar_depth=proj_range.numpy() if self.radar_beam_fill else None)
        radar = [torch.from_numpy(a).unsqueeze(0) for a in raster]
        proj = torch.cat(lidar + radar)
        if proj.shape[0] != 5 + len(radar):
            raise ValueError(
                "use_radar expects range, x, y, z, intensity, rcs, velocity "
                "plus the radar_valid / pre-frame channels the sensor flags "
                "declare, but built {} channels".format(proj.shape[0]))
    else:
        proj = torch.cat(lidar)
    # A radar-free stack in image mode has 5 channels while the config's
    # means/stds carry 7; the trailing pair belongs to channels that are not
    # here.  Slicing to the built width is a no-op whenever the widths agree.
    n = proj.shape[0]
    return (proj - self.sensor_img_means[:n, None, None]) / \
        self.sensor_img_stds[:n, None, None]
  def beam_elevations(self):
    """Calibrated beam ladder for this lidar, or None (see beams.py).

    Built on first use and memoised, including the failure case: a root with no
    measurable scans keeps the uniform-angle mapping instead of raising, so
    stub datasets and KITTI-style configs behave exactly as before.
    """
    if self._beams is None:
      try:
        self._beams = nusc_beams.CalibratedBeams(
            nusc_beams.beam_elevations(root=self.root,
                                      channel=self.lidar_channel),
            self.sensor_img_H)
      except (OSError, ValueError) as exc:
        print("[nuscenes] no calibrated beams for {0}: {1}; projecting with "
              "the uniform-angle mapping".format(self.lidar_channel, exc))
        self._beams = False
    return None if self._beams is False else self._beams

  def _make_scan(self, DA=False, flip_sign=False, rot=False, drop_points=False,
                 jitter_x=0, jitter_y=0, jitter_z=0):
    beams = self.beam_elevations()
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
                            label_ext=self.label_ext,
                            beam_elevations=beams)
    return LaserScan(project=True,
                     H=self.sensor_img_H,
                     W=self.sensor_img_W,
                     fov_up=self.sensor_fov_up,
                     fov_down=self.sensor_fov_down,
                     DA=DA, rot=rot, flip_sign=flip_sign, drop_points=drop_points,
                     jitter_x=jitter_x, jitter_y=jitter_y, jitter_z=jitter_z,
                     feature_dim=self.scan_feature_dim,
                     use_channels=self.scan_use_channels,
                     beam_elevations=beams)

  # Cache bound: a field is a few thousand snow rows (~40 KB) per keyframe, and
  # a loader worker walks a whole split, so an unbounded dict grows with the
  # dataset.  Clearing wholesale is crude but cheap next to projecting a scan.
  _SNOW_FIELD_CACHE_LIMIT = 32

  def _snow_field(self, sidecar_file):
    """The snowflake rows of a keyframe's sidecar, as (M, 4) [x, y, z, intensity].

    Used to give a RAW sweep pre-frame the snow its owning keyframe has
    (see `_pre_frame`).  Only the REPLACED rows transfer: they are the
    simulator's own snowflake coordinates, stored verbatim by the sidecar.
    The ATTENUATED rows cannot -- they are intensity edits of that keyframe's
    points, and points do not carry over between two scans.
    """
    if sidecar_file is None:
      return None
    field = self._snow_field_cache.get(sidecar_file)
    if field is None:
      field = snowfall_sidecar.snow_points(sidecar_file)
      if len(self._snow_field_cache) >= self._SNOW_FIELD_CACHE_LIMIT:
        self._snow_field_cache.clear()
      self._snow_field_cache[sidecar_file] = field
    return field

  def _pre_frame(self, scene, start_index, sample_token):
    """Resolve the pre-frame -> ``(scan file, sample token, extra snow rows)``.

    ``keyframe`` mode: the previous KEYFRAME of the same scene, self-duplicated
    at the very start -- the historical behaviour, unchanged.  ``sweep`` mode:
    the nearest LIDAR_TOP sweep strictly before this keyframe (~50 ms on
    v1.0-trainval instead of ~500 ms).  A keyframe with no sweep record -- the
    first sample of a scene has none -- falls back to the keyframe rule, so the
    pre-frame is always a real scan of the same scene, never a missing file.
    """
    if self.temporal_source == "sweep":
      sweep = self.sweep_index.get(sample_token)
      if sweep is not None:
        # A sweep row belongs to the sample it leads up to, so the owning
        # keyframe of this pre-frame is the CURRENT item, and its sidecar is the
        # one to borrow snow from.  Sweeps are raw -- make_snowfall_nuscenes.py
        # augments keyframes only -- so without this the temporal branch would
        # pair a snow-free frame with a snow-covered one and MGA would learn
        # "pre-frame carries no snow" instead of motion.
        #
        # The sidecar is a per-scan DIFFERENCE (its indices point into that
        # keyframe's point array and `reconstruct` checks the point count and
        # the source checksum), so it CANNOT be reconstructed onto another scan.
        # What transfers is the simulator's snowflake geometry, which is
        # re-appended as extra points.  A sweep is ~50 ms old: at 10 m/s the ego
        # has moved 0.5 m, i.e. one BEV cell, so the snow field is treated as
        # static over that interval -- the approximation this parity step makes.
        key_sidecar = self.snow_sidecar_by_key.get((scene, sample_token))
        return (os.path.join(self.root, sweep[1]), sample_token,
                self._snow_field(key_sidecar[0] if key_sidecar else None))
    if start_index > 0:
      return (self.scan_files[scene][start_index - 1],
              self.sample_tokens[scene][start_index - 1], None)
    return (self.scan_files[scene][start_index], sample_token, None)

  def _open_scan(self, scan, scan_file, sidecar_file=None, extra_points=None,
                 ego_transform=None):
    """Fill `scan`/`scan from `scan_file`, applying its sidecar when present.

    The sidecar path bypasses ``open_scan``'s file reader because the augmented
    cloud no longer exists on disk: the sidecar stores only the DIFFERENCE (see
    dataset/nuscenes/sidecar.py), so the original scan is read raw -- ring
    column INCLUDED, which is why snowfall requires
    ``scan_use_channels == scan_feature_dim`` -- and then reconstructed.

    ``extra_points`` is an ``(M, >=4)`` ``[x, y, z, intensity]`` array appended
    to the cloud BEFORE the drop_points handling, so it goes through the same
    transform as the rest of the scan; see `_snow_field`.

    ``ego_transform`` is a 4x4 rigid map of a PRE-frame cloud into the CURRENT
    frame's ego frame (see `ego_align_matrix`).  It is applied to xyz only --
    intensity and labels are per-return measurements with no position, so they
    must not move -- and it is applied to `points` before `extra_points` are
    appended: the two never co-occur, because snow-carrying extras belong to
    sweep pre-frames, which are never compensated.
    """
    if sidecar_file is None and extra_points is None and ego_transform is None:
      scan.open_scan(scan_file)
      return
    # Read ALL stored columns (not `scan_use_channels`): the ring column is
    # what `augment` masked on, so the sidecar's index is only valid against an
    # array carrying it.
    raw = np.fromfile(scan_file, dtype=np.float32)
    raw = raw.reshape((-1, self.scan_feature_dim))
    if sidecar_file is None:
      # No sidecar: mirror `open_scan`'s column handling exactly, i.e. slice to
      # `use_channels` first so the ring column is dropped the same way.
      cols = raw[:, :scan.use_channels]
      points = cols[:, 0:3].copy()
      remissions = (cols[:, 3].copy() if cols.shape[1] > 3
                    else np.zeros(points.shape[0], dtype=np.float32))
    else:
      augmented, _label = snowfall_sidecar.reconstruct(
          raw, sidecar_file=sidecar_file)
      points = augmented[:, :3]
      remissions = augmented[:, 3]
    # Beam ids, kept in the same order as `points` so the calibrated projection
    # can send each point to its own beam's row.  `reconstruct` overwrites the
    # fifth column with the simulator's 0/1/2 annotation, and its output is a
    # SUBSEQUENCE of the input, so the rings must be gathered out of `raw`
    # through the sidecar's own index.  None when there are no calibrated beams
    # (KITTI behaviour: the ring column stays dropped).
    rings = None
    if scan.beam_elevations is not None and raw.shape[1] > 4:
      if sidecar_file is None:
        rings = np.copy(raw[:, 4])
      else:
        rings = np.copy(raw[:, 4][snowfall_sidecar.load("", sidecar_file)[0]])
    if ego_transform is not None:
      # float32 on the way out, so the projection downstream does the same
      # float32 arithmetic as an uncompensated scan would.
      points = nusc_radar.apply_transform(points, ego_transform).astype(np.float32)
    if extra_points is not None and extra_points.shape[0]:
      points = np.concatenate([points, extra_points[:, :3]], axis=0)
      remissions = np.concatenate([remissions, extra_points[:, 3]], axis=0)
      if rings is not None:
        # Particle rows are the simulator's own coordinates, not lidar returns,
        # so they have no beam: -1 means "nearest calibrated beam by elevation".
        rings = np.concatenate(
            [rings, np.full(extra_points.shape[0], -1, dtype=np.float32)])
    # Mirror open_scan's drop_points handling EXACTLY (including storing
    # `points_to_drop`, which `_open_label` and `open_label` both consume) --
    # otherwise the transform's point dropping is applied to the cloud but the
    # labels keep their original length and set_label raises.
    if scan.drop_points is not False:
      scan.points_to_drop = np.random.randint(
          0, len(points) - 1, int(len(points) * scan.drop_points))
      points = np.delete(points, scan.points_to_drop, axis=0)
      remissions = np.delete(remissions, scan.points_to_drop)
      if rings is not None:
        rings = np.delete(rings, scan.points_to_drop)
    # set_points applies the same flip/jitter/rotation flags open_scan would
    # have, and projects, so the two paths stay equivalent.
    scan.set_points(np.ascontiguousarray(points),
                    np.ascontiguousarray(remissions), rings=rings)

  def _ego_align(self, pre_token, cur_token):
    """4x4 mapping the pre-frame into the current ego frame, or None.

    None means "project as-is", which is the correct answer for the scene's
    first keyframe (the pre-frame IS the current scan) and the only possible
    answer when either pose is missing from the table.
    """
    if pre_token == cur_token:
      return None
    cur = self.ego_poses.get(cur_token)
    pre = self.ego_poses.get(pre_token)
    if cur is None or pre is None:
      return None
    return ego_align_matrix(cur, pre)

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

    # Radar is read straight off disk, so it must be told about the transform
    # too, or the two modalities describe two different scenes.
    radar_aug = {"DA": DA, "flip_sign": flip_sign,
                 "jitter": (jitter_x, jitter_y, jitter_z)}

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
                                     scene, sample_token, aug=radar_aug)

    # Zero the LIDAR channels outside the lidar mask (historical behaviour: the
    # mask is the lidar's valid-return mask, so range/xyz/intensity are only
    # meaningful where a lidar point landed).  The radar channels must NOT be
    # masked by it: radar sees cells lidar cannot, which is the entire point of
    # adding them, and zeroing them with the lidar mask silently discards that
    # complementary coverage.  Their own occupancy is already encoded by the
    # value zero (no radar return -> the zero-mean normalisation constant).
    if self.radar_mode == "image":
        lidar_chans = proj_full.shape[0] - 2
        if self.radar_beam_fill:
            # Wide stacks own MORE trailing radar channels (radar_valid, and
            # the pre-frame pair appended below); the lidar block is always
            # exactly the first five.
            lidar_chans = 5
        masked = proj_full.clone()
        masked[:lidar_chans] = proj_full[:lidar_chans] * proj_mask.float()
        proj_full = masked
    else:
        proj_full = proj_full * proj_mask.float()

    # ---- pre-frame -------------------------------------------------------
    # The radar-velocity plane needs the CURRENT lidar depth as the gate for
    # beam-filled pixels, but `scan` is re-opened for the pre-frame below, which
    # overwrites `proj_range`.  Snapshot it here, before that reuse.
    motion_depth = scan.proj_range.copy() if self.radar_motion else None
    motion_pre_token = sample_token
    # `temporal_mode: none` is the Table III ablation: the network gets the
    # CURRENT scan twice, so the temporal branch still runs but learns nothing
    # new, and the difference against a run with it off is the contribution of
    # temporal adjacency.  It is applied AFTER masking so the duplicate is the
    # tensor the network actually sees.
    if self.temporal_mode == "none":
        if self.radar_mode == "image" and self.radar_preframe:
            # The duplicate IS the current grid, so the pre-frame radar pair
            # is the current raster with the identity registration.
            vel_prev, valid_prev = self._radar_preframe_channels(
                scene, sample_token, None, scan.proj_range, radar_aug)
            proj_full = torch.cat(
                (proj_full, self._radar_prev_tensor(vel_prev, valid_prev)), 0)
        pre_proj_full = proj_full.clone()
    else:
        # previous keyframe in the same scene (self-duplicate at the very
        # start), or the ~50 ms sweep that precedes it -- see `_pre_frame`.
        pre_scan_file, pre_sample_token, pre_extra = self._pre_frame(
            scene, start_index, sample_token)
        motion_pre_token = pre_sample_token
        pre_paths = self.snow_sidecar_by_scan.get(pre_scan_file)
        # Keyframe pre-frames only: see `ego_align_matrix`.  The scene's first
        # keyframe duplicates itself, so `pre_sample_token == sample_token` and
        # the transform is the identity by construction.
        ego_transform = None
        if self.ego_compensate and self.temporal_source == "keyframe":
            ego_transform = self._ego_align(pre_sample_token, sample_token)
        self._open_scan(scan, pre_scan_file,
                        pre_paths[0] if pre_paths else None,
                        extra_points=pre_extra, ego_transform=ego_transform)
        pre_proj_range = torch.from_numpy(scan.proj_range).clone()
        pre_proj_xyz = torch.from_numpy(scan.proj_xyz).clone()
        pre_proj_remission = torch.from_numpy(scan.proj_remission).clone()
        # Radar-free by construction: forward() takes only geom_idx (range+xyz)
        # from the pre-frame, so the radar pair is not stacked and no radar
        # lookup happens for it -- the sweep is projected with the CURRENT
        # scan's rig either way.
        pre_proj_full = self._stack_channels(pre_proj_range, pre_proj_xyz,
                                             pre_proj_remission, scene,
                                             pre_sample_token,
                                             with_radar=False)
        if self.radar_mode == "image" and self.radar_preframe:
            # The pre-frame radar pair rides on the MAIN tensor (NN.forward
            # reads the pre tensor's geometry channels only), so the temporal
            # pair carries velocity without touching the consumed layout.
            # `ego_transform` is None exactly when the pre grid is RAW (no
            # compensation) -- the records' own pre-keyframe transforms then
            # register the returns into that raw frame.
            vel_prev, valid_prev = self._radar_preframe_channels(
                scene, pre_sample_token, ego_transform,
                pre_proj_range.numpy(), radar_aug)
            proj_full = torch.cat(
                (proj_full, self._radar_prev_tensor(vel_prev, valid_prev)), 0)

    # identifiers: path_seq = scene name, path_name = '<scan stem>.label'.
    # NOTE the stem is NOT the sample token on real nuScenes: scans are named
    # '<log>__LIDAR_TOP__<timestamp>.pcd.bin', so the stem is that whole string.
    # It is still a stable unique key, and every writer/reader derives the
    # prediction file name the same way (Layout.scan_token), so pairing holds.
    token = os.path.basename(scan_file).replace(".pcd.bin", "").replace(".bin", "")
    path_seq = scene
    path_name = token + ".label"

    # `radar_mode: end` emits a 17th element: the aggregated per-scan radar
    # vector, which the trainer hands to the model alongside the volumes.  It
    # is emitted ONLY in that mode, so every other path (lidar-only, image
    # fusion, the KITTI parser) keeps the historical 16-tuple.
    item = (proj_full, pre_proj_full, proj_mask, proj_labels, unproj_labels,
            path_seq, path_name, proj_x, proj_y, proj_range, unproj_range,
            proj_xyz, unproj_xyz, proj_remission, unproj_remissions,
            unproj_n_points)
    if self.radar_mode == "end":
        item = item + (torch.from_numpy(
            self._radar_end_vector(scene, sample_token, aug=radar_aug)),)
    # `sensor.radar_motion: true` adds ONE trailing field: the (3, H, W)
    # radar-velocity plane the model warps the pre-frame features with.  It rides
    # at the END of the tuple so every existing index keeps its meaning, and it is
    # emitted ONLY when the flag is on -- a radar-free or motion-free run keeps the
    # historical arity, which is what lets an old checkpoint (and the KITTI parser)
    # load unchanged.  `split_batch` tells it apart from the `end` vector by shape.
    if self.radar_motion:
        item = item + (torch.from_numpy(self._radar_motion_plane(
            scene, sample_token, start_index, motion_pre_token,
            aug=radar_aug, lidar_depth=motion_depth)),)
    return item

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

    # DataLoader options, measured on the 16-core XPU training host
    # (nuScenes snowfall, batch_size=1, radar_mode=image, ~1020 batches/min):
    #
    # * Per-batch assembly (range-image stacking, radar channel assembly,
    #   pre-frame pairing, default collation) already happens inside
    #   NuScenes.__getitem__, i.e. in the num_workers worker processes, and the
    #   torch IPC hands storages over through /dev/shm, so the main thread
    #   spends ~0.04 ms/batch deserialising. Nothing is left to move here.
    # * pin_memory=True is deliberately NOT set: pinned host->device copies are
    #   markedly slower than the pageable path on this torch/XPU (SYCL) build.
    #   Enabling it for the train loader alone cost ~28 ms of device time per
    #   batch (803 -> 579 batches/min in the bounded probe), i.e. ~30% slower
    #   end to end. trainer.to_device() still issues non_blocking copies
    #   whenever a buffer happens to be pinned, so pinning stays free to enable
    #   on a host where it is beneficial.
    # * persistent_workers=True is deliberately NOT set either: worker RNG state
    #   would then carry across epochs and change the augmentation draws, which
    #   would change data content for a given epoch.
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
