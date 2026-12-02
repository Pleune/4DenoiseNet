"""nuScenes-style metadata tables for MAN TruckScenes (``v1.2-mini``/``trainval``).

TruckScenes reuses the nuScenes devkit's table layout, so the joins are the
same as :py:`dataset.nuscenes.parser`: ``sample_data`` rows point at a
``calibrated_sensor`` row (extrinsics) and an ``ego_pose`` row (the vehicle
pose when the scan was taken), and the sensor *channel* is not on the record —
it lives in ``sensor.json`` behind ``calibrated_sensor.sensor_token``.

TruckScenes additions we keep but do not use for geometry:

* ``ego_motion_cabin.json`` / ``ego_motion_chassis.json`` — a truck has two
  ego frames (cab and chassis) and every ``sample``/``sample_data`` row carries
  both tokens.  Verified against ``v1.2-mini``: those rows are kinematic state
  (speed, acceleration, yaw rate, ...), NOT poses, and ``sample_data.ego_pose``
  references ``ego_pose.json`` — the ordinary nuScenes table — so the standard
  pose chain below is the right one and the motion tables are ignored.
* ``weather_annotation.json`` — wind speed/direction, precipitation,
  temperature; the scene ``description`` string carries the categorical tags
  (``weather.snow;daytime.noon;...``) that :py:`parse_description` splits.
* There is no ``lidarseg``/point-label table in TruckScenes, so nothing here
  produces semantic labels.
"""
from __future__ import annotations

import json
import os
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from dataset.nuscenes import radar as nusc_radar

__all__ = [
    "DEFAULT_VERSION",
    "RADAR_CHANNELS",
    "LIDAR_CHANNELS",
    "CAMERA_CHANNELS",
    "load_table",
    "parse_description",
    "keyframe_transform",
    "sensor_to_reference_transform",
    "TruckScenes",
]

DEFAULT_VERSION = "v1.2-mini"

# The six radar units.  Each covers roughly +-60 deg in its own sensor frame,
# so together they surround the truck; the azimuth tiling only appears once the
# calibrated_sensor + ego_pose transform is applied.
RADAR_CHANNELS = (
    "RADAR_LEFT_FRONT",
    "RADAR_LEFT_SIDE",
    "RADAR_LEFT_BACK",
    "RADAR_RIGHT_FRONT",
    "RADAR_RIGHT_SIDE",
    "RADAR_RIGHT_BACK",
)
LIDAR_CHANNELS = (
    "LIDAR_TOP_FRONT",
    "LIDAR_TOP_LEFT",
    "LIDAR_TOP_RIGHT",
    "LIDAR_LEFT",
    "LIDAR_RIGHT",
    "LIDAR_REAR",
)
CAMERA_CHANNELS = (
    "CAMERA_LEFT_FRONT",
    "CAMERA_LEFT_BACK",
    "CAMERA_RIGHT_FRONT",
    "CAMERA_RIGHT_BACK",
)

_CORE_TABLES = (
    "scene",
    "sample",
    "sample_data",
    "calibrated_sensor",
    "sensor",
    "ego_pose",
)
_OPTIONAL_TABLES = (
    "attribute",
    "category",
    "instance",
    "visibility",
    "weather_annotation",
    "ego_motion_cabin",
    "ego_motion_chassis",
)


def load_table(dataroot: str, version: str, name: str) -> List[Dict]:
    """Load one ``<version>/<name>.json`` table (``[]`` when the file is absent)."""
    path = os.path.join(dataroot, version, name + ".json")
    if not os.path.exists(path):
        return []
    with open(path, "r") as fh:
        table = json.load(fh)
    if not isinstance(table, list):
        raise ValueError("%s is not a JSON list" % path)
    return table


def parse_description(description: Optional[str]) -> Dict[str, str]:
    """Split a scene ``description`` into ``{tag family: value}``.

    ``"weather.snow;area.city;daytime.noon"`` ->
    ``{"weather": "snow", "area": "city", "daytime": "noon"}``.
    """
    tags: Dict[str, str] = {}
    if not description:
        return tags
    for item in description.split(";"):
        item = item.strip()
        if not item:
            continue
        family, _, value = item.partition(".")
        tags[family] = value if value else family
    return tags


def transform_of(record: Dict) -> np.ndarray:
    """4x4 ``record frame -> global frame`` from ``translation``/``rotation``."""
    return nusc_radar.transform_matrix(record["translation"], record["rotation"])


def sensor_to_reference_transform(src_calibrated: Dict, src_pose: Dict,
                                  ref_calibrated: Dict, ref_pose: Dict) -> np.ndarray:
    """4x4 ``src sensor frame -> reference sensor frame`` (nuScenes chain).

    ``T = inv(sensor2ego_ref) @ inv(ego2global_ref) @ ego2global_src
        @ sensor2ego_src``

    Every ``sample_data`` row carries its OWN ``ego_pose`` row in TruckScenes
    (``ego_pose.timestamp`` sits microseconds from the scan timestamp), and two
    sensors of one keyframe can reference *different* ego_pose rows, so the two
    pose terms do not always cancel — the full chain is used rather than
    assuming they do.  Same maths as
    :py:`dataset.nuscenes.radar.radar_to_lidar_matrix`, which is reused here so
    there is one implementation.

    Points need :py:`dataset.nuscenes.radar.apply_transform`; velocities take
    :py:`dataset.nuscenes.radar.rotate_vectors` (rotation only).
    """
    return nusc_radar.radar_to_lidar_matrix(src_calibrated, src_pose,
                                            ref_calibrated, ref_pose)


def keyframe_transform(calibrated_sensor: Dict, scan_pose: Dict,
                       keyframe_pose: Dict) -> np.ndarray:
    """4x4 ``sensor frame -> keyframe ego frame`` for one scan.

    ``calibrated_sensor`` is the scan's extrinsics (sensor -> that sensor's
    ego frame at scan time), ``scan_pose`` the ego pose when the scan was
    taken, ``keyframe_pose`` the ego pose of the keyframe the scan belongs to::

        T = inv(keyframe_pose) @ scan_pose @ calibrated_sensor

    Applying it puts the points in a frame whose origin is the keyframe ego
    pose, so azimuth is measured from the truck's heading at the keyframe.
    Use :py:`dataset.nuscenes.radar.rotate_vectors` for vectors such as
    velocity — those take the rotation only, never the translation.
    """
    to_global = transform_of(scan_pose) @ transform_of(calibrated_sensor)
    from_keyframe = np.linalg.inv(transform_of(keyframe_pose))
    return from_keyframe @ to_global


class TruckScenes:
    """Parsed TruckScenes metadata, indexed for radar range-image rendering.

    Only the tables needed for geometry are required; the optional ones are
    loaded when present.  Nothing touches the binary scan files.
    """

    def __init__(self, dataroot: str, version: str = DEFAULT_VERSION,
                 tables: Optional[Iterable[str]] = None) -> None:
        self.dataroot = os.path.abspath(dataroot)
        self.version = version
        root = os.path.join(self.dataroot, version)
        if not os.path.isdir(root):
            raise FileNotFoundError("no TruckScenes metadata at %s" % root)

        wanted = list(tables) if tables is not None else list(_CORE_TABLES)
        self.tables: Dict[str, List[Dict]] = {}
        for name in wanted:
            table = load_table(self.dataroot, version, name)
            if name in _CORE_TABLES and not table:
                raise FileNotFoundError("missing required table %s.json in %s"
                                        % (name, root))
            self.tables[name] = table
        for name in _OPTIONAL_TABLES:
            self.tables[name] = load_table(self.dataroot, version, name)

        scene = self.tables["scene"]
        sample = self.tables["sample"]
        sample_data = self.tables["sample_data"]
        calibrated = self.tables["calibrated_sensor"]
        sensor = self.tables["sensor"]
        ego_pose = self.tables["ego_pose"]

        self.scenes = scene
        self.scene_by_token = {row["token"]: row for row in scene}
        self.samples = sample
        self.sample_by_token = {row["token"]: row for row in sample}
        self.calibrated_by_token = {row["token"]: row for row in calibrated}
        self.pose_by_token = {row["token"]: row for row in ego_pose}
        self.sensor_by_token = {row["token"]: row for row in sensor}
        self.weather_by_token = {row["token"]: row
                                 for row in self.tables["weather_annotation"]}
        self.channel_by_calib = nusc_radar.channel_by_calibrated_sensor(
            calibrated, sensor)
        self.modality_by_channel = {row["channel"]: row.get("modality", "")
                                    for row in sensor}

        # One pass over sample_data: keyframe records bucketed per
        # (sample_token, channel), the shape the renderer wants.
        self.keyframes: Dict[str, Dict[str, Dict]] = {}
        self.keyframe_count = 0
        for record in sample_data:
            if not record.get("is_key_frame"):
                continue
            channel = self.channel_by_calib.get(record["calibrated_sensor_token"])
            if channel is None:
                continue
            self.keyframe_count += 1
            self.keyframes.setdefault(record["sample_token"], {})[channel] = record

    # -- scenes -------------------------------------------------------------
    def scene_records(self) -> List[Dict]:
        """Scenes enriched with parsed environment tags."""
        out: List[Dict] = []
        for scene in self.scenes:
            tags = parse_description(scene.get("description"))
            out.append({
                "token": scene["token"],
                "name": scene.get("name", scene["token"]),
                "description": scene.get("description", ""),
                "nbr_samples": scene.get("nbr_samples", 0),
                "first_sample_token": scene.get("first_sample_token"),
                "last_sample_token": scene.get("last_sample_token"),
                "tags": tags,
                "weather": tags.get("weather", "unknown"),
                "time_of_day": tags.get("daytime", "unknown"),
                "annotation": self.weather_by_token.get(
                    scene.get("weather_annotation_token", ""), {}),
            })
        out.sort(key=lambda row: row["name"])
        return out

    def scene(self, name_or_token: str) -> Dict:
        """Look a scene up by ``name`` (or token); raises when unknown."""
        for record in self.scene_records():
            if record["name"] == name_or_token or record["token"] == name_or_token:
                return record
        known = ", ".join(row["name"] for row in self.scene_records()[:5])
        raise KeyError("no TruckScenes scene %r (e.g. %s)" % (name_or_token, known))

    def samples_of_scene(self, scene_token: str) -> List[Dict]:
        """Samples belonging to a scene, oldest first."""
        rows = [row for row in self.samples if row.get("scene_token") == scene_token]
        rows.sort(key=lambda row: row.get("timestamp", 0))
        return rows

    # -- files --------------------------------------------------------------
    def data_path(self, filename: str) -> str:
        """Absolute path for a ``filename`` field (relative to the dataset root)."""
        return os.path.join(self.dataroot, filename)

    def reference_record(self, sample_token: str, channel: str) -> Dict:
        """Keyframe record of the *reference* channel of one sample.

        The reference channel defines the sensor frame every other scan is
        transformed into, so it must have a keyframe row in this sample.
        """
        record = self.keyframes.get(sample_token, {}).get(channel)
        if record is None:
            raise KeyError("sample %r has no keyframe for %s" % (sample_token, channel))
        calibrated = self.calibrated_by_token.get(record["calibrated_sensor_token"])
        pose = self.pose_by_token.get(record["ego_pose_token"])
        if calibrated is None or pose is None:
            raise KeyError("sample %r: %s has no calibrated_sensor/ego_pose row"
                           % (sample_token, channel))
        return {
            "channel": channel,
            "record": record,
            "calibrated_sensor": calibrated,
            "pose": pose,
            "path": self.data_path(record["filename"]),
            # this channel *is* the target frame, so its transform is identity
            "transform": np.eye(4, dtype=np.float64),
            "timestamp": record.get("timestamp", 0),
        }

    def records(self, sample_token: str,
                channels: Sequence[str],
                reference: Optional[str] = None) -> List[Dict]:
        """Keyframe records for one sample restricted to ``channels``.

        With ``reference=None`` the ``transform`` maps the sensor frame into the
        sample's *keyframe ego frame*.  With ``reference=<channel>`` (e.g.
        ``LIDAR_TOP_FRONT``) every scan is instead expressed in that channel's
        **sensor frame**, which is what makes a radar raster land pixel-for-
        pixel on the LiDAR range image built from the same channel::

            {"channel", "record", "calibrated_sensor", "pose",
             "keyframe_pose", "reference", "path", "transform", "timestamp"}
        """
        bucket = self.keyframes.get(sample_token, {})
        sample = self.sample_by_token.get(sample_token)
        if sample is None:
            raise KeyError("no sample %r" % sample_token)
        keyframe_pose = self.pose_by_token.get(sample.get("ego_pose_token", ""))
        if keyframe_pose is None:
            raise KeyError("sample %r has no ego_pose row" % sample_token)
        if reference is None:
            ref = None
        else:
            ref = self.reference_record(sample_token, reference)

        out: List[Dict] = []
        for channel in channels:
            record = bucket.get(channel)
            if record is None:
                continue
            calibrated = self.calibrated_by_token.get(
                record["calibrated_sensor_token"])
            pose = self.pose_by_token.get(record["ego_pose_token"])
            if calibrated is None or pose is None:
                continue
            if ref is None:
                transform = keyframe_transform(calibrated, pose, keyframe_pose)
            elif channel == reference:
                transform = np.eye(4, dtype=np.float64)
            else:
                transform = sensor_to_reference_transform(
                    calibrated, pose, ref["calibrated_sensor"], ref["pose"])
            out.append({
                "channel": channel,
                "record": record,
                "calibrated_sensor": calibrated,
                "pose": pose,
                "keyframe_pose": keyframe_pose,
                "reference": reference,
                "path": self.data_path(record["filename"]),
                "transform": transform,
                "timestamp": record.get("timestamp", sample.get("timestamp", 0)),
            })
        return out

    def radar_records(self, sample_token: str,
                      channels: Optional[Sequence[str]] = None,
                      reference: Optional[str] = None) -> List[Dict]:
        """Keyframe radar records (all six units unless ``channels`` narrows it)."""
        return self.records(sample_token,
                            tuple(channels) if channels else RADAR_CHANNELS,
                            reference=reference)

    def lidar_records(self, sample_token: str,
                      channels: Optional[Sequence[str]] = None,
                      reference: Optional[str] = None) -> List[Dict]:
        """Keyframe LiDAR records; note their PCDs are ``binary_compressed``."""
        return self.records(sample_token,
                            tuple(channels) if channels else LIDAR_CHANNELS,
                            reference=reference)

    def keyframe_samples(self, scene_token: Optional[str] = None) -> List[Dict]:
        """Samples that have at least one radar keyframe, oldest first."""
        out: List[Dict] = []
        for sample in sorted(self.samples, key=lambda row: row.get("timestamp", 0)):
            if scene_token is not None and sample.get("scene_token") != scene_token:
                continue
            if any(channel in RADAR_CHANNELS
                   for channel in self.keyframes.get(sample["token"], {})):
                out.append(sample)
        return out

    def summarize(self) -> Dict:
        """Counts useful for logs and sanity checks."""
        scenes = self.scene_records()
        weather: Dict[str, int] = {}
        for record in scenes:
            weather[record["weather"]] = weather.get(record["weather"], 0) + 1
        return {
            "dataroot": self.dataroot,
            "version": self.version,
            "scenes": len(scenes),
            "samples": len(self.samples),
            "keyframe_records": self.keyframe_count,
            "channels": sorted(self.channel_by_calib.values()),
            "weather": weather,
        }
