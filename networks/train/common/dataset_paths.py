#!/usr/bin/env python3
# This file is covered by the LICENSE file in the root of this project.
"""Layout-agnostic scan/label path resolution.

Historically every script (infer.py, snow_evaluate_iou.py, DROR_infer.py,
snow_visualize.py) hardcoded KITTI's
``<root>/sequences/<NN>/{snow_velodyne,snow_labels}`` tree and zero-padded
integer sequence names.  nuScenes has a completely different layout:

    samples/LIDAR_TOP/<log>__LIDAR_TOP__<timestamp>.pcd.bin   (scan stems are
        timestamp names -- they are NOT the sample token)
    lidarseg/<version>/<sample_data_token>_lidarseg.bin       (FLAT: one
        directory for the whole version, keyed by sample_data token)

and string scene names ("scene-0001").  The only reliable way to find these
files is the metadata tables (``sample_data.json`` records ``filename``;
``lidarseg.json`` maps ``sample_data_token`` -> ``filename``), so this module
builds a single metadata-driven index that BOTH the downstream scripts (via
``Layout``) and the training parser consume.  That sharing is deliberate: the
first version of this module *reconstructed* paths from the token
(``samples/LIDAR_TOP/<token>.pcd.bin``, ``lidarseg/<ver>/<scene>/<token>...``),
which is what the synthetic fixture happened to look like but is wrong for
real nuScenes -- evaluate_iou.py found no predictions and evaluated nothing,
and DROR_infer.py crashed on a missing scan, while the parser (which trusts
the JSON) worked fine.  One index, one truth.

A dataset is treated as nuScenes iff its data config has a ``files:`` block
(see config/labels/nuscenes-lidarseg.yaml).  Otherwise the legacy KITTI
behaviour is used verbatim, so that config stays runnable.
"""
import json
import os


def load_json(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(
            "nuScenes metadata table not found: {}\n"
            "Pass --dataset pointing at the nuScenes root that contains "
            "<version>/sample.json, <version>/scene.json, ...".format(path))
    with open(path, 'r') as f:
        return json.load(f)


def build_index(dataroot, version, scenes, gt=True, lidar_channel="LIDAR_TOP"):
    """Metadata-driven keyframe index (the single source of truth).

    Returns ``{scene_name: [(timestamp, sample_token, scan_path, label_path)]}``
    for the requested scenes, each list sorted by timestamp.  ``label_path`` is
    None when ``gt`` is False (e.g. v1.0-test, which ships no lidarseg.json).

    Real nuScenes file names cannot be derived from a token, so scan and label
    paths are taken from ``sample_data.json``'s ``filename`` and from
    ``lidarseg.json``'s ``sample_data_token -> filename`` mapping respectively.
    """
    ver_dir = os.path.join(dataroot, version)
    scenes_tbl = load_json(os.path.join(ver_dir, "scene.json"))
    samples_tbl = load_json(os.path.join(ver_dir, "sample.json"))
    sample_data_tbl = load_json(os.path.join(ver_dir, "sample_data.json"))
    lidarseg_tbl = []
    if gt and os.path.isfile(os.path.join(ver_dir, "lidarseg.json")):
        lidarseg_tbl = load_json(os.path.join(ver_dir, "lidarseg.json"))

    token2scene = {s["token"]: s["name"] for s in scenes_tbl}
    sample_info = {s["token"]: (token2scene.get(s["scene_token"], ""),
                                 s["timestamp"])
                   for s in samples_tbl}

    # sample_data_token -> label filename (FLAT lidarseg/<version>/ tree).
    label_by_sd = {rec["sample_data_token"]: rec["filename"]
                   for rec in lidarseg_tbl}

    wanted = set(str(s) for s in scenes)
    by_scene = {name: [] for name in wanted}
    for sd in sample_data_tbl:
        if not sd.get("is_key_frame", False):
            continue
        fname = sd.get("filename", "")
        if not fname.startswith("samples/"):
            continue  # sweeps/ are not annotated
        if "/" + lidar_channel + "/" not in fname and \
                not fname.startswith("samples/" + lidar_channel):
            continue
        scene_name, ts = sample_info.get(sd["sample_token"], ("", 0))
        if scene_name not in wanted:
            continue
        scan_file = os.path.join(dataroot, fname)
        label_file = None
        if gt:
            lab_rel = label_by_sd.get(sd["token"])
            if lab_rel is None:
                continue  # keyframe without a label
            label_file = os.path.join(dataroot, lab_rel)
        by_scene[scene_name].append((ts, sd["sample_token"], scan_file,
                                     label_file))

    for name in by_scene:
        by_scene[name].sort(key=lambda e: e[0])
    return by_scene


def scene_dir_name(seq):
    """KITTI sequences are 0-padded integers; nuScenes scenes are strings."""
    s = str(seq)
    if s.lstrip('-').isdigit():
        return '{0:02d}'.format(int(s))
    return s


class Layout:
    def __init__(self, dataroot, DATA):
        self.dataroot = dataroot
        self.DATA = DATA or {}
        self.files = self.DATA.get("files")
        # `version` exists BOTH at the top level and inside `files:`, and the two
        # can disagree (a harness that overrides only one of them).  The parser
        # resolves `files.version` FIRST, so Layout must use the same precedence
        # or the two would read different metadata directories and silently
        # disagree about which scenes/labels exist.
        if self.files is not None:
            self.version = self.files.get("version") or self.DATA.get(
                "version", "v1.0-trainval")
        else:
            self.version = self.DATA.get("version", "v1.0-trainval")
        self.is_nuscenes = self.files is not None
        if self.is_nuscenes:
            self.scan_ext = self.files.get("scan_ext", ".pcd.bin")
            self.label_ext = self.files.get("label_ext", "_lidarseg.bin")
            self.lidar_channel = self.files.get("lidar_channel", "LIDAR_TOP")
            self._index_cache = None

    # ------------------------------------------------------------------ KITTI
    def _legacy_dir(self, seq, sub):
        return os.path.join(self.dataroot, "sequences", scene_dir_name(seq), sub)

    def _legacy_files(self, directory, suffix):
        if not os.path.isdir(directory):
            return []
        names = [os.path.join(directory, f) for f in os.listdir(directory)
                 if f.endswith(suffix)]
        names.sort()
        return names

    # --------------------------------------------------------------- nuScenes
    def _all_scenes(self):
        """Every scene name in the version (the index must cover all of them)."""
        scenes = load_json(os.path.join(self.dataroot, self.version,
                                        "scene.json"))
        return [s["name"] for s in scenes]

    def _index(self, gt=True):
        """Shared metadata-driven keyframe index (cached per `gt`)."""
        if self._index_cache is None:
            self._index_cache = {}
        if gt not in self._index_cache:
            self._index_cache[gt] = build_index(
                self.dataroot, self.version, self._all_scenes(), gt=gt,
                lidar_channel=self.lidar_channel)
        return self._index_cache[gt]

    def scene_descriptions(self):
        """{scene_name: description} from scene.json (for weather reporting)."""
        if not self.is_nuscenes:
            return {}
        scenes = load_json(os.path.join(self.dataroot, self.version,
                                        "scene.json"))
        return {s["name"]: s.get("description", "") for s in scenes}

    # ------------------------------------------------------------------- API
    def scene_tokens(self, scene):
        if not self.is_nuscenes:
            return None
        return [e[1] for e in self._index().get(scene, [])]

    def scene_entries(self, scene, gt=True):
        """[(timestamp, sample_token, scan_path, label_path)] for a scene."""
        return self._index(gt=gt).get(scene, [])

    def scan_files(self, scene):
        if self.is_nuscenes:
            return [e[2] for e in self._index().get(scene, [])]
        return self._legacy_files(self._legacy_dir(scene, "snow_velodyne"), ".bin")

    def label_files(self, scene):
        if self.is_nuscenes:
            return [e[3] for e in self._index().get(scene, [])]
        return self._legacy_files(self._legacy_dir(scene, "snow_labels"), ".label")

    def prediction_dir(self, pred_root, scene):
        return os.path.join(pred_root, "sequences", scene_dir_name(scene), "predictions")

    def prediction_files(self, pred_root, scene):
        return self._legacy_files(self.prediction_dir(pred_root, scene), ".label")

    def create_prediction_dir(self, pred_root, scene):
        path = self.prediction_dir(pred_root, scene)
        os.makedirs(path, exist_ok=True)
        return path

    def token_from_prediction(self, pred_file):
        """'<token>.label' -> '<token>' (works for KITTI's '<NNNNNN>.label' too)."""
        base = os.path.basename(pred_file)
        if base.endswith(".label"):
            base = base[:-len(".label")]
        return base

    def prediction_by_token(self, pred_root, scene):
        """{token: prediction_file}.

        Matching by file name would be wrong for nuScenes: scene keyframes are
        ordered by timestamp, whereas tokens are random hex, so a lexicographic
        sort of '<token>.label' does NOT reproduce the scan order.  Always pair
        scan and prediction through the shared token.
        """
        return {self.token_from_prediction(f): f
                for f in self.prediction_files(pred_root, scene)}

    def scan_token(self, scan_file):
        """Stable prediction key for a scan file.

        Real nuScenes: 'samples/LIDAR_TOP/<log>__LIDAR_TOP__<ts>.pcd.bin' ->
        '<log>__LIDAR_TOP__<ts>' (the scan stem; NOT the sample token).
        KITTI: '000000.bin' -> '000000'.  Every writer and reader derives the
        prediction file name through this method, so scan/prediction pairing is
        consistent even though the stem is not a token.
        """
        base = os.path.basename(scan_file)
        if self.is_nuscenes:
            ext = self.scan_ext
            if base.endswith(ext):
                return base[:-len(ext)]
            return os.path.splitext(base)[0]
        return os.path.splitext(base)[0] if base.endswith('.bin') else base.split('.')[0]


def weather_key(description, keywords=None):
    keywords = keywords or {
        'snow': ['snow', 'snowy'],
        'rain': ['rain', 'rainy', 'wet'],
        'fog': ['fog', 'foggy', 'mist'],
    }
    d = (description or '').lower()
    for key, kws in keywords.items():
        if any(kw in d for kw in kws):
            return key
    return 'clear'


def resolve_sensor(CFG, dataset_name=None):
    """Sensor geometry (H, W, fov_up, fov_down) from a DATA config.

    DROR_infer.py and utils/visualize.py only receive a data/labels config, so
    the geometry has to be present there (the nuScenes configs carry a `sensor:`
    block that mirrors the arch config).

    A config whose ``name`` is ``nuscenes`` but that has no ``sensor`` block used
    to fall through to KITTI's HDL-64 defaults (64x2048, fov 3/-25) and produce
    silently wrong projections, so that case now raises instead.  Pure KITTI
    configs keep the historical defaults.
    """
    sensor = CFG.get("sensor") or {}
    name = (dataset_name or CFG.get("name") or "").lower()
    if not sensor:
        if name == "nuscenes":
            raise ValueError(
                "Data config {} has no `sensor:` block. DROR_infer.py and "
                "utils/visualize.py read the sensor geometry from the data "
                "config, so nuScenes configs must carry one (copy the `sensor:` "
                "block from networks/fourdenoisenet.yml).".format(name))
        sensor = {}
    img = sensor.get("img_prop", {}) or {}
    return (img.get("height", 64), img.get("width", 2048),
            sensor.get("fov_up", 3.0), sensor.get("fov_down", -25.0))
