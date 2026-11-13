#!/usr/bin/env python3

import argparse
#from msilib import sequence
import subprocess
import datetime
from traceback import print_tb
import yaml
from shutil import copyfile
import os
import shutil
import __init__ as booger
import glob
import numpy as np
import torch
import torch.nn.functional as F
from common.laserscan import LaserScan
from common.dataset_paths import Layout, resolve_sensor
import time


def snowfall_sidecar_for(layout, snowfall_dir, scene, sample_token):
    """(sidecar, augmented-labels) for a keyframe, or None when absent.

    Mirrors evaluate_iou.py's resolver so the BASELINE is scored on the same
    cloud the denoiser is: a prediction made on the raw scan has one id per raw
    point (34720) while the snowfall-aware evaluator loads ~30 400 augmented
    ones, and that mismatch is a hard error rather than a wrong number.
    """
    if not snowfall_dir or not layout.is_nuscenes:
        return None
    from dataset.nuscenes import sidecar as snowfall_sidecar
    sidecar_file, labels_file = snowfall_sidecar.mirror_paths(
        snowfall_dir, scene, sample_token)
    if not (os.path.isfile(sidecar_file) and os.path.isfile(labels_file)):
        return None
    return sidecar_file, labels_file

def key_func(x):
    return os.path.split(x)[-1]


def dror_predict(points, proj_xyz, proj_idx, H, W, alpha=0.16, beta=3.0,
                 k_min=3, sr_min=0.04, search=5):
    """Per-point DROR outlier flags (1 = outlier / bad-weather point).

    Dynamic Radius Outlier Removal on a range image: a point is an outlier when
    fewer than ``k_min`` of its ``search``x``search`` image neighbours fall
    inside a radius that grows with range (``max(sr_min, beta * alpha * range)``).

    The range image comes from ``LaserScan``'s spherical projection, and points
    are mapped back through ``proj_idx`` -- upstream instead reshaped the raw
    point array to (3, H, W), which silently assumed the file was stored in
    range-image order AND that there were exactly H*W points.  Both hold for
    snowy-KITTI but neither holds for nuScenes.
    """
    search_dim = search ** 2
    pad = int((search - 1) / 2)

    # Cells with no point hold -1 and would look like a phantom blob at the
    # origin, so they are excluded by `valid`.
    valid = proj_idx.reshape(-1) >= 0

    proj_xyz_t = torch.from_numpy(proj_xyz).permute(2, 0, 1).unsqueeze(0)
    proj_range = torch.linalg.norm(proj_xyz_t, dim=1, keepdim=True)

    unfold_inputs = F.unfold(proj_xyz_t, kernel_size=(search, search),
                             padding=(pad, pad))
    # unfold interleaves the (x, y, z) channel triple per neighbour; split the
    # triples back out and restack group-major -> (3, search^2, H*W).
    x_points = unfold_inputs[:, 0 * search_dim:1 * search_dim, :]
    y_points = unfold_inputs[:, 1 * search_dim:2 * search_dim, :]
    z_points = unfold_inputs[:, 2 * search_dim:3 * search_dim, :]
    xyz_points = torch.cat((x_points, y_points, z_points), dim=0)
    xyz_points = xyz_points.reshape(3, search_dim, H * W)

    # Euclidean distance from each cell's point to each of its neighbours:
    # (3, search^2, H*W) vs (3, 1, H*W) -> (search^2, H*W)
    flat = proj_xyz_t.reshape(3, H * W)
    # .numpy() is REQUIRED, not cosmetic: the radius compare below mixes with a
    # numpy array, and real torch defines no Tensor-vs-ndarray comparison
    # (`TypeError: '<' not supported between instances of 'Tensor' and
    # 'numpy.ndarray'`).  The numpy-backed torch test stub does not reproduce
    # that, so without this the bug only appears with real torch.
    differences = torch.linalg.norm(xyz_points - flat.unsqueeze(1), dim=0).numpy()

    proj_range = proj_range.reshape(-1)
    sr_p_map = np.where(proj_range < sr_min, sr_min, beta * (proj_range * alpha))

    radius_inliers = np.count_nonzero((differences < sr_p_map), axis=0)
    pred_cells = (radius_inliers < k_min).astype(np.float64)

    # map cells back to per-point flags; empty cells stay "not an outlier"
    point_pred = np.zeros((points.shape[0],))
    idx = proj_idx.reshape(-1)
    point_pred[idx[valid]] = pred_cells[valid]
    return point_pred


def apply_weather_mask(predictions, pos_raw, neg_raw):
    """Outlier flag -> RAW class id.

    `predictions` is truthy where DROR flagged a point as an outlier.  Flagged
    points get the positive (weather-noise/snow) RAW id, the rest the negative
    (clean) one.  Instance bits stay 0 (nuScenes labels have no instance bits).
    """
    pred_np = np.asarray(predictions)
    return np.where(pred_np.astype(bool), pos_raw, neg_raw).astype(np.uint32)


def resolve_weather_classes(CONFIG, prefer_snow=False):
    """Map the config's class NAMES to the (positive, negative) RAW label ids.

    DROR flags sparse/isolated points as the positive ("bad weather") class.
    Which raw id that is depends on the label space: snowy-KITTI calls it
    'snow' (raw 1, negative 'non-snow' = 0) while nuScenes-lidarseg calls the
    real anomaly class 'noise' (raw 0, negative 'clean' = raw 1).

    A hardcoded 1 would be a silent no-op on KITTI and *exactly inverted* on
    nuScenes, so both ends are resolved from the names instead.

    nuScenes also carries raw 32 'snow', the SYNTHETIC snowfall label written by
    tools/make_snowfall_nuscenes.py.  In the DEFAULT data config both raw 0
    (real lidarseg void) and raw 32 map to the SAME xentropy slot, so they are
    ONE class to the model and to the loss -- predicting either scores
    identically after the remap, and only the representative raw id is used.

    ``prefer_snow=True`` (DROR run against snowfall-augmented scans via
    ``--snowfall-dir``) only has an effect when the config keeps snow SEPARATE
    (a 4-way `learning_map_inv`): there the ground truth being scored IS raw 32,
    so predicting raw 0 would score a snow IoU of 0.000 by construction -- that
    was measured, not assumed.  With the merged space the flag is a no-op, and
    the resolution below notices that through `learning_map` rather than
    assuming it.

    Returns (pos_raw, neg_raw).
    """
    labels = CONFIG["labels"]
    inv = CONFIG["learning_map_inv"]
    fwd = CONFIG.get("learning_map", {}) or {}

    def xentropy_of(raw_id):
        """xentropy slot a raw id feeds, or None if the config does not map it."""
        if raw_id in fwd:
            return fwd[raw_id]
        if int(raw_id) in fwd:
            return fwd[int(raw_id)]
        return None

    def name_of(raw_id):
        return str(labels.get(int(raw_id), labels.get(raw_id, ""))).lower()

    # Substring tests would be order-dependent in two ways:
    #   * "non-snow" CONTAINS "snow", so a naive scan selects KITTI's negative
    #     class as the positive one;
    #   * nuScenes now carries BOTH 'noise' (real lidarseg void) and 'snow'
    #     (the synthetic-snow class added for the simulation), and the first
    #     match would depend on dict ordering.
    # So candidates are COLLECTED and then resolved by explicit precedence:
    # DROR must predict the real anomaly class the labels actually contain, and
    # synthetic snow is not it -- predicting raw 32 would be a silent no-op on
    # any unaugmented scan.
    # The PRIORITY ITSELF flips -- merely reordering the list would not work,
    # because `min()` below selects on the priority and noise would still win.
    noise_prio, snow_prio = (1, 0) if prefer_snow else (0, 1)
    pos_candidates = [(noise_prio, r) for r in inv.values() if "noise" in name_of(r)]
    snow_candidates = [r for r in inv.values()
                       if "snow" in name_of(r) and "non-snow" not in name_of(r)]
    # If the config merges snow into the same slot as noise, `prefer_snow` has
    # nothing to choose between: select the noise representative so DROR writes
    # the id real (unaugmented) scans contain.  Discarding the snow candidates
    # here (rather than reordering priorities) is what makes the merged and
    # 4-way configs behave correctly through the SAME code path.
    noise_slots = {xentropy_of(r) for r in inv.values() if "noise" in name_of(r)}
    if any(xentropy_of(r) in noise_slots for r in snow_candidates):
        snow_candidates = []
    if snow_candidates:
        pos_candidates += [(snow_prio, r) for r in snow_candidates]
    neg_candidates = [(prio, raw_id) for prio, raw_id in
                      ((0, r) for r in inv.values() if "clean" in name_of(r))
                      ] + [(1, r) for r in inv.values() if "non-snow" in name_of(r)]

    pos_raw = min(pos_candidates)[1] if pos_candidates else None
    neg_raw = min(neg_candidates)[1] if neg_candidates else None
    # A negative that collides with the positive is always a config error, and
    # silently predicting one class would make every score look like a bug.
    if pos_raw is not None and pos_raw == neg_raw:
        raise ValueError(
            "Positive and negative classes both resolve to raw {}; the data "
            "config's class names are ambiguous.".format(pos_raw))
    if pos_raw is None or neg_raw is None:
        raise ValueError(
            "Could not identify the positive/negative classes from the data "
            "config (labels={}, learning_map_inv={}).  Add a class whose name "
            "contains 'noise'/'snow' for the positive class and 'clean'/"
            "'non-snow' for the negative one.  Note 'noise' wins over 'snow' "
            "when both are present: DROR predicts the real anomaly class."
            .format(labels, inv))
    return pos_raw, neg_raw


if __name__ == '__main__':
    
    splits = ["train", "valid", "test"]
    parser = argparse.ArgumentParser("./DROR_infer.py")
    parser.add_argument(
        '--dataset', '-d',
        type=str,
        required=True,
        help='Dataset to test with. No Default',
    )
    
    parser.add_argument(
        '--data_cfg', '-dc',
        type=str,
        required=True,
        default=None,
        help='Directory to get the data config.'
    )

    parser.add_argument(
        '--split', '-s',
        type=str,
        required=False,
        default=None,
        help='Split to evaluate on. One of ' +
             str(splits) + '. Defaults to %(default)s',
    )

    parser.add_argument(
        '--predictions', '-p',
        type=str,
        required=True,
        help='Directory of the predictions.',
    )
    parser.add_argument(
        '--snowfall-dir', '-sd',
        type=str,
        required=False,
        default=None,
        help='Run DROR on the SYNTHETIC snowfall cloud under this dir '
             '(the converter output root), so the baseline is scored on the '
             'same input as a snow-trained model.',
    )

    FLAGS, unparsed = parser.parse_known_args()

    print("----------")
    print("INTERFACE:")
    print("dataset", FLAGS.dataset)
    print("data_cfg", FLAGS.data_cfg)
    print("infering", FLAGS.split)
    print("predictions", FLAGS.predictions)
    print("----------")

    # open arch config file
    try:
        print("Opening data config file from %s" % FLAGS.data_cfg)
        CONFIG = yaml.safe_load(open(FLAGS.data_cfg, 'r'))
    except Exception as e:
        print(e)
        print("Error opening arch yaml file.")
        quit()
    
    sequences = CONFIG["split"][FLAGS.split]

    # Layout-agnostic: KITTI (sequences/<NN>/snow_velodyne) or nuScenes
    # (flat samples/LIDAR_TOP + string scene names).  Geometry comes from the
    # data config's `sensor` block when present, else KITTI's HDL-64 defaults.
    layout = Layout(FLAGS.dataset, CONFIG)
    H, W, fov_up, fov_down = resolve_sensor(CONFIG)

    snowfall_dir = FLAGS.snowfall_dir
    if snowfall_dir:
        print("snowfall dir", snowfall_dir,
              "(predictions will be made on the AUGMENTED cloud)")

    # DROR flags sparse/isolated points as the positive ("bad weather") class.
    # Resolve both ends from the config's class NAMES (see the helper above):
    # raw 1/0 for snowy-KITTI, raw 0/24 for nuScenes-lidarseg.
    pos_raw, neg_raw = resolve_weather_classes(CONFIG,
                                               prefer_snow=bool(snowfall_dir))
    print("DROR positive class: raw {}".format(pos_raw))
    print("DROR negative class: raw {}".format(neg_raw))

    alpha = 0.16
    beta = 3.0
    k_min = 3
    sr_min = 0.04
    search = 5

    feat = int(layout.files.get("scan_feature_dim", 4)) if layout.is_nuscenes else 4
    usech = int(layout.files.get("scan_use_channels", 4)) if layout.is_nuscenes else 4
    Scan = LaserScan(project=True, H=H, W=W, fov_up=fov_up, fov_down=fov_down,
                     feature_dim=feat, use_channels=usech)

    for seq in sequences:
        scans = layout.scan_files(seq)
        tokens = layout.scene_tokens(seq) or []
        for scan in range(len(scans)):
            #if scan < 1900: continue
            sidecar = (snowfall_sidecar_for(layout, snowfall_dir, seq, tokens[scan])
                       if scan < len(tokens) else None)
            if sidecar is None:
                Scan.open_scan(scans[scan])
            else:
                # The sidecar index was built against an array that still
                # carries the ring column, so read at scan_feature_dim width.
                from dataset.nuscenes import sidecar as snowfall_sidecar
                raw = np.fromfile(scans[scan], dtype=np.float32)
                raw = raw.reshape((-1, feat))
                augmented, _ = snowfall_sidecar.reconstruct(
                    raw, sidecar_file=sidecar[0])
                Scan.set_points(np.ascontiguousarray(augmented[:, :3]),
                                np.ascontiguousarray(augmented[:, 3]))
            points = Scan.points
            predictions = dror_predict(points, Scan.proj_xyz, Scan.proj_idx, H, W,
                                       alpha=alpha, beta=beta, k_min=k_min,
                                       sr_min=sr_min, search=search)
            
            print("sequence: ", seq, "index: ", scan, "/", len(scans),
                  "noise/snow count: ", np.count_nonzero(predictions))
            
            # Outlier -> the positive (noise/snow) RAW id, else the negative
            # (clean) one.  Raw ids keep prediction files in the same space as
            # the ground truth, which is what evaluate_iou.py and the
            # visualiser expect.  `apply_weather_mask` is factored out so the
            # DIRECTION of this mapping is unit-testable -- an inverted write
            # still emits values in {0,1} and would otherwise pass every test.
            label = apply_weather_mask(predictions, pos_raw, neg_raw)

            # Write '<token>.label' so evaluate_iou.py can pair scan <-> prediction
            # by token for both datasets (KITTI tokens are already '000000'..).
            tok = layout.scan_token(scans[scan])
            if not layout.is_nuscenes and tok.isdigit():
                # KITTI scans are named '0'..'N'; the repo writes 6-digit names.
                # nuScenes tokens are already the exact file stem.
                tok = tok.zfill(6)
            path = os.path.join(layout.create_prediction_dir(FLAGS.predictions, seq),
                                tok + ".label")
            label.tofile(path)