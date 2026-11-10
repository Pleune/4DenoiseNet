#!/usr/bin/env python3
# This file is covered by the LICENSE file in the root of this project.
#
# Layout-agnostic point-wise evaluation (KITTI *and* nuScenes).
#
# Renamed from snow_evaluate_iou.py.  Two changes vs upstream:
#   * scan/label/prediction paths come from common/dataset_paths.Layout, so the
#     script works on nuScenes' flat samples/LIDAR_TOP + per-scene lidarseg tree
#     as well as KITTI's sequences/<NN>/snow_velodyne tree.
#   * metrics are additionally reported per weather bucket (snow / rain / fog),
#     derived from scene.json descriptions, because nuScenes-lidarseg has no
#     dedicated "snow" class -- weather-snow is a scene property, not a label.

import argparse
import os
import yaml
import sys
import numpy as np
import torch
import __init__ as booger

from common.dataset_paths import Layout, weather_key, resolve_sensor
from tasks.semantic.modules.ioueval import iouEval
from common.laserscan import SemLaserScan

# possible splits
splits = ['train', 'valid', 'test']

# The nuScenes data config lives at the repository root, but this script is run
# from networks/train/tasks/semantic (that is what `import __init__ as booger`
# requires), so a CWD-relative default would not resolve.  Anchor it on __file__.
def _find_repo_root(start):
    """Walk up until the repository root is found.

    Do NOT stop at the first `config/labels` -- networks/train/tasks/semantic has
    one too (holding snowy-kitti.yaml), and this script lives below it.
    """
    cur = os.path.abspath(start)
    while True:
        if (os.path.isdir(os.path.join(cur, "config", "labels"))
                and os.path.isdir(os.path.join(cur, "tools"))
                and os.path.isdir(os.path.join(cur, "utils"))):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            return os.path.dirname(os.path.abspath(start))  # give up gracefully
        cur = parent


_REPO_ROOT = _find_repo_root(__file__)
_DEFAULT_DATA_CFG = os.path.join(_REPO_ROOT, "config", "labels",
                                 "nuscenes-lidarseg.yaml")


def save_to_log(logdir, logfile, message):
    f = open(logdir + '/' + logfile, "a")
    f.write(message + '\n')
    f.close()
    return


def make_label_scan(layout, CFG, for_prediction=False):
    """A label-only SemLaserScan configured for the dataset at hand.

    Ground truth follows the dataset's own encoding (KITTI: int32 with the
    semantic id in the low 16 bits; nuScenes: uint8).  Prediction files are
    *always* written by this repo's own tools (infer.py writes int32, DROR
    writes uint32) as one whole raw class id per point in '<token>.label'.
    """
    H, W, fov_up, fov_down = resolve_sensor(CFG)
    if for_prediction:
        label_dtype, label_has_instance, label_ext = np.int32, False, ".label"
    elif layout.is_nuscenes:
        label_dtype = layout.files.get("label_dtype", "uint8")
        label_has_instance = bool(layout.files.get("label_has_instance", False))
        label_ext = layout.files.get("label_ext", ".label")
    else:
        label_dtype, label_has_instance, label_ext = np.int32, True, ".label"

    return SemLaserScan(
        project=False,
        H=H,
        W=W,
        fov_up=fov_up,
        fov_down=fov_down,
        feature_dim=int(layout.files.get("scan_feature_dim", 4)) if layout.is_nuscenes else 4,
        use_channels=int(layout.files.get("scan_use_channels", 4)) if layout.is_nuscenes else 4,
        label_dtype=label_dtype,
        label_has_instance=label_has_instance,
        label_ext=label_ext)


def eval_scenes(scene_list, layout, CFG, remap_lut, ignore, nr_classes, device,
                split_name, pred_root, limit=None, quiet=False):
    """Accumulate an iouEval over every (scan, label, prediction) in scene_list.

    Returns (accuracy, mean_iou, class_jaccard, n_files) or None if no files.
    """
    evaluator = iouEval(nr_classes, device, ignore)
    evaluator.reset()
    n_files = 0
    for scene in scene_list:
        scan_names = layout.scan_files(scene)
        label_names = layout.label_files(scene)
        pred_by_token = layout.prediction_by_token(pred_root, scene)
        if len(pred_by_token) == 0:
            print("  no predictions found for scene {} -> skipping".format(scene))
            continue
        assert len(label_names) == len(scan_names), \
            "scene {}: {} scans but {} labels".format(scene, len(scan_names), len(label_names))

        # pair scan <-> label <-> prediction by token, never by sorted name:
        # nuScenes keyframes are ordered by timestamp while tokens are random hex.
        triples = []
        for scan_file, label_file in zip(scan_names, label_names):
            tok = layout.scan_token(scan_file)
            if tok in pred_by_token:
                triples.append((scan_file, label_file, pred_by_token[tok]))
        if not triples:
            print("  no predictions matched by token for scene {} -> skipping".format(scene))
            continue
        if len(triples) != len(scan_names):
            print("  WARNING scene {}: {} of {} scans have a prediction".format(
                scene, len(triples), len(scan_names)))

        for scan_file, label_file, pred_file in triples:
            if not quiet:
                print("evaluating label ", label_file, "with", pred_file)
            label = make_label_scan(layout, CFG, for_prediction=False)
            label.open_scan(scan_file)
            label.open_label(label_file)
            u_label_sem = remap_lut[label.sem_label]
            if limit is not None:
                u_label_sem = u_label_sem[:limit]

            # Prediction files hold RAW dataset class ids, exactly like the
            # ground truth: infer.py saves `to_orig_fn(argmax)` and
            # DROR_infer.py emits raw ids too.  Both therefore go through the
            # same raw -> xentropy LUT, which is what upstream did.
            pred = make_label_scan(layout, CFG, for_prediction=True)
            pred.open_scan(scan_file)
            pred.open_label_raw(pred_file)
            u_pred_sem = remap_lut[pred.sem_label_raw]
            if limit is not None:
                u_pred_sem = u_pred_sem[:limit]

            evaluator.addBatch(u_pred_sem, u_label_sem)
            n_files += 1

    if n_files == 0:
        return None
    m_acc = evaluator.getacc()
    m_jaccard, class_jaccard = evaluator.getIoU()
    return m_acc, m_jaccard, class_jaccard, n_files


def report(metrics, title, class_strings, class_inv_remap, ignore, logdir,
           write=True):
    m_acc, m_jaccard, class_jaccard, n_files = metrics
    header = ('{split} set ({n} scans):\n'
              'Acc avg {m_accuracy:.3f}\n'
              'IoU avg {m_jaccard:.3f}').format(split=title, n=n_files,
                                                m_accuracy=m_acc,
                                                m_jaccard=m_jaccard)
    print(header)
    if write:
        save_to_log(logdir, 'pred.txt', header)
    for i, jacc in enumerate(class_jaccard):
        if i not in ignore:
            line = 'IoU class {i:} [{class_str:}] = {jacc:.3f}'.format(
                i=i, class_str=class_strings[class_inv_remap[i]], jacc=jacc)
            print(line)
            if write:
                save_to_log(logdir, 'pred.txt', line)

    # print for spreadsheet
    print("*" * 80)
    print("below can be copied straight for paper table")
    for i, jacc in enumerate(class_jaccard):
        if i not in ignore:
            sys.stdout.write('{jacc:.3f}'.format(jacc=jacc.item()))
            sys.stdout.write(",")
    sys.stdout.write('{jacc:.3f}'.format(jacc=m_jaccard.item()))
    sys.stdout.write(",")
    sys.stdout.write('{acc:.3f}'.format(acc=m_acc.item()))
    sys.stdout.write('\n')
    sys.stdout.flush()
    return m_acc, m_jaccard


if __name__ == '__main__':
    parser = argparse.ArgumentParser("./evaluate_iou.py")
    parser.add_argument('--dataset', '-d', type=str, required=True,
                        help='Dataset dir. No Default')
    parser.add_argument('--predictions', '-p', type=str, required=None,
                        help='Prediction dir. Same organization as dataset, but predictions in'
                             'each sequence "predictions" directory. No Default.')
    parser.add_argument('--split', '-s', type=str, required=False,
                        choices=["train", "valid", "test"], default=None,
                        help='Split to evaluate on. One of ' + str(splits) + '.')
    parser.add_argument('--data_cfg', '-dc', type=str, required=False,
                        default=_DEFAULT_DATA_CFG,
                        help='Dataset config file. Defaults to %(default)s')
    parser.add_argument('--limit', '-l', type=int, required=False, default=None,
                        help='Limit to the first "--limit" points of each scan.')
    parser.add_argument('--weather', '-w', type=str, required=False, default=None,
                        choices=["snow", "rain", "fog", "clear", "severe"],
                        help='Only evaluate scenes matching this weather bucket '
                             '(nuScenes only; derived from scene.json). '
                             '"severe" = snow|rain|fog.')

    FLAGS, unparsed = parser.parse_known_args()

    if FLAGS.predictions is None:
        FLAGS.predictions = FLAGS.dataset

    print("*" * 80)
    print("INTERFACE:")
    print("Data: ", FLAGS.dataset)
    print("Predictions: ", FLAGS.predictions)
    print("Split: ", FLAGS.split)
    print("Config: ", FLAGS.data_cfg)
    print("Limit: ", FLAGS.limit)
    print("Weather: ", FLAGS.weather)
    print("*" * 80)

    # --split is optional: omitting it evaluates train + valid (see below).
    assert FLAGS.split is None or FLAGS.split in splits, \
        "--split must be one of {} (or omitted)".format(splits)

    try:
        print("Opening data config file %s" % FLAGS.data_cfg)
        DATA = yaml.safe_load(open(FLAGS.data_cfg, 'r'))
    except Exception as e:
        print(e)
        print("Error opening data yaml file.")
        quit()

    # get number of interest classes, and the label mappings
    class_strings = DATA["labels"]
    class_remap = DATA["learning_map"]
    class_inv_remap = DATA["learning_map_inv"]
    class_ignore = DATA["learning_ignore"]
    nr_classes = len(class_inv_remap)

    # make lookup table for mapping
    maxkey = 0
    for key, data in class_remap.items():
        if key > maxkey:
            maxkey = key
    # +100 hack making lut bigger just in case there are unknown labels
    remap_lut = np.zeros((maxkey + 100), dtype=np.int32)
    for key, data in class_remap.items():
        try:
            remap_lut[key] = data
        except IndexError:
            print("Wrong key ", key)

    # create evaluator
    ignore = []
    for cl, ign in class_ignore.items():
        if ign:
            x_cl = int(cl)
            ignore.append(x_cl)
            print("Ignoring xentropy class ", x_cl, " in IoU evaluation")

    device = torch.device("cpu")
    layout = Layout(FLAGS.dataset, DATA)

    # which splits to evaluate
    if FLAGS.split is None:
        split_list = [('train', DATA["split"]["train"]), ('valid', DATA["split"]["valid"])]
    else:
        assert FLAGS.split in DATA["split"], "split {} missing from {}".format(FLAGS.split, FLAGS.data_cfg)
        split_list = [(FLAGS.split, DATA["split"][FLAGS.split])]

    descs = layout.scene_descriptions() if layout.is_nuscenes else {}
    keywords = DATA.get("weather")

    for split_name, scene_list in split_list:
        if not scene_list:
            continue

        # --weather restricts the split to the matching scenes.  This has to
        # happen here (not inside eval_scenes) because the decision needs the
        # scene descriptions, which are a property of the scene, not a point.
        if FLAGS.weather and layout.is_nuscenes:
            if FLAGS.weather == "severe":
                want = ("snow", "rain", "fog")
            else:
                want = (FLAGS.weather,)
            kept = [s for s in scene_list
                    if weather_key(descs.get(str(s), ""), keywords) in want]
            print("Weather filter '{}': {} of {} scenes in split {} match"
                  .format(FLAGS.weather, len(kept), len(scene_list), split_name))
            scene_list = kept
            if not scene_list:
                print("No scenes in split {} match weather '{}' -- nothing to evaluate"
                      .format(split_name, FLAGS.weather))
                continue

        metrics = eval_scenes(scene_list, layout, DATA, remap_lut, ignore, nr_classes,
                              device, split_name, FLAGS.predictions, limit=FLAGS.limit)
        if metrics is None:
            print("No prediction files found for split {} -- nothing to evaluate".format(split_name))
            continue
        report(metrics, split_name, class_strings, class_inv_remap, ignore, FLAGS.predictions)

        # per-weather breakdown (nuScenes only; snow is what we actually care about)
        if layout.is_nuscenes:
            buckets = {}
            for seq in scene_list:
                k = weather_key(descs.get(str(seq), ""), keywords)
                buckets.setdefault(k, []).append(seq)
            severe = [s for k in ('snow', 'rain', 'fog') for s in buckets.get(k, [])]
            if severe:
                buckets['severe'] = severe
            print("*" * 80)
            print("per-weather breakdown for split {}:".format(split_name))
            for k in ("snow", "rain", "fog", "severe", "clear"):
                if k not in buckets or not buckets[k]:
                    continue
                wm = eval_scenes(buckets[k], layout, DATA, remap_lut, ignore, nr_classes,
                                 device, "{}[{}]".format(split_name, k), FLAGS.predictions,
                                 limit=FLAGS.limit, quiet=True)
                if wm is None:
                    continue
                print("--- weather bucket '{}' ({} scenes) ---".format(k, len(buckets[k])))
                report(wm, "{}[{}]".format(split_name, k), class_strings,
                       class_inv_remap, ignore, FLAGS.predictions)
