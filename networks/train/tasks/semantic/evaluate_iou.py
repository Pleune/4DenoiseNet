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

# Raw lidarseg id the converter writes for simulated snowfall (there is no
# such id in real nuScenes; raw 32 is unused by the dataset).
SNOW_RAW_ID = 32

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


class SourceBreakdown:
    """Decompose merged-head predictions by GROUND-TRUTH source.

    The trained head has ONE positive slot (xentropy 2 = "noise"), but the
    dataset has TWO kinds of positive: real lidarseg void (raw 0) and
    simulated snowfall (raw 32).  A 3-wide softmax cannot say WHICH kind it
    saw, so the honest questions are per source:

      recall    of the points whose ground truth IS this source, what
                fraction did the model's noise slot recover?
      precision of every point the model CALLED noise, what fraction was
                actually this source?  (The shares across all sources plus the
                false-positive share sum to 1, so a model that screams
                "noise" on real surfaces shows up here immediately.)

    Ground truth comes from the EVALUATION-ONLY detail label space, which
    differs from the training space only in splitting slot 2 into real void
    (raw 0) and simulated snow (raw 32).  Nothing about the trained head
    changes.
    """

    def __init__(self, detail_sources, noise_x, clean_x):
        # detail_sources: {display name: xentropy id in the detail space}
        self.noise_x = int(noise_x)
        self.clean_x = int(clean_x)
        self.sources = {str(k): int(v) for k, v in detail_sources.items()}
        self.stats = {name: {"support": 0, "tp": 0, "fn": 0}
                      for name in self.sources}
        self.n_noise_pred = 0
        self.clean_support = 0
        self.clean_fp = 0

    def add(self, pred_merged, detail_gt):
        pred_noise = (pred_merged == self.noise_x)
        self.n_noise_pred += int(pred_noise.sum())
        for name, sid in self.sources.items():
            pos = (detail_gt == sid)
            n_pos = int(pos.sum())
            n_tp = int((pos & pred_noise).sum())
            self.stats[name]["support"] += n_pos
            self.stats[name]["tp"] += n_tp
            self.stats[name]["fn"] += n_pos - n_tp
        clean = (detail_gt == self.clean_x)
        self.clean_support += int(clean.sum())
        self.clean_fp += int((clean & pred_noise).sum())

    def n_noise(self):
        return self.n_noise_pred

    def rows(self):
        """[{name, support, tp, fn, recall, precision}] in config order."""
        out = []
        for name, c in self.stats.items():
            tp, fn, sup = c["tp"], c["fn"], c["support"]
            out.append({
                "name": name,
                "support": sup,
                "tp": tp,
                "fn": fn,
                "recall": (tp / (tp + fn)) if (tp + fn) else float("nan"),
                "precision": (tp / self.n_noise_pred) if self.n_noise_pred else float("nan"),
            })
        return out

    def clean_fp_rate(self):
        return (self.clean_fp / self.clean_support) if self.clean_support else float("nan")

    def has_support(self):
        return any(c["support"] for c in self.stats.values())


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


def snowfall_paths(layout, snowfall_dir, scene, sample_token):
    """(sidecar, augmented-labels) paths for a keyframe, or None if absent."""
    if not snowfall_dir or not layout.is_nuscenes:
        return None
    from dataset.nuscenes import sidecar as snowfall_sidecar
    sidecar_file, labels_file = snowfall_sidecar.mirror_paths(
        snowfall_dir, scene, sample_token)
    if not (os.path.isfile(sidecar_file) and os.path.isfile(labels_file)):
        return None
    return sidecar_file, labels_file


def load_scan(scan, layout, scan_file, snowfall=None):
    """Fill `scan` with the points of a keyframe (augmented when it has a sidecar).

    Both the ground-truth scan and the prediction scan must see the SAME cloud:
    the prediction for an augmented keyframe has one id per AUGMENTED point, so
    loading the raw file there would mismatch lengths (34720 vs the simulator's
    ~30400) and raise 'Scan and Label don't contain same number of points'.

    The augmented path reads the scan at the FULL stored width
    (``scan_feature_dim``), not ``scan_use_channels``: the sidecar's index was
    built against an array that still carries the ring column.  The plain path
    uses ``open_scan`` so upstream behaviour is untouched.
    """
    if snowfall is None:
        scan.open_scan(scan_file)
        return
    from dataset.nuscenes import sidecar as snowfall_sidecar
    sidecar_file, _labels_file = snowfall
    raw = np.fromfile(scan_file, dtype=np.float32)
    raw = raw.reshape((-1, int(layout.files.get("scan_feature_dim", 5))))
    augmented, _ = snowfall_sidecar.reconstruct(raw, sidecar_file=sidecar_file)
    scan.set_points(np.ascontiguousarray(augmented[:, :3]),
                    np.ascontiguousarray(augmented[:, 3]))


def open_ground_truth(label, layout, scan_file, label_file, snowfall=None):
    """Fill `label` with the ground truth of a keyframe.

    With a snowfall sidecar the ground truth is the AUGMENTED one: the scan is
    reconstructed from the sidecar and the labels come from the augmented
    ``.snow.labels.bin``, so raw 32 (simulated snow) can be scored.  This is the
    whole point of the evaluation mode -- without it the metrics would compare a
    snow-trained prediction against CLEAN lidarseg labels.
    """
    load_scan(label, layout, scan_file, snowfall)
    if snowfall is None:
        label.open_label(label_file)
        return
    _sidecar_file, labels_file = snowfall
    labels = np.fromfile(labels_file, dtype=np.uint8).reshape((-1))
    if labels.shape[0] != label.points.shape[0]:
        raise ValueError(
            "snowfall pair {} is inconsistent: {} augmented points but {} labels"
            .format(os.path.basename(labels_file), label.points.shape[0],
                    labels.shape[0]))
    label.set_label(labels)


def eval_scenes(scene_list, layout, CFG, remap_lut, ignore, nr_classes, device,
                split_name, pred_root, limit=None, quiet=False,
                snowfall_dir=None, detail_lut=None, breakdown=None):
    """Accumulate an iouEval over every (scan, label, prediction) in scene_list.

    Returns (accuracy, mean_iou, class_jaccard, n_files, n_snow, breakdown) or
    None if no files.  `breakdown`, when given, is a SourceBreakdown that is
    fed the DETAIL ground truth so the merged positive class can be split into
    its real-void and synthetic-snow sources.
    """
    evaluator = iouEval(nr_classes, device, ignore)
    evaluator.reset()
    n_files = 0
    n_snow = 0
    for scene in scene_list:
        scan_names = layout.scan_files(scene)
        label_names = layout.label_files(scene)
        tokens = layout.scene_tokens(scene) or []
        pred_by_token = layout.prediction_by_token(pred_root, scene)
        if len(pred_by_token) == 0:
            print("  no predictions found for scene {} -> skipping".format(scene))
            continue
        assert len(label_names) == len(scan_names), \
            "scene {}: {} scans but {} labels".format(scene, len(scan_names), len(label_names))

        # pair scan <-> label <-> prediction by token, never by sorted name:
        # nuScenes keyframes are ordered by timestamp while tokens are random hex.
        triples = []
        for i, (scan_file, label_file) in enumerate(zip(scan_names, label_names)):
            tok = layout.scan_token(scan_file)
            if tok not in pred_by_token:
                continue
            # Pair the snowfall sidecar by SAMPLE TOKEN (the converter's tree is
            # keyed on it), then the prediction by scan stem, as before.
            snowfall = (snowfall_paths(layout, snowfall_dir, scene, tokens[i])
                        if i < len(tokens) else None)
            triples.append((scan_file, label_file, pred_by_token[tok], snowfall))
        if not triples:
            print("  no predictions matched by token for scene {} -> skipping".format(scene))
            continue
        if len(triples) != len(scan_names):
            print("  WARNING scene {}: {} of {} scans have a prediction".format(
                scene, len(triples), len(scan_names)))

        for scan_file, label_file, pred_file, snowfall in triples:
            if not quiet:
                print("evaluating label ", label_file, "with", pred_file)
            label = make_label_scan(layout, CFG, for_prediction=False)
            open_ground_truth(label, layout, scan_file, label_file, snowfall)
            if snowfall is not None:
                n_snow += 1
            u_label_sem = remap_lut[label.sem_label]
            if limit is not None:
                u_label_sem = u_label_sem[:limit]

            # Prediction files hold RAW dataset class ids, exactly like the
            # ground truth: infer.py saves `to_orig_fn(argmax)` and
            # DROR_infer.py emits raw ids too.  Both therefore go through the
            # same raw -> xentropy LUT, which is what upstream did.
            pred = make_label_scan(layout, CFG, for_prediction=True)
            load_scan(pred, layout, scan_file, snowfall)
            try:
                pred.open_label_raw(pred_file)
            except ValueError as error:
                # The most likely cause is a prediction made on an AUGMENTED
                # cloud (the simulator drops points) evaluated without
                # --snowfall-dir, so the raw scan has more points than the
                # prediction.  Say how to fix it: a silent mismatch here would
                # otherwise surface as an unrelated-looking length error.
                hint = ""
                try:
                    n_pred = os.path.getsize(pred_file) // 4
                except OSError:
                    n_pred = None
                if n_pred is not None and n_pred != pred.points.shape[0]:
                    hint = ("\n  {} has {} ids but the scan has {} points."
                            "\n  If these predictions were made on snow-augmented scans,"
                            " pass --snowfall-dir <converter output root> so both sides"
                            " are loaded from the same (augmented) cloud."
                            .format(os.path.basename(pred_file), n_pred,
                                    pred.points.shape[0]))
                raise ValueError(str(error) + hint)
            u_pred_sem = remap_lut[pred.sem_label_raw]
            if limit is not None:
                u_pred_sem = u_pred_sem[:limit]

            evaluator.addBatch(u_pred_sem, u_label_sem)
            if breakdown is not None and detail_lut is not None:
                breakdown.add(u_pred_sem, detail_lut[label.sem_label])
            n_files += 1

    if n_files == 0:
        return None
    m_acc = evaluator.getacc()
    m_jaccard, class_jaccard = evaluator.getIoU()
    return m_acc, m_jaccard, class_jaccard, n_files, n_snow, breakdown


def report(metrics, title, class_strings, class_inv_remap, ignore, logdir,
           write=True, show_breakdown=True):
    m_acc, m_jaccard, class_jaccard, n_files, n_snow, breakdown = metrics
    header = ('{split} set ({n} scans):\n'
              'Acc avg {m_accuracy:.3f}\n'
              'IoU avg {m_jaccard:.3f}').format(split=title, n=n_files,
                                                m_accuracy=m_acc,
                                                m_jaccard=m_jaccard)
    if n_snow:
        header += ('\n({n_snow} of {n} scans evaluated against SYNTHETIC snowfall '
                   'ground truth, raw {raw} = snow)').format(
                       n_snow=n_snow, n=n_files, raw=SNOW_RAW_ID)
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

    # Per-source decomposition of the single trained positive class.  The
    # combined numbers above are the PRIMARY result (they are what the loss
    # optimised); this block exists to answer "is it actually detecting snow,
    # or is it just flagging lidarseg void?" from the same predictions.
    if breakdown is not None and breakdown.has_support() and show_breakdown:
        print("*" * 80)
        print("per-source breakdown for {} (merged head, detail ground truth):"
              .format(title))
        lines = []
        for row in breakdown.rows():
            line = ("  {name:14s} support {sup:9d}  recall {rec:.3f} ({tp}/{tot})"
                    .format(name=row["name"], sup=row["support"], rec=row["recall"],
                            tp=row["tp"], tot=row["tp"] + row["fn"]))
            lines.append(line)
        n_noise = breakdown.n_noise()
        shares = "  noise predictions: {} total".format(n_noise)
        if n_noise:
            shares += " -> " + ", ".join(
                "{} {:.1%}".format(r["name"], r["precision"])
                for r in breakdown.rows())
            clean_share = 1.0 - sum(r["precision"] for r in breakdown.rows())
            shares += ", clean {:.1%}".format(clean_share)
        lines.append(shares)
        lines.append("  clean points: {} support, {} falsely called noise (rate {:.5f})"
                     .format(breakdown.clean_support, breakdown.clean_fp,
                             breakdown.clean_fp_rate()))
        for line in lines:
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
                             '"severe" = rain|fog (nuScenes has no snow scenes).')
    parser.add_argument('--snowfall-dir', '-sd', type=str, required=False,
                        default=None,
                        help='Score against the SYNTHETIC snowfall ground truth '
                             'under this dir (the converter output root). '
                             'Without it the metrics compare against the plain '
                             'lidarseg labels, which contain no snow.')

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
    print("Snowfall dir: ", FLAGS.snowfall_dir)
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

    # EVALUATION-ONLY detail space: identical to the training space except that
    # the single positive slot is split back into real lidarseg void (raw 0) and
    # simulated snowfall (raw 32).  Built by OVERRIDING the training LUT with
    # the config's `learning_map_detail` block, so raw ids the block does not
    # mention keep their training mapping and the block itself stays the single
    # source of truth.  No trained head changes because of this.
    detail_remap = DATA.get("learning_map_detail")
    detail_inv = DATA.get("learning_map_inv_detail")
    detail_ignore = DATA.get("learning_ignore_detail") or {}
    detail_labels = DATA.get("detail_labels") or {}
    detail_breakdown_sources = {}
    detail_clean_x = None
    detail_noise_x = None
    # The breakdown is only meaningful when the training space actually MERGED
    # two raw positives into one slot; with a 4-way config (snow kept separate)
    # the primary report already shows every source, so skip it entirely rather
    # than emit a misleading "per-source" block.
    if (detail_remap and detail_inv
            and len(detail_inv) > len(class_inv_remap)):
        # The slot the model emits for EITHER positive source is the one real
        # lidarseg void maps to in the TRAINING space (raw 0 -> noise).
        detail_noise_x = int(class_remap.get(0, 2))
        for x_cl in detail_inv:
            x_cl = int(x_cl)
            label = str(detail_labels.get(x_cl, "class {}".format(x_cl)))
            if bool(detail_ignore.get(x_cl, False)):
                continue
            if x_cl == 1:
                detail_clean_x = x_cl
            else:
                detail_breakdown_sources[label] = x_cl
    if detail_breakdown_sources:
        print("Per-source breakdown sources:",
              ", ".join("{}<-detail xentropy {}".format(k, v)
                        for k, v in detail_breakdown_sources.items()),
              "(merged head noise slot = xentropy {})".format(detail_noise_x))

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

    # detail LUT = training LUT + the config's explicit splits (raw 0 -> void,
    # raw 32 -> snow).  Its size is driven by whichever map has the larger key.
    detail_lut = None
    if detail_remap:
        dmax = max([maxkey] + [int(k) for k in detail_remap])
        detail_lut = np.zeros((dmax + 100), dtype=np.int32)
        for key in range(len(detail_lut)):
            detail_lut[key] = remap_lut[key] if key < len(remap_lut) else 0
        for key, data in detail_remap.items():
            detail_lut[int(key)] = int(data)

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

        # Per-weather buckets are computed from the FULL split scene list, never
        # the weather-filtered one: otherwise `--weather rain` would silently
        # report the rain set as if it were the whole split.  `"snow"` cannot
        # match anything on real nuScenes -- it has no snow scenes -- it only
        # becomes meaningful once snowfall sidecars are attached, and the
        # filter must run on the whole split either way.
        bucket_scenes = list(scene_list)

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
        if FLAGS.snowfall_dir and not layout.is_nuscenes:
            print("--snowfall-dir only applies to nuScenes; ignoring it for {}"
                  .format(DATA.get("name")))
        breakdown = (SourceBreakdown(detail_breakdown_sources, detail_noise_x,
                                     detail_clean_x)
                     if detail_lut is not None and detail_noise_x is not None else None)
        metrics = eval_scenes(scene_list, layout, DATA, remap_lut, ignore, nr_classes,
                              device, split_name, FLAGS.predictions, limit=FLAGS.limit,
                              snowfall_dir=FLAGS.snowfall_dir, detail_lut=detail_lut,
                              breakdown=breakdown)
        if metrics is None:
            print("No prediction files found for split {} -- nothing to evaluate".format(split_name))
            continue
        report(metrics, split_name, class_strings, class_inv_remap, ignore, FLAGS.predictions)

        # per-weather breakdown (nuScenes only; snow is what we actually care about)
        if layout.is_nuscenes:
            buckets = {}
            for seq in bucket_scenes:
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
                wbreakdown = (SourceBreakdown(detail_breakdown_sources, detail_noise_x,
                                              detail_clean_x)
                              if detail_lut is not None and detail_noise_x is not None else None)
                wm = eval_scenes(buckets[k], layout, DATA, remap_lut, ignore, nr_classes,
                                 device, "{}[{}]".format(split_name, k), FLAGS.predictions,
                                 limit=FLAGS.limit, quiet=True,
                                 snowfall_dir=FLAGS.snowfall_dir, detail_lut=detail_lut,
                                 breakdown=wbreakdown)
                if wm is None:
                    continue
                print("--- weather bucket '{}' ({} scenes) ---".format(k, len(buckets[k])))
                report(wm, "{}[{}]".format(split_name, k), class_strings,
                       class_inv_remap, ignore, FLAGS.predictions,
                       show_breakdown=(k == "rain" or k == "snow"))
