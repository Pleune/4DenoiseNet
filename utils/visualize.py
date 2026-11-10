#!/usr/bin/env python3

import argparse
import os
import sys
import yaml
import numpy as np

# The training tree's `common` package is the single source of truth for the
# dataset-aware LaserscanScan / DatasetPaths.  utils/laserscan.py used to be a
# stale copy of it, which is why this script could not read nuScenes scans.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TRAIN_ROOT = os.path.join(_REPO_ROOT, "networks", "train")
if _TRAIN_ROOT not in sys.path:
  sys.path.insert(0, _TRAIN_ROOT)

from common.laserscan import LaserScan, SemLaserScan
from common.laserscanvis import LaserScanVis
from common.dataset_paths import Layout, resolve_sensor

if __name__ == '__main__':
  parser = argparse.ArgumentParser("./visualize.py")
  parser.add_argument(
      '--dataset', '-d',
      type=str,
      required=True,
      help='Dataset to visualize. No Default',
  )
  parser.add_argument(
      '--config', '-c',
      type=str,
      required=False,
      default=os.path.join(_REPO_ROOT, "config", "labels",
                           "nuscenes-lidarseg.yaml"),
      help='Dataset config file. Defaults to %(default)s',
  )
  parser.add_argument(
      '--sequence', '-s',
      type=str,
      default="00",
      required=False,
      help='Sequence/scene to visualize (KITTI "00".. or nuScenes "scene-0001"). '
           'Defaults to %(default)s',
  )
  parser.add_argument(
      '--predictions', '-p',
      type=str,
      default=None,
      required=False,
      help='Alternate location for labels, to use predictions folder. '
      'Must point to directory containing the predictions in the proper format '
      ' (see readme)'
      'Defaults to %(default)s',
  )
  parser.add_argument(
      '--ignore_semantics', '-i',
      dest='ignore_semantics',
      default=False,
      action='store_true',
      help='Ignore semantics. Visualizes uncolored pointclouds.'
      'Defaults to %(default)s',
  )
  parser.add_argument(
      '--do_instances', '-di',
      dest='do_instances',
      default=False,
      action='store_true',
      help='Visualize instances too. Defaults to %(default)s',
  )
  parser.add_argument(
      '--offset',
      type=int,
      default=0,
      required=False,
      help='Sequence to start. Defaults to %(default)s',
  )
  parser.add_argument(
      '--ignore_safety',
      dest='ignore_safety',
      default=False,
      action='store_true',
      help='Normally you want the number of labels and ptcls to be the same,'
      ', but if you are not done inferring this is not the case, so this disables'
      ' that safety.'
      'Defaults to %(default)s',
  )
  FLAGS, unparsed = parser.parse_known_args()

  # print summary of what we will do
  print("*" * 80)
  print("INTERFACE:")
  print("Dataset", FLAGS.dataset)
  print("Config", FLAGS.config)
  print("Sequence", FLAGS.sequence)
  print("Predictions", FLAGS.predictions)
  print("ignore_semantics", FLAGS.ignore_semantics)
  print("do_instances", FLAGS.do_instances)
  print("ignore_safety", FLAGS.ignore_safety)
  print("offset", FLAGS.offset)
  print("*" * 80)

  # open config file
  try:
    print("Opening config file %s" % FLAGS.config)
    CFG = yaml.safe_load(open(FLAGS.config, 'r'))
  except Exception as e:
    print(e)
    print("Error opening yaml file.")
    quit()

  layout = Layout(FLAGS.dataset, CFG)
  if not layout.is_nuscenes:
    # fix sequence name (KITTI only: nuScenes scenes are already strings)
    FLAGS.sequence = '{0:02d}'.format(int(FLAGS.sequence))

  # populate the pointclouds (layout-aware: try the configured path first and
  # fall back to KITTI's folder even if a nuScenes-style config was passed)
  scan_names = layout.scan_files(FLAGS.sequence)
  if not scan_names and not layout.is_nuscenes:
    # Legacy snowyKITTI fallback, only when the config was not nuScenes-shaped.
    fallback = os.path.join(FLAGS.dataset, "sequences",
                            FLAGS.sequence, "snow_velodyne")
    if os.path.isdir(fallback):
      scan_names = sorted(os.path.join(dp, f) for dp, dn, fn in os.walk(fallback) for f in fn)
  if not scan_names:
    print("No scans found for sequence/scene %s under %s. Exiting..."
          % (FLAGS.sequence, FLAGS.dataset))
    quit()
  print("Using %d scans for sequence/scene %s" % (len(scan_names), FLAGS.sequence))

  # labels (ground truth, or predictions if requested)
  if not FLAGS.ignore_semantics:
    if FLAGS.predictions is not None:
      label_names = layout.prediction_files(FLAGS.predictions, FLAGS.sequence)
    else:
      label_names = layout.label_files(FLAGS.sequence)
    if len(label_names) == 0:
      print("No labels found for sequence/scene %s. Exiting..." % FLAGS.sequence)
      quit()
    # Predictions are named '<token>.label' for nuScenes; pair them to the
    # scans by token instead of assuming a lexicographic match.
    if FLAGS.predictions is not None:
      by_tok = {layout.token_from_prediction(f): f for f in label_names}
      matched = []
      for s in scan_names:
        t = layout.scan_token(s)
        if t in by_tok:
          matched.append(by_tok[t])
      if len(matched) == len(scan_names):
        label_names = matched
      else:
        print("WARNING: only %d/%d scans have a matching prediction"
              % (len(matched), len(scan_names)))
        label_names = matched or label_names

    print("Using labels from %s" % FLAGS.sequence)

    # check that there are same amount of labels and scans
    if not FLAGS.ignore_safety:
      assert(len(label_names) == len(scan_names))

  # sensor geometry + label encoding come from the data config
  H, W, fov_up, fov_down = resolve_sensor(CFG)
  is_nusc = layout.is_nuscenes
  feat = int(CFG.get("files", {}).get("scan_feature_dim", 4)) if is_nusc else 4
  usech = int(CFG.get("files", {}).get("scan_use_channels", 4)) if is_nusc else 4
  # Ground truth and predictions are NOT in the same file format on nuScenes:
  # GT is the dataset's uint8 '<token>_lidarseg.bin', while every writer in this
  # repo emits int32 '<token>.label' with no instance bits.  Reading a
  # prediction through the GT code path raises on the extension (and would give
  # a 4x length mismatch even if it did not).
  showing_predictions = FLAGS.predictions is not None
  ldt = CFG.get("files", {}).get("label_dtype", "uint8") if is_nusc else np.int32
  linst = bool(CFG.get("files", {}).get("label_has_instance", True)) if is_nusc else True
  lext = CFG.get("files", {}).get("label_ext", ".label") if is_nusc else ".label"
  if showing_predictions:
    ldt, linst, lext = np.int32, False, ".label"

  # create a scan
  if FLAGS.ignore_semantics:
    scan = LaserScan(project=True, H=H, W=W, fov_up=fov_up, fov_down=fov_down,
                     feature_dim=feat, use_channels=usech)  # project to spheric proj
  else:
    color_dict = CFG["color_map"]
    nclasses = len(color_dict)
    scan = SemLaserScan(nclasses, color_dict, project=True, H=H, W=W,
                        fov_up=fov_up, fov_down=fov_down,
                        feature_dim=feat, use_channels=usech,
                        label_dtype=ldt, label_has_instance=linst, label_ext=lext)

  # Prediction files are written in the SAME (raw) index space as the ground
  # truth by both infer.py and DROR_infer.py, so `color_map` (keyed on raw
  # nuScenes ids) colours both alike and no remapping is needed.
  if showing_predictions:
    scan.labels_are_raw = True


  # create a visualizer
  semantics = not FLAGS.ignore_semantics
  instances = FLAGS.do_instances
  if not semantics:
    label_names = None
  vis = LaserScanVis(scan=scan,
                     scan_names=scan_names,
                     label_names=label_names,
                     offset=FLAGS.offset,
                     semantics=semantics, instances=instances and semantics)

  # print instructions
  print("To navigate:")
  print("\tb: back (previous scan)")
  print("\tn: next (next scan)")
  print("\tq: quit (exit program)")

  # run the visualizer
  #writer = imageio.get_writer('~/Desktop/animation.gif')
  vis.run()
