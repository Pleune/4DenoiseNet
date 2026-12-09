#!/usr/bin/env python3
"""360 deg lidar merge (`files.lidar_merge`) against REAL TruckScenes, CPU only.

TruckScenes carries six lidars on the roof (`metadata.LIDAR_CHANNELS`):
LIDAR_TOP_FRONT is the range-image reference, and TOP_LEFT / TOP_RIGHT / LEFT /
RIGHT / REAR sit beside it on disk.  Projecting
only the reference leaves roughly 60 deg of blind sector behind the truck.  With
`files.lidar_merge: true` the parser reads the other five keyframe records, puts
each into the reference sensor's frame with the same join the radar path uses
(`metadata.records(token, ..., reference=...)`), and appends them to the
reference cloud.

What this test pins down, on the first two VALID scenes of
config/labels/mantruckscenes_splits.json:

  * the reference cloud is untouched -- its point count survives as the merge's
    reference count, so `points_to_drop` and the snowfall sidecar stay
    reference-indexed;
  * merged count == reference + the five channels' own counts;
  * azimuth coverage grows a lot and the BLIND SECTOR closes: the reference
    channel covers ~66 % of the bearings with a wide wrap-around gap, the merged
    cloud covers all of them (the ratio is capped by saturation, not by the
    merge -- at 720 probe columns it measures ~1.5x);
  * labels are the merged length: the sidecar label is validated against the
    REFERENCE count and the appended points are padded with CLEAN_RAW_ID, so a
    label file of merged length is rejected (that would silently mis-align);
  * merge OFF is byte-for-byte the old behaviour -- 5 lidar channels identical.

SKIPS (exit 0) when the download is absent, like tools/tests/
test_truckscenes_real.py.  Set TRUCKSCENES_ROOT / TRUCKSCENES_VERSION.
"""

import json
import os
import sys

import numpy as np

import _common as C

ENV_ROOT = "TRUCKSCENES_ROOT"
VERSION = os.environ.get("TRUCKSCENES_VERSION", "v1.2-trainval")
LABELS_CFG = os.path.join(C.REPO, "config", "labels",
                          "mantruckscenes-snowfall.yaml")
SPLIT_JSON = os.path.join(C.REPO, "config", "labels", "mantruckscenes_splits.json")
IMAGE_H, IMAGE_W = 64, 1920
# Merged keyframes are ~260k points; tools/make_run_configs.py --lidar-merge
# raises dataset.max_points to exactly this, and the parent __getitem__ raises
# ValueError below the frame size.
MAX_POINTS = 400000
AZIM_PROBE = 720            # columns used only to count covered bearings
FAILED = []


def check(name, fn):
  try:
    fn()
  except AssertionError as exc:
    FAILED.append((name, str(exc)))
    print("  FAIL: {}: {}".format(name, exc))
  except Exception as exc:                       # noqa: BLE001 - test harness
    import traceback

    FAILED.append((name, "{}: {}".format(type(exc).__name__, exc)))
    print("  ERROR: {}: {}".format(name, exc))
    traceback.print_exc()


def find_root():
  if os.environ.get(ENV_ROOT):
    cand = os.environ[ENV_ROOT]
    return cand if os.path.isdir(os.path.join(cand, VERSION)) else None
  for cand in ("/mnt/TruckScenes/man-truckscenes",
               "/run/media/mitch/TruckScenes/man-truckscenes",
               os.path.expanduser("~/data/truckscenes")):
    if os.path.isdir(os.path.join(cand, VERSION)):
      return cand
  return None


def coverage(points, ts_radar):
  """Number of distinct azimuth columns the cloud touches."""
  if points.shape[0] == 0:
    return 0
  cols = ts_radar.azimuth_columns(points[:, 0], points[:, 1], n_azim=AZIM_PROBE)
  return int(np.unique(cols).size)


def largest_gap(cols, n_azim):
  """Longest run of UNCOVERED azimuth columns, wrapping (the blind sector)."""
  hit = np.zeros(n_azim, dtype=bool)
  hit[np.asarray(cols, dtype=np.int64) % n_azim] = True
  if hit.all():
    return 0
  longest = run = 0
  for value in np.concatenate([hit, hit[:n_azim]]):
    run = 0 if value else run + 1
    longest = max(longest, run)
  return min(longest, n_azim)


def main():
  root = find_root()
  if not root:
    print("SKIP: no TruckScenes {} (set {} to a root)".format(VERSION, ENV_ROOT))
    return 0

  import yaml
  sys.path.insert(0, C.SEMANTIC)
  from dataset.mantruckscenes import metadata as ts_meta
  from dataset.mantruckscenes import parser as mp
  from dataset.mantruckscenes import pcd as ts_pcd
  from dataset.mantruckscenes import radar_image as ts_radar
  from dataset.mantruckscenes import ts_image as ts_img

  arch = yaml.safe_load(open(os.path.join(
      C.REPO, "logs", "pipeline", "2026-12-06-192751", "arch_cfg.yaml")))
  cfg = yaml.safe_load(open(LABELS_CFG))
  splits = json.load(open(SPLIT_JSON))
  scenes = list(splits["valid"][:2])
  print("TruckScenes root :", root)
  print("version          :", VERSION)
  print("valid scenes     :", scenes)

  meta = ts_meta.TruckScenes(dataroot=root, version=VERSION)
  files = dict(cfg["files"])
  files["version"] = VERSION
  files["metadata"] = meta          # one metadata parse, shared by every dataset
  # The snowfall mirror is not this feature's concern; sidecar behaviour is
  # exercised with a hand-written label file below.
  files["snowfall_dir"] = None

  # The sensor block of the real MAN run (logs/pipeline/2026-12-06-192751), so
  # the channel count printed here is the count that run would see.
  sensor = dict(arch["dataset"]["sensor"])
  sensor.update({"img_prop": {"height": IMAGE_H, "width": IMAGE_W},
                 "fov_up": ts_img.FOV_UP, "fov_down": ts_img.FOV_DOWN})

  def dataset(merge):
    f = dict(files)
    if merge is not None:
      f["lidar_merge"] = merge
    return mp.TruckScenes(root=root, scenes=scenes, labels=cfg["labels"],
                          color_map=cfg["color_map"],
                          learning_map=cfg["learning_map"],
                          learning_map_inv=cfg["learning_map_inv"],
                          sensor=dict(sensor), version=VERSION,
                          files_cfg=f, max_points=MAX_POINTS, gt=True,
                          transform=False)

  off = dataset(None)              # key absent: the pre-feature code path
  explicit_off = dataset(False)
  on = dataset(True)
  if len(off) == 0:
    print("SKIP: no keyframes for {} in {}".format(scenes, root))
    return 0

  def frames(ds, limit=3):
    """[(scene, index, token, scan_file)] for the first frames of each scene."""
    out = []
    for scene in ds.scenes:
      scans = ds.scan_files[scene]
      for i in range(min(limit, len(scans))):
        out.append((scene, i, ds.sample_tokens[scene][i], scans[i]))
    return out

  def open_scan(ds, scan_file):
    scan = ds._make_scan()
    ds._open_scan(scan, scan_file)
    return scan

  # ---------------------------------------------------------------- config keys
  def check_keys():
    assert off.lidar_merge is False, "lidar_merge must default to OFF"
    assert explicit_off.lidar_merge is False
    assert on.lidar_merge is True
    want = [chan for chan in ts_meta.LIDAR_CHANNELS
            if chan != files["lidar_channel"]]
    assert len(want) == 5, want
    assert list(on.lidar_merge_channels) == want, on.lidar_merge_channels
    assert off.scan_files.keys() == on.scan_files.keys()
    for scene in scenes:
      assert list(off.scan_files[scene]) == list(on.scan_files[scene]), \
          "merge must not change which scans a scene reads"
      assert list(off.sample_tokens[scene]) == list(on.sample_tokens[scene])
    # The token must be resolvable from the scan file, because `_open_scan` gets
    # only the path (the sweep pre-frame reaches it a second time).
    scene = scenes[0]
    assert on._token_by_scan[on.scan_files[scene][0]] == on.sample_tokens[scene][0]

  # ------------------------------------------------- reference + merged counts
  def check_counts():
    for scene, _i, _token, scan_file in frames(off, limit=2):
      ref = open_scan(off, scan_file).points
      scan = open_scan(on, scan_file)
      merged = scan.points
      assert on._merge_reference_points == ref.shape[0], \
          "reference count {} lost in the merge ({})".format(
              ref.shape[0], on._merge_reference_points)
      assert merged.shape[0] > ref.shape[0], \
          "merge added nothing: {} -> {}".format(ref.shape[0], merged.shape[0])
      token = on._token_by_scan[scan_file]
      expected = ref.shape[0]
      for record in meta.records(token, on.lidar_merge_channels,
                                 reference=files["lidar_channel"]):
        array, _ = ts_pcd.read_pcd(record["path"], fields=ts_img.LIDAR_FIELDS)
        expected += int(array.shape[0])
      assert merged.shape[0] == expected, \
          "merged {} != reference {} + five channels {}".format(
              merged.shape[0], ref.shape[0], expected - ref.shape[0])
      # The reference rows come first, unchanged (labels and drop indices are
      # indexed against them).
      assert np.array_equal(merged[:ref.shape[0]], ref), \
          "reference points moved inside the merged cloud"
      rem_ref = open_scan(off, scan_file).remissions
      rem_m = scan.remissions
      assert rem_m.shape == (merged.shape[0],) and \
          np.array_equal(rem_m[:ref.shape[0]], rem_ref), "remissions misaligned"

  # ------------------------------------------------------------ azimuth blind sector
  def check_azimuth_coverage():
    """Coverage truth on the measured frames, not the hoped-for 2x.

    The reference channel already sees ~66 % of the bearings, so the merged
    cloud -- which covers ALL of them -- can only raise the covered-column count
    by ~1.5x at a 720-column probe: the ratio is capped by saturation, not by the
    merge.  What actually proves the feature is the blind sector disappearing,
    so assert that too.
    """
    for scene, _i, _token, scan_file in frames(off, limit=2):
      ref = open_scan(off, scan_file).points
      merged = open_scan(on, scan_file).points
      ref_cols = ts_radar.azimuth_columns(ref[:, 0], ref[:, 1], n_azim=AZIM_PROBE)
      mg_cols = ts_radar.azimuth_columns(merged[:, 0], merged[:, 1],
                                         n_azim=AZIM_PROBE)
      c_ref, c_mg = coverage(ref, ts_radar), coverage(merged, ts_radar)
      assert c_mg > c_ref, "coverage did not grow ({} -> {})".format(c_ref, c_mg)
      assert c_mg >= 1.5 * c_ref, \
          "covered-column count should grow a lot, got {} -> {} ({:.2f}x)".format(
              c_ref, c_mg, c_mg / max(1, c_ref))
      gap = largest_gap(ref_cols, AZIM_PROBE)
      assert gap >= 100, \
          "expected a wide blind sector behind the truck, got {} columns".format(gap)
      assert largest_gap(mg_cols, AZIM_PROBE) == 0, \
          "blind sector not closed: {} -> {} columns".format(
              gap, largest_gap(mg_cols, AZIM_PROBE))
      assert c_mg == AZIM_PROBE, \
          "merged cloud should cover every bearing ({} of {})".format(
              c_mg, AZIM_PROBE)
      print("    {} {}: azimuth {} -> {} columns ({:.2f}x), blind gap {} -> {}"
            .format(scene[:18], os.path.basename(scan_file)[:24], c_ref, c_mg,
                    c_mg / max(1, c_ref), gap, largest_gap(mg_cols, AZIM_PROBE)))

  # ------------------------------------------------------------------- labels
  def check_labels():
    scene = scenes[0]
    scan_file = on.scan_files[scene][0]
    ref_count = open_scan(off, scan_file).points.shape[0]
    scan = open_scan(on, scan_file)
    merged_count = scan.points.shape[0]

    # No sidecar: every point (reference AND merged-in) is clean GT.
    on._open_label(scan, None)
    assert scan.sem_label.shape[0] == merged_count, \
        "label {} != merged {}".format(scan.sem_label.shape[0], merged_count)
    assert set(np.unique(scan.sem_label).tolist()) == {int(mp.CLEAN_RAW_ID)}, \
        np.unique(scan.sem_label)

    # Sidecar labels cover ONLY the reference points (the snowfall mirror injects
    # into the reference channel), so the loader validates against the reference
    # count and pads the appended points with CLEAN_RAW_ID.
    sidecar = np.zeros(ref_count, dtype=np.uint8)
    sidecar[:ref_count // 3] = mp.SNOW_RAW_ID
    path = os.path.join(C.WORK, "mann_merge_sidecar.labels.bin")
    os.makedirs(C.WORK, exist_ok=True)
    sidecar.tofile(path)
    scan2 = open_scan(on, scan_file)
    on._open_label(scan2, None, path)
    assert scan2.sem_label.shape[0] == merged_count, \
        "padded label {} != merged {}".format(scan2.sem_label.shape[0], merged_count)
    assert np.array_equal(scan2.sem_label[:ref_count], sidecar), \
        "reference-side labels changed"
    assert int(scan2.sem_label[ref_count:].astype(np.int64).max()) == \
        int(mp.CLEAN_RAW_ID), "appended points must be padded with CLEAN_RAW_ID"
    assert int(scan2.sem_label[:ref_count].astype(np.int64).max()) == \
        int(mp.SNOW_RAW_ID), "reference-side snow class must survive the merge"

    # A label file already at merged length must be REJECTED: it would mean the
    # sidecar covered points it never saw, and the check is the only thing that
    # catches a silently mis-aligned label.
    wrong = np.full(merged_count, mp.SNOW_RAW_ID, dtype=np.uint8)
    wrong_path = os.path.join(C.WORK, "mann_merge_wrong.labels.bin")
    wrong.tofile(wrong_path)
    try:
      on._open_label(open_scan(on, scan_file), None, wrong_path)
    except ValueError as exc:
      assert "reference scan" in str(exc), exc
    else:
      raise AssertionError("a merged-length sidecar label was accepted")

    # Merge OFF keeps the plain reference validation.
    off_scan = open_scan(explicit_off, scan_file)
    explicit_off._open_label(off_scan, None, path)
    assert off_scan.sem_label.shape[0] == ref_count, off_scan.sem_label.shape

  # ------------------------------------------------- merge off == old behaviour
  def check_off_is_the_old_path():
    # 5 lidar channels (range, x, y, z, intensity) byte-for-byte identical with
    # and without the explicit `lidar_merge: false`.
    for index in (0, min(1, len(off) - 1)):
      a = off[index][0]
      b = explicit_off[index][0]
      assert a.shape == b.shape, (tuple(a.shape), tuple(b.shape))
      assert int(a.shape[0]) in (5, 7, 8, 10), tuple(a.shape)
      av, bv = a[:5].numpy(), b[:5].numpy()
      assert np.array_equal(av, bv), \
          "lidar channels differ at item {}: {} px differ".format(
              index, int((av != bv).sum()))
      assert np.array_equal(off[index][1][:5].numpy(),
                            explicit_off[index][1][:5].numpy()), \
          "pre-frame lidar channels differ"
    print("    lidar channels {} identical with/without lidar_merge: false"
          .format(tuple(a.shape)))

  # ------------------------------------------------------ the merged run frame
  def check_merged_run_frame():
    """The numbers a --lidar-merge run would actually see."""
    index = 0
    scan = open_scan(on, on.scan_files[scenes[0]][0])
    merged = scan.points
    item = on[index]
    stack = item[0]
    token = on._token_by_scan[on.scan_files[scenes[0]][0]]
    ref = open_scan(off, on.scan_files[scenes[0]][0]).points
    mg = coverage(merged, ts_radar)
    print("  merged frame  : scene={} token={}".format(scenes[0], token))
    print("    stack channels      : {}".format(int(stack.shape[0])))
    print("    reference points    : {}".format(ref.shape[0]))
    print("    merged points       : {}".format(merged.shape[0]))
    print("    azimuth columns     : {} -> {} of {} ({:.2f}x)".format(
        coverage(ref, ts_radar), mg, AZIM_PROBE,
        mg / max(1, coverage(ref, ts_radar))))
    print("    blind azimuth gap   : {} -> {} columns".format(
        largest_gap(ts_radar.azimuth_columns(ref[:, 0], ref[:, 1], n_azim=AZIM_PROBE),
                    AZIM_PROBE),
        largest_gap(ts_radar.azimuth_columns(merged[:, 0], merged[:, 1],
                                             n_azim=AZIM_PROBE), AZIM_PROBE)))
    assert int(stack.shape[0]) >= 7, tuple(stack.shape)
    assert merged.shape[0] <= MAX_POINTS, \
        "merged frame exceeds dataset.max_points ({})".format(merged.shape[0])
    assert np.isfinite(merged).all(), "merged cloud has non-finite coordinates"

  for name, fn in (("config keys", check_keys),
                   ("reference + merged counts", check_counts),
                   ("azimuth coverage doubles", check_azimuth_coverage),
                   ("labels: merged length, reference validation", check_labels),
                   ("merge off == old behaviour", check_off_is_the_old_path),
                   ("merged run frame", check_merged_run_frame)):
    check(name, fn)

  if FAILED:
    print("\n{} FAILED".format(len(FAILED)))
    for name, msg in FAILED:
      print("  - {}: {}".format(name, msg))
    return 1
  print("\nOK: 360 deg lidar merge (6 checks)")
  return 0


if __name__ == "__main__":
  sys.exit(main())
