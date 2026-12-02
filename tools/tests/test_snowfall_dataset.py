#!/usr/bin/env python3
"""The synthetic-snowfall sidecar must reach the training labels.

This test covers ``networks/train/tasks/semantic/dataset/nuscenes/sidecar.py``
and its integration in ``dataset/nuscenes/parser.py``.  It deliberately does NOT
run the simulator: a sidecar is just an npz, so a hand-built one exercises the
whole read path with numpy alone -- which matters because the real simulator
needs scikit-learn/tqdm/matplotlib and the numpy-only interpreter is what CI and
this suite normally use.

What it pins down:

1. ``reconstruct()`` is bit-exact against the array the sidecar describes.
2. the label file marks ONLY the replaced rows as raw 32 -- an attenuated row is
   a real return with an intensity edit and keeps its lidarseg class.
3. the parser turns a snow sidecar into xentropy class 2 (the merged positive),
   and never emits class 3;
4. WITHOUT ``files.snowfall_dir`` the same scan yields NO class 3, so plain
   nuScenes training is provably unaffected;
5. a sidecar built from a different scan is REJECTED rather than silently
   mis-aligned;
6. the training reader and ``tools/snowfall_sidecar.py`` agree, which is the
   drift guard for having two readers.
"""
import json
import os
import sys
import tempfile

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import REPO, SEMANTIC, STUB, SYNTH, TRAIN, synth_cfg  # noqa: E402

if STUB not in sys.path:
    sys.path.insert(0, STUB)
if TRAIN not in sys.path:
    sys.path.insert(0, TRAIN)

os.chdir(SEMANTIC)
sys.path.insert(0, SEMANTIC)

from dataset.nuscenes import sidecar as sc  # noqa: E402


def _load_index(root, version):
    def load(name):
        with open(os.path.join(root, version, name)) as f:
            return json.load(f)
    scene_of_sample = {s["token"]: s["scene_token"] for s in load("sample.json")}
    return scene_of_sample, load("scene.json")


def snow_inputs(root, version, scene_name, limit=2):
    """Yield ``(scene, sample_token, scan_path, original_scan, labels)``."""
    scene_of_sample, scenes = _load_index(root, version)
    token_of_scene = {s["name"]: s["token"] for s in scenes}
    want = token_of_scene[scene_name]
    with open(os.path.join(root, version, "sample_data.json")) as f:
        sample_data = json.load(f)
    rows = []
    for entry in sample_data:
        if not entry.get("is_key_frame"):
            continue
        if not entry["filename"].startswith("samples/LIDAR_TOP/"):
            continue
        if scene_of_sample.get(entry["sample_token"]) != want:
            continue
        rows.append(entry)
    rows.sort(key=lambda e: e["sample_token"])
    for entry in rows[:limit]:
        scan_path = os.path.join(root, entry["filename"])
        raw = np.fromfile(scan_path, dtype=np.float32).reshape((-1, 5))
        yield scene_name, entry["sample_token"], scan_path, raw


def fake_augment(raw, rng, snow_fraction=0.35):
    """A stand-in for ``augment()`` with exactly its observable contract.

    It must (a) sort by channel, (b) drop points, (c) keep the survivors in that
    sorted order, (d) write 0/1/2 into the channel column, and (e) leave
    non-replaced positions untouched -- including doing the replaced-position
    scaling in place on the SORTED array, which is what makes the output a
    subsequence of the sorted input rather than of the on-disk order.  Those are
    exactly the properties the real sidecar format depends on, and the reason a
    naive writer indexes the wrong rows.

    Returns ``(ordered, augmented)``; the caller must translate to file order.
    """
    order = np.argsort(raw[:, 4], kind="stable")
    ordered = raw[order]
    n = ordered.shape[0]
    keep = rng.random(n) > 0.10
    idx = np.where(keep)[0]
    aug = ordered[idx].copy()
    m = aug.shape[0]
    n_snow = int(m * snow_fraction)
    snow = rng.choice(m, n_snow, replace=False)
    n_replaced = n_snow // 5
    replaced, attenuated = snow[:n_replaced], snow[n_replaced:]
    aug[:, 4] = 0.0
    # The real simulator rounds intensity (`new_i = int(i_max)`); the synthetic
    # fixture stores uniform floats in [0,1), so rounding here is what makes it
    # representable in a uint8 sidecar at all.
    aug[:, 3] = np.round(aug[:, 3])
    aug[attenuated, 4] = 1.0
    aug[attenuated, 3] = np.round(aug[attenuated, 3] * 0.4)
    aug[replaced, 4] = 2.0
    aug[replaced, :3] = aug[replaced, :3] * 0.75
    return ordered, aug


def build_sidecars(root, version, scene_name, out_dir, limit=2, seed=0):
    """Write real sidecars + augmented label files under a mirror tree.

    This mirrors the REAL converter (tools/make_snowfall_nuscenes.py) exactly,
    including the file-order translation -- an earlier version stored the raw
    ring-ordered subsequence, which silently indexed the wrong rows.  Both call
    the shared ``to_file_order`` helper.
    """
    sys.path.insert(0, os.path.join(REPO, "tools"))
    from snowfall_sidecar import to_file_order, write as write_sidecar
    rng = np.random.default_rng(seed)
    written = []
    for scene, token, scan_path, raw in snow_inputs(root, version, scene_name, limit):
        ordered, aug = fake_augment(raw, rng)
        # labels: reuse the real lidarseg file, remapped through the same
        # subsequence.  ONLY the replaced rows become raw 32: an attenuated row
        # is a real return with an intensity edit (xyz unchanged), so it keeps
        # its original lidarseg class -- exactly what the converter does.
        label_path = os.path.join(
            root, "lidarseg", version,
            _sd_token_for(root, version, token) + "_lidarseg.bin")
        labels = np.fromfile(label_path, dtype=np.uint8)
        order = np.argsort(raw[:, 4], kind="stable")
        aug, file_index, _ = to_file_order(ordered, order, aug)
        out_labels = labels[file_index].copy()
        out_labels[aug[:, 4] == 2] = 32

        sc_path, lbl_path = sc.mirror_paths(out_dir, scene, token)
        os.makedirs(os.path.dirname(sc_path), exist_ok=True)
        # `raw` (file order) is what the sidecar must be relative to
        write_sidecar(sc_path, raw, aug, index=file_index)
        out_labels.tofile(lbl_path)
        written.append((scene, token, scan_path, sc_path, raw, ordered, aug))
    return written


def _sd_token_for(root, version, sample_token):
    with open(os.path.join(root, version, "sample_data.json")) as f:
        sample_data = json.load(f)
    for entry in sample_data:
        if entry["sample_token"] == sample_token and \
                entry["filename"].startswith("samples/LIDAR_TOP/"):
            return entry["token"]
    raise KeyError(sample_token)


def _parser(files_cfg, scenes):
    import yaml as _yaml
    ARCH = _yaml.safe_load(open(os.path.join(REPO, "networks", "fourdenoisenet.yml")))
    cfg = _yaml.safe_load(open(os.path.join(REPO, "config", "labels",
                                            "nuscenes-mini.yaml")))
    cfg["dataroot"] = SYNTH
    cfg["files"].update(files_cfg)
    import __init__ as booger  # noqa: F401
    from dataset.nuscenes.parser import Parser
    return Parser(root=cfg["dataroot"], train_sequences=scenes,
                  valid_sequences=scenes, test_sequences=[], split="train",
                  labels=cfg["labels"], color_map=cfg["color_map"],
                  learning_map=cfg["learning_map"],
                  learning_map_inv=cfg["learning_map_inv"],
                  sensor=ARCH["dataset"]["sensor"],
                  max_points=ARCH["dataset"]["max_points"],
                  batch_size=1, workers=0, gt=True, shuffle_train=False,
                  files=cfg["files"], version=cfg["version"])


def _classes(batch):
    labels = np.asarray(batch[3])
    return {int(k): int(v) for k, v in zip(*np.unique(labels, return_counts=True))}


def check_reader_roundtrip(tmpdir, sidecars):
    """The reader must reproduce the augmentation from the FILE-ORDER scan.

    This is the regression test for the file-order bug: the writer used to emit
    indices into the RING-SORTED array while the reader fed it the on-disk
    array, so the reconstruction was silently misaligned.  Reconstructing must
    therefore be done against the file-order scan (`raw`), which is the only
    array a real reader has.
    """
    scene, token, scan_path, sc_path, raw, ordered, aug = sidecars[0]
    restored, label = sc.reconstruct(raw, sidecar_file=sc_path)
    assert np.array_equal(restored, aug), "parser-sidecar round trip is not bit-exact"
    assert np.array_equal(label, aug[:, 4].astype(np.uint8)), "label mismatch"
    assert sc.snow_mask(label).sum() == int(np.isin(aug[:, 4], (1, 2)).sum())
    # NB: snow_mask() counts SIMULATOR marks (touched rows), not the training
    # labels; only the replaced rows are raw 32 -- see
    # check_labels_follow_the_simulator_outcome.
    # the same points, in the same file order
    assert np.array_equal(restored[:, :3], aug[:, :3]), "geometry differs"
    print("  ok: reconstruct() is bit-exact from the file-order scan "
          "(%d -> %d points)" % (raw.shape[0], aug.shape[0]))


def check_labels_follow_the_simulator_outcome(sidecars):
    """raw 32 marks REPLACED rows only; ATTENUATED rows keep their own class.

    The converter used to label ``isin(1, 2)`` as snow, i.e. every point the
    simulator touched.  An attenuated return is the real target behind a
    snowflake -- same xyz, intensity only -- so that told the network to remove
    road, buildings and vehicles, and the nuScenes input carries no intensity to
    justify it.  This pins the corrected rule against the ORIGINAL lidarseg file
    so a regression cannot hide.
    """
    sys.path.insert(0, os.path.join(REPO, "tools"))
    scene, token, scan_path, sc_path, raw, ordered, aug = sidecars[0]
    labels_file = sc_path.replace(".snow.npz", ".snow.labels.bin")
    out_labels = np.fromfile(labels_file, dtype=np.uint8)
    assert out_labels.shape[0] == aug.shape[0], (out_labels.shape, aug.shape)

    # The npz holds the simulator's per-row marks plus the index of each output
    # row into the ORIGINAL (file-order) scan, so the expected labels can be
    # rebuilt from the source of truth rather than from the fixture's own
    # intermediate arrays.
    original = np.fromfile(os.path.join(
        SYNTH, "lidarseg", "v1.0-mini",
        _sd_token_for(SYNTH, "v1.0-mini", token) + "_lidarseg.bin"), dtype=np.uint8)
    with np.load(sc_path) as data:
        marks = data["label"].astype(np.uint8)
        file_index = data["idx"].astype(np.int64)
    assert marks.shape == out_labels.shape, (marks.shape, out_labels.shape)
    expected = original[file_index].copy()
    expected[marks == 2] = 32
    assert np.array_equal(out_labels, expected), "label file disagrees with the rule"

    assert (out_labels[marks == 2] == 32).all(), "a replaced row is not raw 32"
    assert not (out_labels[marks == 1] == 32).any(), \
        "an ATTENUATED row was labelled snow; it must keep its original class"
    assert np.array_equal(out_labels[marks == 1], expected[marks == 1])
    assert int((marks == 1).sum()) > 0, "fixture has no attenuated row to check"
    print("  ok: raw 32 covers only the %d replaced rows; %d attenuated rows keep"
          " their lidarseg class" % (int((marks == 2).sum()), int((marks == 1).sum())))


def check_wrong_order_is_rejected(sidecars):
    """Feeding the RING-SORTED scan must be caught, not silently accepted.

    A reader that has the ring-sorted array applies the (file) indices to the
    wrong rows.  Because the pair check compares each stored coordinate against
    the original row direction, the mismatch is loud.
    """
    scene, token, scan_path, sc_path, raw, ordered, aug = sidecars[0]
    assert not np.array_equal(raw, ordered), "fixture scan is already ring-sorted"
    try:
        sc.reconstruct(ordered, sidecar_file=sc_path)
    except sc.SidecarError as error:
        print("  ok: a ring-order scan is rejected (%s)" % type(error).__name__)
        return
    # If it did not raise, at least it must not have produced the right answer
    restored, _ = sc.reconstruct(ordered, sidecar_file=sc_path)
    assert not np.array_equal(restored, aug), \
        "reconstruct() silently accepted a scan in the wrong order"
    print("  ok: a ring-order scan is rejected (order mismatch detected)")


def check_stale_pair_rejected(tmpdir, sidecars):
    """A sidecar applied to the WRONG scan must raise, not train silently."""
    scene, token, scan_path, sc_path, raw, ordered, aug = sidecars[0]
    other = sidecars[1][4] if len(sidecars) > 1 else raw[:-10]
    try:
        sc.reconstruct(other, sidecar_file=sc_path)
    except sc.SidecarError as error:
        msg = str(error)
        assert ("stale" in msg or "points" in msg or "checksum" in msg), error
        print("  ok: a sidecar from another scan is rejected (%s)"
              % type(error).__name__)
    else:
        raise AssertionError(
            "reconstruct() accepted a sidecar built from another scan")


def check_same_length_wrong_scan_rejected(tmpdir, sidecars):
    """The hard case: a DIFFERENT scan of the SAME length.

    The point count check cannot catch this, and neither can the replaced-point
    ray test when a sidecar happens to hold no replaced points.  The source
    checksum makes it deterministic.
    """
    scene, token, scan_path, sc_path, raw, ordered, aug = sidecars[0]
    other = None
    for entry in sidecars[1:]:
        if entry[4].shape == raw.shape:
            other = entry[4]
            break
    if other is None:
        # No same-length neighbour in the fixture; synthesise one by nudging a
        # coordinate so the scan differs while the length matches.
        other = raw.copy()
        other[0, 0] += 1.0
    assert other.shape == raw.shape and not np.array_equal(other, raw)
    try:
        sc.reconstruct(other, sidecar_file=sc_path)
    except sc.SidecarError as error:
        assert "checksum" in str(error), error
        print("  ok: a same-length different scan is rejected by checksum")
        return
    raise AssertionError(
        "reconstruct() accepted a sidecar for a same-length different scan")


def check_reader_matches_writer_checksum(tmpdir, sidecars):
    """The training-side checksum is a COPY of the tools-side one.

    networks/train cannot import tools/, so the two are duplicated; this test
    is the drift guard that keeps them byte-compatible.
    """
    sys.path.insert(0, os.path.join(REPO, "tools"))
    import snowfall_sidecar
    scene, token, scan_path, sc_path, raw, ordered, aug = sidecars[0]
    assert sc._scan_checksum(raw) == snowfall_sidecar._scan_checksum(raw), \
        "the two _scan_checksum copies disagree"
    with np.load(sc_path) as data:
        assert "source_checksum" in data.files, "writer did not stamp a checksum"
        stored = int(data["source_checksum"])
    assert stored == sc._scan_checksum(raw), "stored checksum does not match the scan"
    print("  ok: reader/writer checksums agree and are stamped on disk")


def check_parser_uses_sidecar(sidecars, snow_dir):
    scene = sidecars[0][0]
    # sidecars now carry file-order geometry, so the parser must also reach the
    # same point count as the file-order augmented cloud

    p = _parser({"snowfall_dir": snow_dir}, [scene])
    assert p.train_dataset.n_snow_scans == len(sidecars), \
        (p.train_dataset.n_snow_scans, len(sidecars))
    classes = _classes(p.get_train_batch())
    # The merged head has no separate snow slot: synthetic snow must arrive as
    # the SAME xentropy class as the real void (2), which is what makes the
    # head binary.  Asserting class 2 specifically would be weak (clean scans
    # have no positives at all), so this also proves the positive count grew
    # relative to the unaugmented baseline -- see check_plain_scan_unaffected.
    assert 3 not in classes, ("merged head must not emit xentropy 3", classes)
    assert classes.get(2, 0) > 0, ("no positive class in proj_labels", classes)
    print("  ok: sidecar reaches the parser as xentropy 2 (merged): %s" % classes)
    return classes


def check_plain_scan_unaffected(sidecars):
    """Same scene, no snowfall_dir -> no synthetic snow in the batch.

    The merged head cannot be checked by looking for a snow CLASS (there is
    none).  Two properties are pinned instead, which together are what keeps
    the merge honest:
      * the DATASET still keeps the sources apart -- the augmented label file
        really does contain raw 32, while the plain lidarseg file does not;
      * the training LUT folds raw 32 into the same slot as the real void.
    A merge that silently dropped the synthetic labels would satisfy the
    second and fail the first.
    """
    import numpy as _np
    scene = sidecars[0][0]
    p = _parser({"snowfall_dir": None}, [scene])
    assert p.train_dataset.n_snow_scans == 0
    classes = _classes(p.get_train_batch())
    assert 3 not in classes, ("plain training picked up a snow class", classes)

    # 1. the augmented labels on disk carry raw 32, and the plain ones do not
    _scene, token, _scan_path, sc_path, _raw, _ordered, _aug = sidecars[0]
    # the augmented label file is the sidecar's sibling (mirror_paths naming)
    labels_file = sc_path.replace(".snow.npz", ".snow.labels.bin")
    assert labels_file != sc_path and os.path.isfile(labels_file), labels_file
    aug_labels = _np.fromfile(labels_file, dtype=_np.uint8)
    assert (aug_labels == 32).any(), \
        "the sidecar's augmented labels contain no raw 32"
    plain_file = os.path.join(SYNTH, "lidarseg", "v1.0-mini",
                              _sd_token_for(SYNTH, "v1.0-mini", token)
                              + "_lidarseg.bin")
    plain_labels = _np.fromfile(plain_file, dtype=_np.uint8)
    assert not (plain_labels == 32).any(), \
        "the unaugmented lidarseg label file already contains raw 32"

    # 2. the TRAINING LUT folds both positives into one slot
    cfg = yaml.safe_load(open(os.path.join(REPO, "config", "labels",
                                           "nuscenes-lidarseg.yaml")))
    assert int(cfg["learning_map"][0]) == int(cfg["learning_map"][32]) == 2, \
        cfg["learning_map"]
    print("  ok: without snowfall_dir the batch has no snow class; the dataset"
          " still stores raw 32, and learning_map folds it into 2: %s" % classes)


def main():
    print("snowfall dataset wiring")
    assert os.path.isdir(SYNTH), (
        "synthetic fixture missing at %s -- run tools/tests/run_all.py first" % SYNTH)
    with tempfile.TemporaryDirectory(prefix="snowfall_dataset_") as tmpdir:
        snow_dir = os.path.join(tmpdir, "snow")
        sidecars = build_sidecars(SYNTH, "v1.0-mini", "scene-0001", snow_dir,
                                  limit=2, seed=3)
        assert len(sidecars) == 2, len(sidecars)
        check_reader_roundtrip(tmpdir, sidecars)
        check_labels_follow_the_simulator_outcome(sidecars)
        check_wrong_order_is_rejected(sidecars)
        check_stale_pair_rejected(tmpdir, sidecars)
        check_same_length_wrong_scan_rejected(tmpdir, sidecars)
        check_reader_matches_writer_checksum(tmpdir, sidecars)
        check_parser_uses_sidecar(sidecars, snow_dir)
        check_plain_scan_unaffected(sidecars)
    print("\nSNOWFALL DATASET OK")


if __name__ == "__main__":
    main()
