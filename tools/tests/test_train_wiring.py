"""Trainer wiring test: the exact Parser call and the class-weight derivation.

trainer.py constructs the parser with a fixed keyword set and then derives the
loss weights from DATA['content']:

    content = torch.zeros(n_classes)
    for cl, freq in DATA['content'].items():
        content[parser.to_xentropy(cl)] += freq
    loss_w = 1 / (content + epsilon_w)
    loss_w[x] = 0 wherever DATA['learning_ignore'][x]

This test pins the whole chain: parser signature, n_classes, 16-tuple contract,
path bookkeeping, and the resulting weights (the noise class is rare, so it must
come out heavily up-weighted and the ignored class must be exactly 0).

The Parser exposes .trainloader/.validloader/.valid_dataset (NOT .train/.valid),
and the per-scene helpers (`scene_descriptions`, `weather`) live on the
NuScenes dataset objects it owns, not on the Parser itself.
"""
import os

import numpy as np
import yaml

import _common
from _common import synth_cfg

_common.chdir_semantic()

import torch
from dataset.nuscenes.parser import Parser


def trainer_parser_kwargs():
    """Read trainer.py's `Parser(...)` keyword list WITHOUT importing it.

    modules/trainer.py imports cv2, which is not installed here, so check the
    call site structurally: every keyword trainer.py passes must be accepted by
    the parser's __init__.  The signature check below does the matching.
    """
    import ast
    src = open(os.path.join(_common.SEMANTIC, "modules", "trainer.py")).read()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        # The call site is `parserModule.Parser(...)`, so the callee is an
        # attribute, not a bare Name.
        name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
        if name == "Parser" and node.keywords:
            return {kw.arg for kw in node.keywords}
    raise AssertionError("no Parser(...) call found in modules/trainer.py")


def main():
    os.makedirs(_common.WORK, exist_ok=True)
    # The valid split includes scene-0001 set to the SYNTHETIC-ONLY snow
    # description (real nuScenes-lidarseg has zero snow scenes) plus a rain and
    # a clear scene, so the weather-bucket assertions below are meaningful.  The
    # generator is asked for the snow description explicitly with
    # --synthetic-snow-scene 0.
    cfg_path = synth_cfg(split={"train": ["scene-0002", "scene-0004"],
                                "valid": ["scene-0001", "scene-0003"],
                                "test": []}, name="cfg_train_wiring.yaml")
    DATA = yaml.safe_load(open(cfg_path))
    ARCH = yaml.safe_load(open(os.path.join(
        _common.REPO, "networks/fourdenoisenet.yml")))

    # Every kwarg modules/trainer.py passes must be accepted by the parser.
    import inspect
    accepted = set(inspect.signature(Parser.__init__).parameters) - {"self"}
    passed = trainer_parser_kwargs()
    missing = passed - accepted
    print("trainer kwargs accepted:", not missing, "(%d kwargs)" % len(passed))
    assert not missing, "parser rejects trainer.py kwargs: %s" % sorted(missing)

    # Exactly what modules/trainer.py passes (note split='train' is REQUIRED).
    parser = Parser(root=DATA["dataroot"],
                    train_sequences=DATA["split"]["train"],
                    valid_sequences=DATA["split"]["valid"],
                    test_sequences=None,
                    split="train",
                    labels=DATA["labels"],
                    color_map=DATA["color_map"],
                    learning_map=DATA["learning_map"],
                    learning_map_inv=DATA["learning_map_inv"],
                    sensor=ARCH["dataset"]["sensor"],
                    max_points=ARCH["dataset"]["max_points"],
                    batch_size=ARCH["train"]["batch_size"],
                    workers=ARCH["train"]["workers"],
                    gt=True,
                    shuffle_train=True,
                    files=DATA.get("files"),
                    version=DATA.get("version", "v1.0-trainval"))

    n = parser.get_n_classes()
    print("n_classes  :", n)
    # 3 = len(learning_map_inv): unlabelled / clean / noise.  The default
    # config MERGES synthetic snow (raw 32) into the noise slot: the dataset
    # keeps raw 0 and raw 32 distinct, the trained head does not.
    assert n == 3, n

    # ---- class weights, computed the way trainer.py does ----
    epsilon_w = ARCH["train"]["epsilon_w"]
    content = torch.zeros(n, dtype=torch.float)
    for cl, freq in DATA["content"].items():
        content[parser.to_xentropy(cl)] += freq
    loss_w = 1 / (content + epsilon_w)
    for x_cl, w in enumerate(loss_w):
        if DATA["learning_ignore"][x_cl]:
            loss_w[x_cl] = 0
    content = np.asarray([float(v) for v in content])
    loss_w = np.asarray([float(v) for v in loss_w])
    print("content    :", content)
    print("loss_w     :", loss_w)
    # content[] is the CONFIG's prior, not the fixture's measured rate, and the
    # config value is a placeholder (see TODO.md: it must be recomputed with
    # tools/compute_dataset_stats.py on real data, where raw 0 is ~0.05% -- the
    # shipped 0.03 overstates it ~50x).  So assert only the STRUCTURE here:
    # every xentropy class is covered, unlabelled is ignored, and the rare
    # positive class ends up heavily up-weighted.  Hardcoding 0.97/0.03 would
    # make this test fail the moment the placeholder is corrected.
    assert content[0] == 0.0, content           # unlabelled class is ignored
    assert abs(float(content.sum()) - 1.0) < 1e-6, content  # a valid prior
    assert content[1] > content[2], content     # clean is the majority class
    # The positive class is now the MERGED one (real void + synthetic snow), so
    # it is no longer marginal: the measured mix is ~14% snow plus ~0.02% void.
    # The old `content[2] < 0.1` bound encoded the 4-way split (where the snow
    # prior lived in its own slot) and would reject the merged config outright.
    assert 0.01 < content[2] < 0.5, content     # positive class, merged
    assert loss_w[0] == 0.0, loss_w             # learning_ignore[0] is True
    # The merged positive class is ~14% of points, so it is up-weighted but no
    # longer by the ~30x the 4-way split produced for two rare separate classes.
    assert loss_w[2] > 3 * loss_w[1], loss_w
    # The unlabelled class really is mapped to xentropy 0 (content[0]==0 could
    # otherwise hold for ANY mapping of raw 255).
    assert parser.to_xentropy(255) == 0, parser.to_xentropy(255)
    assert parser.to_xentropy(0) == 2, parser.to_xentropy(0)   # real void -> positive
    # raw 32 is the SYNTHETIC snowfall id.  It MUST land in the SAME slot as the
    # real void: the head and the loss are deliberately binary-merged, and the
    # per-source separation lives in the evaluation-only detail space instead.
    assert parser.to_xentropy(32) == 2, parser.to_xentropy(32)
    assert parser.to_original(2) == 0, parser.to_original(2)
    assert content[2] > 0.0, content            # merged positive prior wired through
    assert loss_w[2] > 0.0, loss_w              # and is not ignored
    assert parser.to_xentropy(24) == 1, parser.to_xentropy(24)  # driveable -> clean

    # The DETAIL space is the one that keeps them apart, and it is
    # evaluation-only.  Pin it here so the two views cannot drift.
    detail = {int(k): int(v) for k, v in DATA["learning_map"].items()}
    detail.update({int(k): int(v) for k, v in DATA["learning_map_detail"].items()})
    assert detail[0] == 2 and detail[32] == 3, detail
    assert len(DATA["learning_map_inv_detail"]) == n + 1, DATA["learning_map_inv_detail"]

    # ---- loaders and the 16-tuple contract ----
    trainloader, validloader = parser.trainloader, parser.validloader
    print("batches    : train %d valid %d" % (len(trainloader), len(validloader)))
    assert len(trainloader) == 6 and len(validloader) == 6  # 2 scenes x 3 frames

    batch = next(iter(validloader))
    assert len(batch) == 16, len(batch)
    proj_full, pre_proj_full, proj_mask, proj_labels = batch[0], batch[1], batch[2], batch[3]
    print("proj_full  :", np.asarray(proj_full).shape)
    print("proj_mask  :", np.asarray(proj_mask).shape)
    assert np.asarray(proj_full).shape[1:] == (5, 32, 1024), np.asarray(proj_full).shape

    labels = np.asarray(proj_labels)
    uniq = sorted(int(v) for v in np.unique(labels))
    print("proj_labels classes:", uniq)
    assert set(uniq) <= {0, 1, 2}, uniq
    assert 1 in uniq and 2 in uniq, uniq

    # proj_mask is a CELL mask (later points overwrite earlier ones in a cell),
    # so it is legitimately smaller than the point count.
    n_points = int(np.asarray(batch[15])[0])
    n_cells = int(np.count_nonzero(np.asarray(proj_mask)[0]))
    print("points     : %d, occupied cells: %d" % (n_points, n_cells))
    # n_cells <= n_points is trivially true (cells are unique, points are not);
    # only the lower bound carries information.
    assert 0 < n_cells, (n_cells, n_points)

    # ---- path bookkeeping ----
    path_seq = batch[5][0]
    path_name = batch[6][0]
    print("paths      : %s / %s" % (path_seq, path_name))
    assert path_seq.startswith("scene-"), path_seq
    assert path_name.endswith(".label"), path_name

    # Fixture fidelity: on REAL nuScenes the scan stem is a log+timestamp name,
    # never the sample token, and lidarseg lives flat under lidarseg/<version>/.
    # If the fixture ever drifts back to token-named per-scene files it stops
    # being able to catch a Layout/path regression, so assert the shape here.
    from common.dataset_paths import Layout
    lay = Layout(DATA["dataroot"], DATA)
    scene = DATA["split"]["valid"][0]
    _ts, sample_token, scan_path, label_path = lay.scene_entries(scene)[0]
    stem = os.path.basename(scan_path).replace(".pcd.bin", "")
    print("fixture    : stem=%s token=%s" % (stem, sample_token))
    assert stem != sample_token, "fixture scan stem must not be the sample token"
    rel_label = os.path.relpath(label_path, DATA["dataroot"])
    assert rel_label.count(os.sep) == 2, rel_label  # lidarseg/<version>/<file>
    assert rel_label.startswith("lidarseg" + os.sep), rel_label

    # ---- weather buckets ----
    # `Parser` owns the train/valid/test NuScenes instances; the descriptions and
    # the weather index (used only for reporting) live on those.
    descs = parser.valid_dataset.scene_descriptions
    buckets = {}
    for scene in DATA["split"]["valid"]:
        k = parser.valid_dataset.weather.key_for(scene)
        buckets.setdefault(k, []).append(scene)
    print("weather    :", buckets)
    assert "snow" in buckets and "rain" in buckets, buckets
    assert descs["scene-0001"], "scene descriptions must be populated"

    print("\nTRAINER WIRING OK")


if __name__ == "__main__":
    main()
