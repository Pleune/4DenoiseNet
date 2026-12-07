#!/usr/bin/env python3
# This file is covered by the LICENSE file in the root of this project.
"""Cross-modal augmentation parity: one transform for lidar AND radar.

What this test defends
----------------------
`NuScenes.__getitem__` (networks/train/tasks/semantic/dataset/nuscenes/parser.py:1398)
draws DA/flip_sign/jitter ONCE per item, hands them to `_make_scan()` for the
lidar cloud, and builds `radar_aug = {"DA", "flip_sign", "jitter"}` from the
SAME values, threading it through
`_stack_channels -> _radar_images -> _radar_merged_points -> _augment_radar`,
which mirrors and adds the identical jitter vector to the radar coordinates
BEFORE projection.

Upstream 4DenoiseNet calls `_radar_images(scene, token)` with no `aug` at all.
That regression trains fine and plots a fine loss curve -- it just quietly puts
the radar echo somewhere else than the object it came from.  Measured on real
keyframes (see the `_augment_radar` docstring, parser.py:936): a worst-case
KITTI jitter of (5, 3, -1 m) moves the lidar image ~55 px and drops lidar/radar
pixel agreement from 0.420 to 0.509 (per-frame swing up to 0.53); a mirror
collapses it to 0.257.  So the two modalities would describe two different
scenes, and nothing downstream notices.

Three things are pinned here:

1. **Threading.**  On every augmented train item, `_augment_radar` is called
   (once per radar matrix) and the `aug` dict it receives equals the
   `_make_scan` kwargs element for element -- DA, flip_sign, and the jitter
   tuple against jitter_x/y/z.  Re-dropping `aug` in `_stack_channels`, or
   re-drawing the transform for radar, fails this immediately.
2. **Non-inertness.**  The threading must actually MOVE pixels: for a sample
   with an active transform, `_radar_images(scene, token, aug=...)` differs
   from `_radar_images(scene, token, aug=None)` in at least one pixel.  A
   no-op `_augment_radar` would satisfy (1) and still be wrong.
3. **Rotation parity semantics.**  The semantic scan never rotates
   (`SemLaserScan.__init__` takes no `rot`, so `LaserScan.set_points` skips the
   `if self.rot:` block at networks/train/common/laserscan.py:163), therefore
   `radar_aug` must carry no rotation key either: rotating radar alone would
   create exactly the mismatch this mechanism removes.

numpy-only interpreter (the torch stub), no GPU, no dataset download, seconds.
"""
import ast
import inspect
import os
import random as stdlib_random
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C                       # noqa: E402
import test_radar_pipeline as RP          # noqa: E402 - reuse its fixture + parser builder

PARSER_SRC = os.path.join(C.SEMANTIC, "dataset", "nuscenes", "parser.py")
# The fixture's train split holds 3 keyframes (scene-0001), so 40 items means
# ~13 passes over it.  With the transform drawing DA at p=0.25 and flip at
# p=0.25, that reliably produces both active transforms; the seed makes the
# exact counts deterministic.
ITEMS = 40
SEED = 20261207
FAILED = []


def check(name, fn):
    try:
        fn()
    except AssertionError as exc:
        FAILED.append((name, str(exc)))
        print("  FAIL: {}: {}".format(name, exc))
    except Exception as exc:  # noqa: BLE001 - report, do not abort the file
        FAILED.append((name, "{}: {}".format(type(exc).__name__, exc)))
        print("  ERROR: {}: {}".format(name, exc))
    else:
        print("  ok: {}".format(name))


def parser_module():
    """The nuScenes parser module (the semantic task dir must be cwd)."""
    sys.path.insert(0, C.SEMANTIC)
    sys.path.insert(0, C.TRAIN)
    C.chdir_semantic()
    import dataset.nuscenes.parser as PM
    return PM


def _make_train_parser(root, use=True):
    """A TRAIN-split Parser with `use_radar`, mirroring RP._make_parser.

    RP._make_parser builds the *valid* split on purpose (two samples must be
    comparable), but augmentation parity only exists on the train split:
    `transform=True` is what makes `__getitem__` draw DA/flip/jitter at all.
    The Parser still builds its valid dataset, so `scene-0002` is required.
    The radar pair is appended to img_means/img_stds exactly as the real
    --radar config does, or the 7-channel stack refuses to normalise.
    """
    PM = parser_module()
    data = yaml.safe_load(open(os.path.join(C.REPO, "config", "labels",
                                            "nuscenes-mini.yaml")))
    arch = yaml.safe_load(open(os.path.join(C.REPO, "networks",
                                            "fourdenoisenet.yml")))
    sensor = dict(arch["dataset"]["sensor"])
    sensor["use_radar"] = use
    sensor["img_means"] = list(sensor["img_means"]) + [0.0, 0.0]
    sensor["img_stds"] = list(sensor["img_stds"]) + [1.0, 1.0]
    return PM.Parser(root=root, train_sequences=["scene-0001"],
                     valid_sequences=["scene-0002"], test_sequences=[],
                     split="train", labels=data["labels"],
                     color_map=data["color_map"],
                     learning_map=data["learning_map"],
                     learning_map_inv=data["learning_map_inv"],
                     sensor=sensor, max_points=20000, batch_size=1, workers=0,
                     gt=True, files=data["files"])


class _Spies:
    """Records the three hand-off points of the augmentation dict.

    `_augment_radar` is a STATICMETHOD in `NuScenes.__dict__`, so it is patched
    as `staticmethod(fn)` and restored from the saved `__dict__` entry (a plain
    `del` would remove the original too).  `_make_scan` is called from
    `__getitem__` purely by keyword, and the recorder keeps the positional
    tuple so that a future positional call cannot hide a value from the
    comparison.
    """

    def __init__(self, PM):
        self.PM = PM
        self.scan = []      # one dict of _make_scan kwargs per item
        self.aug = []       # one dict per _augment_radar call
        self.merged = []    # (scene, token, aug, n_matrices) per call
        self._saved = {}

    def __enter__(self):
        NuScenes = self.PM.NuScenes
        self._saved["make"] = NuScenes.__dict__["_make_scan"]
        self._saved["aug"] = NuScenes.__dict__["_augment_radar"]
        self._saved["merged"] = NuScenes.__dict__["_radar_merged_points"]
        orig_make, orig_aug, orig_merged = (self._saved["make"],
                                            self._saved["aug"].__func__,
                                            self._saved["merged"])
        scan_rec, aug_rec, merged_rec = self.scan, self.aug, self.merged

        def spy_make(self, *args, **kwargs):
            scan_rec.append({"args": args, "kwargs": dict(kwargs)})
            return orig_make(self, *args, **kwargs)

        # The parameter is `aug`, so the original function cannot share that
        # name in this closure -- shadowing it would call the dict.
        def spy_aug(merged_points, aug):
            aug_rec.append(None if aug is None else dict(aug))
            return orig_aug(merged_points, aug)

        def spy_merged(self, scene, token, aug=None):
            matrices = orig_merged(self, scene, token, aug=aug)
            merged_rec.append((scene, token,
                               None if aug is None else dict(aug),
                               len(matrices)))
            return matrices

        NuScenes._make_scan = spy_make
        NuScenes._augment_radar = staticmethod(spy_aug)
        NuScenes._radar_merged_points = spy_merged
        return self

    def __exit__(self, *exc):
        NuScenes = self.PM.NuScenes
        NuScenes._make_scan = self._saved["make"]
        NuScenes._augment_radar = self._saved["aug"]
        NuScenes._radar_merged_points = self._saved["merged"]
        return False

    def reset(self):
        del self.scan[:], self.aug[:], self.merged[:]


def _expected(aug_kwargs):
    """The radar aug dict `__getitem__` must build from the scan kwargs."""
    kwargs = aug_kwargs["kwargs"]
    return {"DA": kwargs["DA"], "flip_sign": kwargs["flip_sign"],
            "jitter": (kwargs["jitter_x"], kwargs["jitter_y"],
                       kwargs["jitter_z"])}


# --------------------------------------------------------------- 1. threading
def check_aug_threads_to_radar_on_every_item():
    """Every augmented item must hand radar the SAME transform the lidar got."""
    PM = parser_module()
    dataset = _make_train_parser(RP.TMP, True).train_dataset
    assert dataset.transform, "train split must build NuScenes(transform=True)"
    assert dataset.radar_mode == "image", dataset.radar_mode

    stdlib_random.seed(SEED)
    active_da = active_flip = 0
    with _Spies(PM) as spies:
        for i in range(ITEMS):
            spies.reset()
            dataset[i % len(dataset)]

            assert len(spies.scan) == 1, (
                "item {} built {} scans; the parity check pairs one scan with "
                "its radar".format(i, len(spies.scan)))
            assert not spies.scan[0]["args"], (
                "item {}: _make_scan called positionally, so a transform value "
                "could hide from the comparison".format(i))
            assert len(spies.merged) >= 1, (
                "item {}: no radar matrix built, so nothing was augmented".format(i))
            assert len(spies.aug) >= 1, (
                "item {}: `_augment_radar` never ran -- `aug` is no longer "
                "threaded through _stack_channels -> _radar_images -> "
                "_radar_merged_points".format(i))

            expect = _expected(spies.scan[0])
            for got in spies.aug:
                assert got is not None, (
                    "item {}: `_augment_radar` got aug=None, i.e. radar stays "
                    "in the UN-augmented frame while the lidar moves".format(i))
                assert set(got) == {"DA", "flip_sign", "jitter"}, got
                assert got["DA"] == expect["DA"], (i, got, expect)
                assert got["flip_sign"] == expect["flip_sign"], (i, got, expect)
                assert tuple(got["jitter"]) == expect["jitter"], (i, got, expect)
            # The dict threaded into _radar_merged_points is the SAME object
            # content, so a re-draw between the two hand-offs is caught too.
            for _scene, _token, merged_aug, n_matrices in spies.merged:
                assert merged_aug == expect, (i, merged_aug, expect)
                assert n_matrices == len(spies.aug), (
                    "item {}: {} radar matrices but {} augmented -- a matrix "
                    "escaped `_augment_radar`".format(i, n_matrices,
                                                      len(spies.aug)))
            for _scene, _token, merged_aug, _n in spies.merged:
                assert "rot" not in merged_aug and "rotation" not in merged_aug
            if expect["DA"]:
                active_da += 1
            if expect["flip_sign"]:
                active_flip += 1

    assert active_da or active_flip, (
        "no item in {} draws had an active transform; the seed or the "
        "transform flag changed and the parity assertions would pass "
        "vacuously".format(ITEMS))
    assert active_da and active_flip, (
        "DA fired on {} items, flip on {} -- one transform is never "
        "exercised, so its radar branch is untested".format(active_da,
                                                            active_flip))


# ------------------------------------------------------------- 2. non-inertness
def check_radar_raster_moves_with_the_transform():
    """The aug dict must actually change the radar pixels, not just travel."""
    PM = parser_module()
    dataset = _make_train_parser(RP.TMP, True).train_dataset

    stdlib_random.seed(SEED)
    picked = None
    with _Spies(PM) as spies:
        for i in range(ITEMS):
            spies.reset()
            dataset[i % len(dataset)]
            kwargs = spies.scan[0]["kwargs"]
            if kwargs["DA"] or kwargs["flip_sign"]:
                # scene/token captured from the real call path, so the direct
                # `_radar_images` call below addresses the same keyframe.
                scene, token = spies.merged[0][0], spies.merged[0][1]
                picked = (i, scene, token, _expected(spies.scan[0]))
                break
    assert picked, "no active-transform item found for seed {}".format(SEED)
    i, scene, token, aug = picked

    raw = dataset._radar_images(scene, token, aug=None)
    augmented = dataset._radar_images(scene, token, aug=aug)
    assert len(raw) == len(augmented), (len(raw), len(augmented))
    assert float(np.abs(raw[0]).max()) > 0.0, (
        "fixture produced an all-zero radar raster for {}/{}; comparing two "
        "empty images proves nothing".format(scene, token))
    names = ("rcs", "velocity", "radar_valid")
    differing = []
    for chan, (a, b) in enumerate(zip(augmented, raw)):
        assert a.shape == b.shape, (a.shape, b.shape)
        differing.append(int((a != b).sum()))
    assert sum(differing) >= 1, (
        "item {} ({} {}, aug {}) left the radar raster IDENTICAL to aug=None: "
        "`_augment_radar` is augmentation-inert, so the lidar moves and radar "
        "does not (channels {} vs {})".format(i, scene, token, aug, names,
                                             differing))


# ---------------------------------------------------- 3. rotation parity
def _call_keywords(source, func_name, call_name):
    """Keyword names of every `call_name(...)` call inside `func_name`."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            out = []
            for call in ast.walk(node):
                if (isinstance(call, ast.Call)
                        and isinstance(call.func, ast.Name)
                        and call.func.id == call_name):
                    out.append({kw.arg for kw in call.keywords})
            assert out, "no {}(...) call inside {}".format(call_name, func_name)
            return out
    raise AssertionError("no {}() in parser.py".format(func_name))


def check_rotation_is_never_part_of_the_radar_aug():
    """Radar must not rotate, because the semantic scan never does.

    Two independent halves: the dict `__getitem__` builds has no rotation key,
    and the gt-path scan construction cannot receive `rot` -- checked in the
    AST (`_make_scan` passes `rot` to `LaserScan` but NOT to `SemLaserScan`)
    and at runtime (a recording subclass shows the built scan's `rot` is False
    even on an item whose transform drew `rot=True`).
    """
    PM = parser_module()
    source = open(PARSER_SRC).read()
    sem_calls = _call_keywords(source, "_make_scan", "SemLaserScan")
    lidar_calls = _call_keywords(source, "_make_scan", "LaserScan")
    for kws in sem_calls:
        assert "rot" not in kws, (
            "SemLaserScan now receives rot={!r}; the semantic scan rotates, so "
            "_augment_radar must rotate radar too or the two modalities "
            "disagree".format(kws))
    assert any("rot" in kws for kws in lidar_calls), (
        "`_make_scan` no longer passes rot to LaserScan; the asymmetry this "
        "test pins has changed shape -- update the check to match")
    sem_init = inspect.signature(PM.SemLaserScan.__init__)
    assert "rot" not in sem_init.parameters, (
        "SemLaserScan.__init__ gained a `rot` parameter ({}); radar augmentation "
        "in `_augment_radar` must grow a rotation branch to stay in the same "
        "frame".format(sem_init))

    dataset = _make_train_parser(RP.TMP, True).train_dataset
    orig_cls = PM.SemLaserScan

    class _RecordingSemLaserScan(orig_cls):
        built = []

        def __init__(self, *args, **kwargs):
            super(_RecordingSemLaserScan, self).__init__(*args, **kwargs)
            type(self).built.append((dict(kwargs), bool(self.rot)))

    stdlib_random.seed(SEED)
    drew_rot = 0
    try:
        PM.SemLaserScan = _RecordingSemLaserScan
        with _Spies(PM) as spies:
            for i in range(ITEMS):
                spies.reset()
                dataset[i % len(dataset)]
                kwargs = spies.scan[0]["kwargs"]
                drew_rot += 1 if kwargs["rot"] else 0
                for got in spies.aug:
                    assert got is not None and "rot" not in got and \
                        "rotation" not in got, (i, got)
                for (_scene, _token, merged_aug, _n) in spies.merged:
                    assert merged_aug is not None and "rot" not in merged_aug \
                        and "rotation" not in merged_aug, (i, merged_aug)
    finally:
        PM.SemLaserScan = orig_cls

    assert _RecordingSemLaserScan.built, "no SemLaserScan was constructed"
    for kwargs, rot in _RecordingSemLaserScan.built:
        assert "rot" not in kwargs, kwargs
        assert rot is False, (
            "a semantic scan was built with rot=True, so it rotates while radar "
            "does not -- the parity this test defends is broken")
    assert drew_rot, (
        "no item drew rot=True for seed {}; the rotation-parity assertions "
        "would pass vacuously".format(SEED))


def main():
    RP.build_fixture(RP.TMP)
    C.chdir_semantic()
    print("radar augmentation-parity tests (fixture {})".format(RP.TMP))
    check("radar gets the identical DA/flip/jitter on every item",
          check_aug_threads_to_radar_on_every_item)
    check("the radar raster is not augmentation-inert",
          check_radar_raster_moves_with_the_transform)
    check("radar never rotates while the semantic scan never rotates",
          check_rotation_is_never_part_of_the_radar_aug)
    if FAILED:
        print("\nRADAR AUG PARITY TESTS FAILED ({}):".format(len(FAILED)))
        for name, msg in FAILED:
            print("  {}: {}".format(name, msg))
        return 1
    print("\nRADAR AUG PARITY TESTS OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
