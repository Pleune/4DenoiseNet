"""Static regression guards for fixes that are easy to undo by accident.

These are AST/text checks rather than runtime ones because the failures they
guard against were *silent*: each one produced plausible-looking wrong output
instead of an exception, so nothing else in the suite would have caught a
reintroduction.

Guarded here:
  1. DROR_infer.py / evaluate_iou.py / utils/visualize.py must take sensor
     geometry from `resolve_sensor`, never from a raw `CFG["sensor"]` lookup with
     KITTI's 64x2048 / 3 / -25 defaults.  Falling back to HDL-64 geometry on a
     nuScenes config yields a wrong range image and wrong DROR neighbourhoods.
  2. `dror_predict` must consume `proj_xyz`/`proj_idx` and must NOT reshape raw
     points to (3, H, W), which silently required range-image-ordered,
     H*W-point files (snowyKITTI) and crashed or produced garbage on nuScenes.
  3. The evaluation default `-dc` must be repo-root anchored, because
     networks/train.sh `cd`s into `train/tasks/semantic` before running, and
     utils/visualize.py is documented to be run from `utils/`.
  4. `proj_mask` must keep point index 0 (`proj_idx >= 0`, not `> 0`).
  5. trainer.py's Parser call must pass `files`/`version` (the KITTI parser has
     to accept them as no-ops) and must derive nclasses rather than hardcode it.
"""
import ast
import os
import re
import sys

import _common
from _common import REPO, SEMANTIC, TRAIN

SEM = SEMANTIC
GEOMETRY_CONSUMERS = [
    os.path.join(SEM, "DROR_infer.py"),
    os.path.join(SEM, "evaluate_iou.py"),
    os.path.join(REPO, "utils", "visualize.py"),
]


def _src(path):
    with open(path) as f:
        return f.read()


def _yaml(path):
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def check_resolve_sensor():
    for path in GEOMETRY_CONSUMERS:
        src = _src(path)
        assert "resolve_sensor" in src, \
            "%s does not import/use resolve_sensor" % path
        assert "resolve_sensor(" in src, \
            "%s imports but never calls resolve_sensor" % path
        # The old bug: a raw sensor lookup with KITTI defaults baked in.
        assert not re.search(r"CFG\.get\(\s*[\"']sensor[\"']", src), \
            "%s reads CFG['sensor'] directly; use resolve_sensor" % path
        assert not re.search(r"\.get\(\s*[\"']fov_down[\"']\s*,\s*-25", src), \
            "%s hardcodes KITTI fov_down=-25" % path
        for literal in ("2048",):
            if literal in src:
                # 2048 may legitimately appear elsewhere (e.g. as a width in a
                # comment); require it not to be a sensor default.
                for line in src.splitlines():
                    if literal in line and "width" in line.lower():
                        raise AssertionError(
                            "%s looks like it defaults width to %s: %s"
                            % (path, literal, line.strip()))
        print("  ok: %s -> resolve_sensor" % os.path.relpath(path, REPO))


def check_dror_projection():
    src = _src(os.path.join(SEM, "DROR_infer.py"))
    assert "proj_xyz" in src and "proj_idx" in src, \
        "dror_predict must consume proj_xyz/proj_idx"
    assert "swapaxes(Scan.points" not in src and "swapaxes(points" not in src, \
        "DROR_infer.py must not reshape raw points (the snowyKITTI-only path)"
    # The reshape that broke nuScenes.
    assert not re.search(r"reshape\(\s*3\s*,\s*H\s*,\s*W\s*\)", src), \
        "DROR_infer.py still reshapes raw points to (3, H, W)"
    # NOT `or resolve_sensor`: DROR_infer.py always contains resolve_sensor for
    # the sensor block, so that disjunction made this line a tautology that could
    # never catch a removed empty-cell mask.
    assert "proj_idx.reshape(-1) >= 0" in src, \
        "dror_predict must exclude empty cells via proj_idx >= 0"
    print("  ok: DROR_infer.py projects through LaserScan (proj_xyz/proj_idx)")


def check_default_config_anchoring():
    """`-dc` must resolve to the repo root, not the current directory."""
    for rel in ("networks/train/tasks/semantic/evaluate_iou.py",
                "networks/train/tasks/semantic/train.py",
                "utils/visualize.py"):
        src = _src(os.path.join(REPO, rel))
        # Two acceptable anchors: an upward walk (_find_repo_root, needed where
        # the script's depth does not fix the root) or a fixed __file__-relative
        # root (_REPO_ROOT, used by utils/visualize.py).
        assert "_find_repo_root" in src or "_REPO_ROOT" in src, \
            "%s has no repo-root discovery for its default -dc" % rel
        if "_find_repo_root" in src:
            # The naive upward walk stops at the nested config/labels dir.
            assert "config/labels" in src and "tools" in src and "utils" in src, \
                ("%s must require config/labels AND tools AND utils when walking "
                 "upwards (a 'first config/labels wins' walk stops inside "
                 "networks/train/tasks/semantic)" % rel)
        assert "_DEFAULT_DATA_CFG" in src or "default=" in src, \
            "%s does not set a -dc default" % rel
        assert "nuscenes-lidarseg.yaml" in src, \
            "%s default -dc should be the nuScenes config" % rel
        print("  ok: %s -dc default is repo-anchored" % rel)


def check_default_resolves_from_any_cwd():
    """Actually import each script's default from a foreign CWD.

    The text guard above cannot catch a wrong number of `dirname()` levels.
    `networks/train.sh` and the README both invoke these scripts from other
    directories, so the resolved default must exist from anywhere.
    """
    import subprocess
    import sys
    import tempfile

    scripts = [
        (os.path.join(SEM, "evaluate_iou.py"), SEM),
        (os.path.join(SEM, "train.py"), SEM),
        (os.path.join(REPO, "utils", "visualize.py"), os.path.join(REPO, "utils")),
    ]
    expected = os.path.join(REPO, "config", "labels", "nuscenes-lidarseg.yaml")
    assert os.path.isfile(expected), expected

    # Extract and exec just the root-discovery helper of each script.
    probe = (
        "import ast,os,sys\n"
        "src=open(sys.argv[1]).read()\n"
        "tree=ast.parse(src)\n"
        "ns={'os':os,'__file__':sys.argv[1]}\n"
        "helper=[n for n in tree.body if isinstance(n,ast.FunctionDef) "
        "and n.name=='_find_repo_root']\n"
        "assigns=[n for n in tree.body if isinstance(n,ast.Assign) and "
        "getattr(n.targets[0],'id','') in ('_REPO_ROOT','_DEFAULT_DATA_CFG')]\n"
        "body=helper+assigns\n"
        "mod=ast.Module(body=body, type_ignores=[])\n"
        "exec(compile(mod, sys.argv[1], 'exec'), ns)\n"
        "cfg=ns.get('_DEFAULT_DATA_CFG') or os.path.join(ns['_REPO_ROOT'],"
        " 'config','labels','nuscenes-lidarseg.yaml')\n"
        "print(cfg)\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as fh:
        fh.write(probe)
        probe_path = fh.name
    try:
        for script, cwd in scripts:
            proc = subprocess.run([sys.executable, probe_path, script],
                                  cwd=cwd, capture_output=True, text=True)
            assert proc.returncode == 0, (script, proc.stderr[-400:])
            got = proc.stdout.strip().splitlines()[-1]
            assert os.path.realpath(got) == os.path.realpath(expected), \
                "%s resolves -dc to %r, expected %r" % (script, got, expected)
            print("  ok: %s -> %s" % (os.path.relpath(script, REPO), got))
    finally:
        os.unlink(probe_path)


def check_proj_mask_and_nclasses():
    ls = _src(os.path.join(REPO, "networks/train/common/laserscan.py"))
    assert "self.proj_mask = (self.proj_idx >= 0)" in ls, \
        "laserscan.py must keep point index 0: proj_mask = (proj_idx >= 0)"
    assert "self.proj_mask = (self.proj_idx > 0)" not in ls, \
        "laserscan.py reintroduced the proj_idx > 0 bug"
    print("  ok: proj_mask keeps point index 0")

    tree = ast.parse(_src(os.path.join(SEM, "train.py")))
    found = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "NN":
            args = node.args
            found = True
            assert args and not isinstance(args[0], ast.Constant), \
                "train.py hardcodes the class count in NN(<int>, ...)"
    assert found, "no NN(...) call found in train.py"
    print("  ok: train.py derives nclasses from the data config")

    # The KITTI parser must tolerate the kwargs trainer/user always pass.
    kitti = _src(os.path.join(
        SEM, "dataset", "kitti", "parser.py"))
    for kw in ("files", "version", "files_cfg"):
        assert re.search(kw + r"\s*=\s*None", kitti), \
            "kitti/parser.py does not accept %s=None (trainer.py passes it)" % kw
    print("  ok: kitti/parser.py accepts files/version/files_cfg")


def check_label_space_consistency():
    """Both data configs must agree with the arch config on geometry and ids.

    Every failure here is silent: a drifted `sensor` block makes evaluate_iou.py
    and utils/visualize.py project at KITTI geometry while training uses
    nuScenes, and a drifted `content`/`learning_map` makes the weighted loss
    quietly wrong.  Neither raises.
    """
    import yaml
    arch = yaml.safe_load(open(os.path.join(REPO, "networks", "fourdenoisenet.yml")))
    ss = arch["dataset"]["sensor"]
    geom = ("name", "type", "fov_up", "fov_down", "img_prop")
    sys.path.insert(0, TRAIN)
    from common.dataset_paths import resolve_sensor
    for base in ("nuscenes-lidarseg.yaml", "nuscenes-mini.yaml"):
        cfg = yaml.safe_load(open(os.path.join(REPO, "config", "labels", base)))
        for key in geom:
            assert (cfg.get("sensor") or {}).get(key) == ss.get(key), \
                "%s sensor.%s disagrees with networks/fourdenoisenet.yml" % (base, key)
        assert resolve_sensor(cfg) == (32, 1024, 10.67, -30.67), base
        lm = {int(k): int(v) for k, v in cfg["learning_map"].items()}
        lmi = {int(k): int(v) for k, v in cfg["learning_map_inv"].items()}
        ignore = {int(k): bool(v) for k, v in cfg["learning_ignore"].items()}
        n = len(lmi)
        assert n == 3, ("%s: the default task is the MERGED 3-wide head "
                        "(snow folded into noise), got %d" % (base, n))
        # raw 32 (synthetic snow) shares the noise slot; raw 255 stays ignored.
        assert lm[32] == 2 and lm[255] == 0 and lm[0] == 2, base
        for raw in list(range(33)) + [255]:
            assert raw in lm, "%s: raw id %d has no learning_map entry" % (base, raw)
        for x, raw in lmi.items():
            assert lm[raw] == x, \
                "%s: learning_map_inv[%d]=%d but learning_map[%d]=%d" % (
                    base, x, raw, raw, lm[raw])
        for cls in ignore:
            assert 0 <= cls < n, "%s: learning_ignore lists id %d (n=%d)" % (base, cls, n)
        for raw, xent in lm.items():
            assert 0 <= xent < n, "%s: raw %d -> xentropy %d (n=%d)" % (
                base, raw, xent, n)
        # content must be a normalised distribution over XENTROPY ids: the
        # trainer sums it into a per-class vector and asserts sum == 1.
        content = {}
        for raw, freq in cfg["content"].items():
            x = lm[int(raw)]
            content[x] = content.get(x, 0.0) + float(freq)
        assert abs(sum(content.values()) - 1.0) < 1e-6, (base, content)
        assert sorted(content) == list(range(n)), (base, content)
        # The positive class must actually be weighted: an all-zero loss weight
        # would silently drop the thing the pipeline exists to learn.
        assert content[2] > 0.0, base
        # Both raw positives must be present in the DETAIL space, or the
        # per-source breakdown would silently report on only one of them.
        detail = {int(k): int(v) for k, v in cfg["learning_map"].items()}
        detail.update({int(k): int(v)
                       for k, v in cfg["learning_map_detail"].items()})
        assert detail[0] == 2 and detail[32] == 3, (base, detail)
        dinv = cfg["learning_map_inv_detail"]
        assert len(dinv) == n + 1, (base, dinv)
        for x, raw in dinv.items():
            assert detail[int(raw)] == int(x), (base, x, raw)
    print("  ok: both data configs match the arch geometry and the merged 3-wide "
          "id space (detail space kept separate)")


def check_version_precedence():
    """`Layout` and the parser must resolve `version` the same way.

    A data config carries `version` at the top level AND inside `files:`, and
    they can disagree.  The parser prefers `files.version`; when Layout did not,
    training read one metadata directory while inference read another -- each
    side self-consistent, the pair silently wrong.
    """
    sys.path.insert(0, TRAIN)
    from common.dataset_paths import Layout
    cfg = {"name": "nuscenes", "version": "v1.0-trainval",
           "files": {"version": "v1.0-mini"}}
    lay = Layout("/nonexistent", cfg)
    assert lay.version == "v1.0-mini", (
        "Layout ignored files.version, so it would read metadata from a"
        " different directory than the parser (%r)" % lay.version)
    # and it must still fall back rather than crash on a partial config
    assert Layout("/nonexistent", {"files": {}}).version == "v1.0-trainval"
    assert Layout("/nonexistent", {"version": "v1.0-test"}).version == "v1.0-test"
    print("  ok: Layout prefers files.version, like the parser")


def check_snow_eval_is_wired():
    """The snowfall GT path must stay reachable in evaluate_iou.py.

    Without --snowfall-dir, evaluation scores a snow-trained prediction against
    CLEAN lidarseg labels.  That is silent (no exception, plausible numbers),
    so pin the wiring: the flag, its threading into eval_scenes, the pair
    lookup, and the augmented-label read at the FULL stored width.
    """
    src = _src(os.path.join(SEM, "evaluate_iou.py"))
    assert "--snowfall-dir" in src, "evaluate_iou.py lost the --snowfall-dir flag"
    assert "snowfall_dir=FLAGS.snowfall_dir" in src, \
        "--snowfall-dir is not threaded into eval_scenes"
    assert "snowfall_paths(" in src, "evaluate_iou.py lost the sidecar pair lookup"
    assert "open_ground_truth(" in src, "evaluate_iou.py lost the GT reader switch"
    # The augmented label file is named by the converter, not by label_ext.
    assert ".snow.labels.bin" in _src(os.path.join(
        SEM, "dataset", "nuscenes", "sidecar.py")), \
        "sidecar.py lost the .snow.labels.bin name"
    # The plain path must keep upstream's open_scan/open_label (the snowfall
    # reader is the only code that may bypass them via scan_feature_dim).
    assert "scan.open_scan(scan_file)" in src and "label.open_label(label_file)" in src, \
        "evaluate_iou.py must keep the plain (non-snowfall) GT path"
    # Both clouds must go through load_scan: the prediction for an augmented
    # keyframe has one id per AUGMENTED point, so scanning the raw file there
    # mismatches lengths.  Both call sites are pinned by their variable name.
    assert "load_scan(label, layout, scan_file, snowfall)" in src, \
        "the ground-truth scan must be loaded through load_scan"
    assert "load_scan(pred, layout, scan_file, snowfall)" in src, \
        ("the PREDICTION scan must also be loaded through load_scan (augmented "
         "predictions have one id per augmented point)")
    print("  ok: evaluate_iou.py has a wired, opt-in snowfall GT path")


def check_lidarseg_layout_in_shell_scripts():
    """Shell coverage checks must look where lidarseg actually lives.

    The real nuScenes tree is <root>/lidarseg/<version>/, a SIBLING of
    <root>/<version>/ (alongside samples/ and sweeps/).  Both drivers used
    <root>/<version>/lidarseg, found nothing, and silently fell back to
    "expected = the count we already have" -- i.e. they reported 100 % coverage
    no matter how few sidecars existed, defeating the guard that exists to stop
    an interrupted conversion from training successfully.
    """
    src = _src(os.path.join(REPO, "tools", "pipeline.sh"))
    # The count must come from the JSON the release ships, and the flat label
    # directory must never be guessed as <root>/<version>/lidarseg.
    assert 'lidarseg.json' in src, \
        "pipeline.sh must count expected keyframes from lidarseg.json"
    # `<root>/<version>/lidarseg.json` is correct (the JSON lives beside the
    # version's other indexes); a lidarseg DIRECTORY under it is not.
    assert '$ROOT/$VERSION/lidarseg/' not in src, (
        "pipeline.sh uses the wrong lidarseg layout (it is a sibling of the "
        "version directory, not a child)")
    print("  ok: the pipeline counts keyframes from lidarseg.json")


def check_no_machine_specific_paths():
    """Tools and docs must run on any machine, from a fresh clone.

    Development happened on one box with a nix store, a mounted drive and an
    unpacked torch wheel, and those absolute paths leaked into the scripts and
    the README.  A clone must not depend on any of them: environments are the
    caller's business, and anything that IS site-specific has to arrive as an
    argument or an environment variable.
    """
    offenders = []
    for name in sorted(os.listdir(os.path.join(REPO, "tools"))):
        path = os.path.join(REPO, "tools", name)
        if not os.path.isfile(path) or not name.endswith((".sh", ".py")):
            continue
        for n, line in enumerate(open(path, errors="replace"), 1):
            if "/nix/store" in line or "/run/media/" in line:
                offenders.append("tools/%s:%d" % (name, n))
    for name in ("README.md", "TODO.md"):
        path = os.path.join(REPO, name)
        for n, line in enumerate(open(path, errors="replace"), 1):
            if "/nix/store" in line or "/run/media/" in line:
                offenders.append("%s:%d" % (name, n))
    assert not offenders, (
        "machine-specific paths must not appear in tools or docs (pass them "
        "as arguments/env vars instead): " + ", ".join(offenders))
    print("  ok: no machine-specific paths in tools/ or docs")


def check_parser_requires_both_sidecar_files():
    """A sidecar is only usable with its augmented label file.

    Registering the pair when only the .snow.npz exists makes a half-written
    conversion look complete and surface as a FileNotFoundError midway through
    an epoch, instead of at startup -- and evaluate_iou/DROR_infer both require
    BOTH files, so the parser disagreeing is itself the bug.
    """
    src = _src(os.path.join(SEM, "dataset", "nuscenes", "parser.py"))
    assert "isfile(sc) and os.path.isfile(lbl)" in src, \
        "parser.py must require BOTH sidecar files before using a keyframe"
    print("  ok: the parser requires both sidecar files")


def check_resumable_checkpoint_loads():
    """A 45-65 h run WILL be interrupted, so resume must not be broken.

    Two independent breakages made `-p <logdir>` unusable: copying a config
    onto itself (SameFileError swallowed as "check permissions"), and the
    torch>=2.6 weights_only default rejecting a checkpoint whose `info` holds
    numpy scalars.
    """
    train_src = _src(os.path.join(SEM, "train.py"))
    assert "os.path.samefile(source, target)" in train_src, \
        "train.py lost the same-file guard and will die when resuming"
    trainer_src = _src(os.path.join(SEM, "modules", "trainer.py"))
    assert "weights_only=False" in trainer_src, \
        "trainer.py must pass weights_only=False to torch.load for resume"
    print("  ok: training resume is wired")


def check_radar_channel_layout():
    """Radar must be APPENDED, never inserted mid-stack.

    The two radar normalisation constants are documented as extra trailing
    entries of `img_means`/`img_stds`.  If the parser ever inserts the radar
    pair before the lidar intensity, those two constants silently normalise the
    WRONG channels and every pre-existing mean/std index changes meaning -- a
    plausible-looking but wrong tensor, with no exception anywhere.
    """
    src = _src(os.path.join(SEM, "dataset", "nuscenes", "parser.py"))
    # The stack is built lidar-then-radar and the guard names the 7-channel
    # order explicitly.  A mid-stack concat would fail this.
    assert "proj = torch.cat(lidar + radar)" in src, \
        "radar must be APPENDED (lidar + radar), never inserted mid-stack"
    assert "range, x, y, z, intensity, rcs, velocity" in src, \
        "parser.py must document the APPENDED channel order"
    # The lidar mask must not zero the radar channels: that erases exactly the
    # coverage radar is added to provide.
    assert "lidar_chans = proj_full.shape[0] - 2" in src, \
        "the lidar mask must be applied to the lidar channels only when use_radar"
    print("  ok: radar channels are appended and exempt from the lidar mask")


def check_radar_selection_is_indexed():
    """NN reads geometry only, and radar enters through the motion warp.

    The radar CNN channels are gone.  The dataset still stacks them, so a
    positional slice would silently feed intensity or a radar channel into the
    KNN convolution; the radar contribution now travels through the (3, H, W)
    velocity plane, which must be wired between the pre-frame branch and the
    attention block -- otherwise the plane is dead weight and a run that looks
    like a motion experiment is really a control.
    """
    src = _src(os.path.join(SEM, "modules", "FourDenoiseNet.py"))
    assert "self.geom_idx = [0, 1, 2, 3]" in src, \
        "NN lost the explicit geometry channel list"
    assert "self.in_chans = 4" in src, \
        "the KNN convolution must take range + xyz only"
    assert "x[:, self.geom_idx, ...]" in src, \
        "NN.forward must index the geometry channels, not slice positionally"
    assert "pre_x[:, self.geom_idx, ...]" in src, \
        "the previous frame must use geometry-only channels"
    assert "self.radar_idx" not in src and "self.input_idx" not in src, \
        "the removed radar channel indices are back in NN"
    assert "self.radar_mode" not in src and 'sensor.get("radar_mode"' not in src, \
        "NN must not read sensor.radar_mode; that switch is dataset-side now"
    assert "class RadarMotionWarp" in src, \
        "the radar-velocity warp is missing from the model"
    assert "self.motion_warp = RadarMotionWarp()" in src, \
        "NN must own a RadarMotionWarp"
    assert "pre_down = self.motion_warp(pre_down, motion)" in src, \
        "the warp must resample the pre-frame features"
    assert "self.attentionBlock(down, pre_down)" in src, \
        "the warped features must feed the motion-guided attention block"
    assert "def forward(self, x, pre_x, motion=None" in src, \
        "NN.forward must take the motion plane as a keyword"
    print("  ok: NN reads geometry only and warps the pre frame by radar velocity")


def check_radar_is_optional():
    """The flag must default off, and off must be the historical path.

    Turning radar on changes the input width of the first convolution, which
    makes existing checkpoints unloadable.  If the default ever flipped, every
    existing checkpoint would fail to load for an unrelated-looking reason.
    """
    cfg = _yaml(os.path.join(REPO, "networks", "fourdenoisenet.yml"))
    sensor = cfg["dataset"]["sensor"]
    assert sensor.get("use_radar") is False, \
        "networks/fourdenoisenet.yml must ship with use_radar: false"
    assert "radar_channels" in sensor, \
        "the radar channel list must be configurable, not hardcoded"
    assert len(sensor["img_means"]) == 5, \
        "flag off keeps the historical 5 normalisation constants"
    assert len(sensor["img_stds"]) == 5, \
        "flag off keeps the historical 5 normalisation constants"
    # The snowyKITTI arch config must not gain radar keys.
    old = _yaml(os.path.join(REPO, "networks", "fourdenoisenet-snowykitti.yml"))
    assert "use_radar" not in old["dataset"]["sensor"], \
        "radar keys leaked into the snowyKITTI arch config"
    print("  ok: radar is optional and defaults off")


def check_radar_channel_is_resolved_from_metadata():
    """Channel lookups must not read `sample_data["channel"]` directly.

    Real nuScenes `sample_data.json` has no `channel` field; the channel lives
    on `sensor.json` and is reached through `calibrated_sensor.json`.  Reading
    the field directly works on a hand-written fixture and silently resolves
    NOTHING on the real download -- which is how the radar parser first shipped
    producing all-zero channels with no warning on real data.
    """
    radar_src = _src(os.path.join(SEM, "dataset", "nuscenes", "radar.py"))
    assert "def channel_of_record" in radar_src, \
        "radar.py must resolve a record's channel through the metadata tables"
    assert "def channel_by_calibrated_sensor" in radar_src, \
        "radar.py must build the calibrated_sensor -> channel map"
    parser_src = _src(os.path.join(SEM, "dataset", "nuscenes", "parser.py"))
    assert "channel_by_calibrated_sensor(" in parser_src, \
        "the parser must build the channel map from calibrated_sensor/sensor"
    assert 'sd.get("channel")' not in parser_src, \
        "parser.py reads sample_data['channel'] directly; use channel_of_record"
    overlay = _src(os.path.join(REPO, "tools", "render_radar_overlay.py"))
    assert 'sd.get("channel")' not in overlay, \
        "render_radar_overlay.py reads sample_data['channel'] directly"
    # The radar_pipeline test owns the dynamic half of this guard (that the
    # fixture itself carries no `channel` field), so it must be registered.
    assert "check_fixture_matches_real_layout" in _src(
        os.path.join(REPO, "tools", "tests", "test_radar_pipeline.py")), \
        "the fixture-vs-reality layout check was removed from the radar tests"
    print("  ok: radar channels resolve through calibrated_sensor/sensor")


def check_radar_projection_precision():
    """The radar projection must mirror LaserScan's float32 arithmetic.

    A float64 projection disagrees with the lidar range image on a small number
    of cells (measured: 1 in 2000, where an exact cell boundary floors the
    opposite way).  Those cells de-register radar from lidar and are invisible
    in an aggregate statistic.
    """
    src = _src(os.path.join(SEM, "dataset", "nuscenes", "radar.py"))
    assert "astype(np.float32)" in src, \
        "radar.py must project in float32 to match laserscan.py"
    assert "rotation part of a 4x4" in src.lower(), \
        "radar.py must document that velocities are rotated, never translated"
    assert "return vectors_xyz @ T[:3, :3].T" in src, \
        "rotate_vectors must apply the rotation block only (no translation)"
    print("  ok: radar projection mirrors the lidar float32 arithmetic")


def main():
    print("resolve_sensor (no KITTI geometry fallback):")
    check_resolve_sensor()
    print("DROR projection:")
    check_dror_projection()
    print("-dc defaults:")
    check_default_config_anchoring()
    check_default_resolves_from_any_cwd()
    print("misc silent-failure guards:")
    check_proj_mask_and_nclasses()
    print("label space / geometry consistency:")
    check_label_space_consistency()
    print("version key precedence:")
    check_version_precedence()
    print("snowfall evaluation wiring:")
    check_snow_eval_is_wired()
    print("snowfall pipeline guards:")
    check_lidarseg_layout_in_shell_scripts()
    check_no_machine_specific_paths()
    check_parser_requires_both_sidecar_files()
    check_resumable_checkpoint_loads()
    print("radar fusion guards:")
    check_radar_channel_layout()
    check_radar_selection_is_indexed()
    check_radar_is_optional()
    check_radar_channel_is_resolved_from_metadata()
    check_radar_projection_precision()
    print("\nSTATIC GUARDS OK")


if __name__ == "__main__":
    main()
