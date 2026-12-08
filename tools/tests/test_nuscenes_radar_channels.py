#!/usr/bin/env python3
# This file is covered by the LICENSE file in the root of this project.
"""The nuScenes radar rig: five units by default, and the config still wins.

What this test defends
----------------------
nuScenes ships FIVE radar units, and the loader used to read the reference
channel alone (`RADAR_FRONT`), which sees roughly the front hemisphere.  That
failure is invisible: the run trains, the loss falls, and the two radar channels
are simply 1/5 of the radar field.  So the default is now the full rig, and this
file pins three things that can each silently regress:

1. `dataset.nuscenes.parser.Parser` defaults to `nusc_radar.RADAR_CHANNELS` --
   all five, in module order -- and an explicit `radar_channels` in the arch
   config still overrides it (a subset, and a single channel, both).
2. `tools/make_run_configs.py` must put that rig into the generated
   `arch_cfg.yaml`.  The tracked `networks/fourdenoisenet.yml` still lists
   `["RADAR_FRONT"]`, and an explicit config key beats the parser default, so a
   `--radar` nuScenes run built from the tracked config would fuse one unit out
   of five unless the generator overwrites it.  A run built WITHOUT a radar flag
   must keep the tracked config byte-for-byte.
3. The radar normalisation constants in that profile are the ones measured over
   all five channels, not the old front-only pair.  Re-measuring them is
   `tools/compute_dataset_stats.py --radar`, and the numbers below are what it
   printed; a silent revert to the stale pair would mis-scale every radar value.
   With `sensor.radar_norm` (the occupancy mode) the generated run instead gets
   the OCCUPIED-only moments in that block and IDENTITY (0.0, 1.0) constants on
   the two radar channels, because the parser scales those channels itself on
   the merge's occupancy mask; a non-identity pair there would rescale them a
   second time.  Both modes are pinned below: the occupancy block for a
   generated run, and the full-image pair for a profile without `radar_norm`.

Everything runs on the numpy-only interpreter (the torch stub) plus pyyaml.
"""
import json
import os
import subprocess
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C                       # noqa: E402
import test_radar_pipeline as RP          # noqa: E402 - reuse its fixture + parser builder

CONFIGS = os.path.join(C.REPO, "tools", "make_run_configs.py")
PARSER = os.path.join(C.SEMANTIC, "dataset", "nuscenes", "parser.py")
PY = sys.executable
FAILED = []

# Recomputed with
#   tools/compute_dataset_stats.py --dataset /mnt/nuScenes \
#       --data_cfg config/labels/nuscenes-lidarseg.yaml -s train --n 2000 --radar
# over the merged 32x1024 projection of all five channels, empty cells included
# (the parser normalises radar without an occupancy mask).
MEASURED_RADAR = ([0.0442, -0.0002], [0.8169, 0.1073])
# The pair that was measured on RADAR_FRONT alone.  Asserted ABSENT: keeping it
# is exactly the stale-constant regression this file exists to catch.
STALE_RADAR = ([0.0148, 0.0000], [0.4906, 0.0574])
# Occupied-only moments (returns only, empty cells excluded) of the same merged
# five-channel projection, the numbers `sensor.radar_norm` carries: a hit then
# reads ~1 sigma instead of the ~121 sigma a full-image std gives a +/-13 m/s
# return.  `clip` caps the outliers, so no cell can exceed +/-3.
OCCUPANCY_RADAR = ([8.56, -0.040], [7.50, 1.492])
OCCUPANCY_CLIP = 3.0
# The radar channels' own constants once `radar_norm` owns their scaling: the
# identity pair, so the uniform `(x - mean) / std` pass of the whole stack is a
# no-op for them.
IDENTITY_RADAR = ([0.0, 0.0], [1.0, 1.0])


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


def load_radar():
    sys.path.insert(0, C.SEMANTIC)
    from dataset.nuscenes import radar
    return radar


# --------------------------------------------------------------- parser default
def check_parser_default_is_all_five():
    """No `radar_channels` in the sensor dict -> the loader reads all five."""
    radar = load_radar()
    # `_make_parser` copies the tracked arch config, which DOES set the key, so
    # pop it to reach the parser's own default branch.
    parser = _parser_without_channels()
    assert _channels(parser) == list(radar.RADAR_CHANNELS), \
        "default radar_channels is {}, expected the five-unit rig {}".format(
            _channels(parser), list(radar.RADAR_CHANNELS))
    assert len(_channels(parser)) == 5, _channels(parser)
    assert radar.RADAR_REF_CHANNEL in _channels(parser), \
        "the reference channel must stay in the rig"


def _parser_without_channels():
    """Parser built from the tracked arch config with `radar_channels` REMOVED.

    The tracked `networks/fourdenoisenet.yml` sets the key explicitly, so
    removing it is the only way to reach the parser's own default.  The rig
    lives on the `NuScenes` dataset the Parser constructs (parser.py:485), not on
    the `Parser` wrapper, so callers read it off a dataset.
    """
    sys.path.insert(0, C.SEMANTIC)
    sys.path.insert(0, C.TRAIN)
    C.chdir_semantic()
    from dataset.nuscenes.parser import Parser
    data = yaml.safe_load(open(os.path.join(C.REPO, "config", "labels",
                                            "nuscenes-mini.yaml")))
    arch = yaml.safe_load(open(os.path.join(C.REPO, "networks",
                                            "fourdenoisenet.yml")))
    sensor = dict(arch["dataset"]["sensor"])
    sensor.pop("radar_channels", None)
    sensor["use_radar"] = True
    sensor["img_means"] = list(sensor["img_means"]) + [0.0, 0.0]
    sensor["img_stds"] = list(sensor["img_stds"]) + [1.0, 1.0]
    return Parser(root=RP.TMP, train_sequences=["scene-0001"],
                  valid_sequences=["scene-0002"], test_sequences=[],
                  split="valid", labels=data["labels"],
                  color_map=data["color_map"],
                  learning_map=data["learning_map"],
                  learning_map_inv=data["learning_map_inv"],
                  sensor=sensor, max_points=20000, batch_size=1, workers=0,
                  gt=True, files=data["files"])


def _channels(parser):
    """The radar rig the loader actually indexes (`NuScenes.radar_channels`)."""
    return list(parser.valid_dataset.radar_channels)


def check_config_subset_overrides_default():
    """An explicit subset must win, in the order the config gives it."""
    subset = ["RADAR_FRONT", "RADAR_BACK_RIGHT"]
    parser = RP._make_parser(RP.TMP, True, radar_channels=subset)
    assert _channels(parser) == subset, _channels(parser)


def check_single_channel_config_is_honoured():
    """The historical front-only rig is still expressible, and still means one."""
    parser = RP._make_parser(RP.TMP, True,
                             radar_channels=["RADAR_FRONT"])
    assert _channels(parser) == ["RADAR_FRONT"], _channels(parser)


def check_default_is_a_copy_of_the_module_list():
    """Mutating a parser's list must not corrupt the module constant."""
    radar = load_radar()
    before = list(radar.RADAR_CHANNELS)
    parser = _parser_without_channels()
    dataset_channels = parser.valid_dataset.radar_channels
    assert dataset_channels is not radar.RADAR_CHANNELS, \
        "the dataset shares the module's list object; a caller mutating it " \
        "would change the default for every later parser"
    dataset_channels.append("NOT_A_CHANNEL")
    assert list(radar.RADAR_CHANNELS) == before, radar.RADAR_CHANNELS


def check_parser_source_no_longer_defaults_to_the_ref_channel():
    """Static guard on the default expression itself."""
    src = open(PARSER).read()
    start = src.index("self.radar_channels")
    stmt = src[start:start + 200].split("\n\n")[0]
    assert "nusc_radar.RADAR_CHANNELS" in stmt, stmt
    assert "RADAR_REF_CHANNEL]" not in stmt, \
        "the parser still defaults to the single reference channel: " + stmt


# --------------------------------------------------------- generated run config
def run_configs(args, **kwargs):
    return subprocess.run([PY, CONFIGS] + args, capture_output=True, text=True,
                          cwd=C.REPO, **kwargs)


def check_radar_run_writes_the_five_unit_rig(tmpdir):
    """`--radar` must overwrite the tracked front-only list in arch_cfg.yaml."""
    radar = load_radar()
    run = os.path.join(tmpdir, "radar")
    proc = run_configs(["--run", run, "--dataset", "nuscenes", "--radar",
                        "--dataset-root", tmpdir])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    arch = yaml.safe_load(open(os.path.join(run, "arch_cfg.yaml")))
    sensor = arch["dataset"]["sensor"]
    assert sensor["use_radar"] is True, sensor.get("use_radar")
    assert list(sensor["radar_channels"]) == list(radar.RADAR_CHANNELS), \
        "generated arch config reads {}, not the five-unit rig".format(
            list(sensor["radar_channels"]))
    # The channel count and the constants must move together: 5 lidar + 2 radar.
    assert len(sensor["img_means"]) == len(sensor["img_stds"]) == 7, \
        (len(sensor["img_means"]), len(sensor["img_stds"]))
    # Occupancy normalisation is ON in the nuScenes profile, so the radar pair
    # must be the IDENTITY constants: the parser scales those channels on the
    # cells the merge says received a return, and the constants below address
    # the same channels a second time.
    assert list(sensor["img_means"][5:7]) == IDENTITY_RADAR[0], sensor["img_means"]
    assert list(sensor["img_stds"][5:7]) == IDENTITY_RADAR[1], sensor["img_stds"]
    norm = sensor.get("radar_norm")
    assert isinstance(norm, dict), \
        "generated radar arch config has no sensor.radar_norm block: {}".format(
            sorted(sensor))
    assert norm.get("mode") == "occupancy", norm
    assert list(norm["means"]) == OCCUPANCY_RADAR[0], norm
    assert list(norm["stds"]) == OCCUPANCY_RADAR[1], norm
    assert norm.get("clip") == OCCUPANCY_CLIP, norm
    # The five lidar constants are NOT touched by the radar mode.
    assert len(sensor["img_means"][:5]) == 5, sensor["img_means"]
    # run.json is what `pipeline.sh --resume` and later sessions read back.
    with open(os.path.join(run, "run.json")) as fh:
        summary = json.load(fh)
    assert list(summary.get("radar_channels") or []) == list(radar.RADAR_CHANNELS), \
        summary.get("radar_channels")


def check_radar_run_without_radar_norm_keeps_full_image_constants(tmpdir):
    """The legacy mode has to stay byte-for-byte available.

    Older configs and checkpoints carry no `radar_norm`, and the profile pair is
    their only scaling, so a profile WITHOUT the key must still append the
    measured full-image constants -- the identity pair there would leave the
    radar channels un-normalised.
    """
    run = os.path.join(tmpdir, "radar_legacy")
    script = (
        "import os, sys;"
        " sys.path.insert(0, os.path.join('.', 'tools'));"
        " import make_run_configs as M;"
        " M.DATASET_PROFILES['nuscenes'].pop('radar_norm', None);"
        " sys.exit(M.main(sys.argv[1:]))")
    proc = subprocess.run([PY, "-c", script, "--run", run, "--dataset",
                           "nuscenes", "--radar", "--dataset-root", tmpdir],
                          capture_output=True, text=True, cwd=C.REPO)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    sensor = yaml.safe_load(open(os.path.join(run, "arch_cfg.yaml")))[
        "dataset"]["sensor"]
    assert "radar_norm" not in sensor, sensor["radar_norm"]
    assert list(sensor["img_means"][5:7]) == MEASURED_RADAR[0], sensor["img_means"]
    assert list(sensor["img_stds"][5:7]) == MEASURED_RADAR[1], sensor["img_stds"]


def check_radar_end_and_ablations_get_the_same_rig(tmpdir):
    """--radar-end / --radar-empty / --radar-shuffle read the same five units."""
    radar = load_radar()
    for flag in ("--radar-end", "--radar-empty", "--radar-shuffle"):
        run = os.path.join(tmpdir, flag.replace("--", ""))
        args = ["--run", run, "--dataset", "nuscenes", "--dataset-root", tmpdir]
        args += [flag] if flag != "--radar-shuffle" else ["--radar", flag]
        proc = run_configs(args)
        assert proc.returncode == 0, flag + ": " + proc.stdout + proc.stderr
        sensor = yaml.safe_load(open(os.path.join(run, "arch_cfg.yaml")))["dataset"]["sensor"]
        assert list(sensor["radar_channels"]) == list(radar.RADAR_CHANNELS), \
            "{}: {}".format(flag, list(sensor["radar_channels"]))


def check_lidar_only_run_keeps_the_tracked_config(tmpdir):
    """Without a radar flag the generator must not touch `radar_channels`."""
    tracked = yaml.safe_load(open(os.path.join(C.REPO, "networks",
                                               "fourdenoisenet.yml")))
    tracked_list = list(tracked["dataset"]["sensor"]["radar_channels"])
    run = os.path.join(tmpdir, "plain")
    proc = run_configs(["--run", run, "--dataset", "nuscenes",
                        "--dataset-root", tmpdir])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    sensor = yaml.safe_load(open(os.path.join(run, "arch_cfg.yaml")))["dataset"]["sensor"]
    assert sensor.get("use_radar") is False, sensor.get("use_radar")
    assert list(sensor["radar_channels"]) == tracked_list, \
        "a lidar-only run rewrote radar_channels: {} -> {}".format(
            tracked_list, list(sensor["radar_channels"]))
    assert len(sensor["img_means"]) == 5, sensor["img_means"]


def check_truckscenes_rig_is_still_corrected(tmpdir):
    """The channel-rig refactor must not break the TruckScenes family."""
    sys.path.insert(0, C.SEMANTIC)
    from dataset.mantruckscenes import metadata as ts_meta
    run = os.path.join(tmpdir, "mann")
    proc = run_configs(["--run", run, "--dataset", "mantruckscenes",
                        "--dataset-root", tmpdir, "--radar"])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    sensor = yaml.safe_load(open(os.path.join(run, "arch_cfg.yaml")))["dataset"]["sensor"]
    assert list(sensor["radar_channels"]) == list(ts_meta.RADAR_CHANNELS), \
        "{} vs {}".format(list(sensor["radar_channels"]),
                          list(ts_meta.RADAR_CHANNELS))


# ---------------------------------------------------------- profile constants
def check_profile_constants_are_the_measured_pair():
    profile = _profile()
    assert profile["radar_aug"] == MEASURED_RADAR, profile["radar_aug"]
    assert profile["radar_plain"] == MEASURED_RADAR, profile["radar_plain"]
    assert profile["radar_aug"] != STALE_RADAR, \
        "the nuScenes radar constants are back to the front-only pair"
    # Stds must be positive (a 0 std divides by zero) and means finite.
    for pair in (profile["radar_aug"], profile["radar_plain"]):
        assert len(pair) == 2 and len(pair[0]) == 2 and len(pair[1]) == 2, pair
        assert all(s > 0 for s in pair[1]), pair
    # Snowfall synthesises lidar points only, so radar statistics cannot differ
    # between the augmented and the plain pair on nuScenes.
    assert profile["radar_aug"] == profile["radar_plain"]


def check_channels_module_owns_the_nuscenes_rig():
    """The profile must name the module that owns the channel names."""
    profile = _profile()
    assert profile["radar_channels_module"] == "dataset.nuscenes.radar", \
        profile["radar_channels_module"]


def _profile():
    sys.path.insert(0, os.path.join(C.REPO, "tools"))
    import make_run_configs
    return make_run_configs.DATASET_PROFILES["nuscenes"]


def main():
    RP.build_fixture(RP.TMP)
    C.chdir_semantic()
    print("nuScenes radar-channel tests (fixture {})".format(RP.TMP))
    check("parser defaults to all five radar units",
          check_parser_default_is_all_five)
    check("config-provided subset overrides the default",
          check_config_subset_overrides_default)
    check("single-channel config is still honoured",
          check_single_channel_config_is_honoured)
    check("the default is a copy, not the module list",
          check_default_is_a_copy_of_the_module_list)
    check("parser source no longer defaults to RADAR_REF_CHANNEL",
          check_parser_source_no_longer_defaults_to_the_ref_channel)
    tmp = os.path.join(C.WORK, "radar_channels_runs")
    os.makedirs(tmp, exist_ok=True)
    check("--radar writes the five-unit rig + occupancy block",
          lambda: check_radar_run_writes_the_five_unit_rig(tmp))
    check("--radar without radar_norm keeps the full-image constants",
          lambda: check_radar_run_without_radar_norm_keeps_full_image_constants(tmp))
    check("--radar-end/--radar-empty/--radar-shuffle share the rig",
          lambda: check_radar_end_and_ablations_get_the_same_rig(tmp))
    check("lidar-only run keeps the tracked config",
          lambda: check_lidar_only_run_keeps_the_tracked_config(tmp))
    check("TruckScenes rig is still corrected to its metadata",
          lambda: check_truckscenes_rig_is_still_corrected(tmp))
    check("profile radar constants are the all-five measured pair",
          check_profile_constants_are_the_measured_pair)
    check("profile names the module owning the nuScenes rig",
          check_channels_module_owns_the_nuscenes_rig)
    if FAILED:
        print("\nRADAR CHANNEL TESTS FAILED ({}):".format(len(FAILED)))
        for name, msg in FAILED:
            print("  {}: {}".format(name, msg))
        return 1
    print("\nRADAR CHANNEL TESTS OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
