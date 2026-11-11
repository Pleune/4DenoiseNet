#!/usr/bin/env python3
"""The synthetic-snowfall sidecar must round-trip bit-exactly.

This test exists because the losslessness claim in tools/snowfall_sidecar.py is
an *arithmetic* claim about what augment() does, and arithmetic claims that are
only reasoned about are the ones that turn out false.  So it runs the real
simulator and compares bytes.

Two tiers:

* **synthetic** (always runs): a small cloud with a handful of rings, put through
  the real ``augment()`` with a small particle disk, then through
  write()/read().  Fast and dependency-light.
* **real scan** (only when the vendored simulator's own dependencies --
  scikit-learn/tqdm/matplotlib -- are importable, and a real nuScenes keyframe is
  present): the same check on an actual 34 720-point scan, which is the case the
  synthetic cloud cannot exercise (1085 points per ring, real intensity
  distribution, real ground plane).

The test also asserts the two properties the sidecar *depends* on, so that if a
future edit to the vendored simulator breaks them we find out here rather than
by silently writing a corrupt dataset:

1. ``augment()``'s output is a subsequence of its (channel-sorted) input;
2. output intensities are integers in [0, 255];
3. it overwrites the channel column with its 0/1/2 label -- the fact that makes
   the channel a *label* rather than a ring in the augmented cloud.
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import REPO  # noqa: E402

sys.path.insert(0, os.path.join(REPO, "tools"))
sys.path.insert(0, os.path.join(REPO, "third_party", "LiDAR_snow_sim"))
sys.path.insert(0, os.path.join(REPO, "third_party"))

import snowfall_sidecar  # noqa: E402

SENSOR_YAML = os.path.join(REPO, "config", "snowfall", "sensor_calib_hdl32.yaml")


def _simulator_available():
    try:
        import sklearn        # noqa: F401
        import tqdm           # noqa: F401
        import matplotlib     # noqa: F401
        import snowfall.simulation  # noqa: F401
    except ImportError as error:
        print(f"  SKIP: simulator dependencies missing ({error})")
        return False
    return True


def _make_particles(n_rings, rng, rate=1.0, velocity=2.0):
    """A deterministic particle disk for the given snowfall rate."""
    from snowfall.sampling import compute_occupancy, snowfall_rate_to_rainfall_rate, dart_throwing
    occupancy = compute_occupancy(rate, velocity)
    rainfall = snowfall_rate_to_rainfall_rate(rate, velocity)
    return dart_throwing(occupancy_ratio=occupancy, precipitation_rate=rainfall,
                         R_0=60.0, rng=rng, distribution='gunn')


def _n_lasers():
    """augment() always loops over every laser in the sensor yaml (32 here),
    even for channels that carry no points in a given scan, so that many
    particle files must exist."""
    import yaml
    with open(SENSOR_YAML) as handle:
        return int(yaml.safe_load(handle)["num_lasers"])


def _prepare_prefix(tmpdir, particles):
    """Stage the per-channel particle files augment() looks for.

    All files hold the same disk: process_single_channel picks a file by
    ``order[channel]`` and augment() shuffles ``order`` itself when
    ``shuffle=True``, so per-channel variety is not required (and using one
    disk keeps the test deterministic).
    """
    prefix = "test_rate1"
    root = os.path.join(tmpdir, "particles")
    os.makedirs(os.path.join(root, "training", "snowflakes", "npy"), exist_ok=True)
    for index in range(_n_lasers()):
        np.save(os.path.join(root, "training", "snowflakes", "npy",
                             f"{prefix}_{index + 1}.npy"), particles)
    return root, prefix


def _synthetic_scan(n_rings=32, per_ring=60, rng=None):
    """A cloud shaped like a LiDAR sweep: (x, y, z, intensity, ring).

    Deliberately shaped after the real thing, because both of the code paths we
    need to exercise are sensitive to the input:

    * the low beams are flattened onto a plane 1.8 m below the sensor, so that
      ``calculate_plane``/``estimate_laser_parameters`` see an actual ground
      and the fitted noise threshold is meaningful.  A cloud where every beam
      sits on a pure sphere makes the fitted threshold degenerate and the
      simulator attenuates nothing (measured: 0 attenuated, 152 replaced);
    * intensities are drawn from an exponential with mean 18, matching the real
      distribution (real nuScenes keyframe: mean 17.7, median 12) rather than
      being uniform in [1, 255].  Uniform MAX intensity is the other degenerate
      case, because a point already at the ceiling cannot be attenuated
      downward (measured: 0 attenuated).
    """
    rng = rng or np.random.default_rng(7)
    azimuth = np.linspace(-np.pi, np.pi, per_ring, endpoint=False)
    elevation = np.radians(-30.67 + 1.33333 * np.arange(n_rings))
    rows = []
    for ring, elev in enumerate(elevation):
        distance = rng.uniform(3.0, 60.0, per_ring)
        x = distance * np.cos(elev) * np.cos(azimuth)
        y = distance * np.cos(elev) * np.sin(azimuth)
        z = distance * np.sin(elev)
        low = elev < -0.10
        z = np.where(low, -1.8 + 0.02 * rng.standard_normal(per_ring), z)
        distance = np.sqrt(x ** 2 + y ** 2 + z ** 2)
        intensity = rng.exponential(18.0, per_ring)
        rows.append(np.column_stack(
            (x, y, z, intensity, np.full(per_ring, ring, dtype=float))))
    scan = np.concatenate(rows).astype(np.float32)
    scan[:, 3] = np.clip(np.round(scan[:, 3]), 0, 255)
    return scan


def check_synthetic(tmpdir):
    import snowfall.simulation as sim

    sim.set_sensor_calibration(sensor_yaml=SENSOR_YAML)

    scan = _synthetic_scan()
    rng = np.random.default_rng(11)
    particles = _make_particles(_n_lasers(), rng)
    assert particles.shape[0] > 20, f"particle disk too small: {particles.shape}"
    root, prefix = _prepare_prefix(tmpdir, particles)

    original = scan[np.argsort(scan[:, 4])]
    stats, augmented = sim.augment(pc=original.copy(), particle_file_prefix=prefix,
                                   beam_divergence=float(np.degrees(3e-3)),
                                   shuffle=True, show_progressbar=False,
                                   only_camera_fov=False, noise_floor=0.7,
                                   root_path=root)
    print(f"  synthetic: {len(original)} -> {len(augmented)} pts, stats={stats}")

    # --- properties the sidecar depends on -------------------------------
    labels = augmented[:, 4]
    assert set(np.unique(labels)).issubset({0.0, 1.0, 2.0}), \
        f"channel column is not a 0/1/2 label: {np.unique(labels)}"
    intensities = augmented[:, 3]
    assert np.all(intensities == np.round(intensities)), "non-integer intensities"
    assert intensities.min() >= 0 and intensities.max() <= 255, \
        f"intensity out of uint8 range: [{intensities.min()}, {intensities.max()}]"

    path = os.path.join(tmpdir, "synthetic.snow.npz")
    snowfall_sidecar.write(path, original, augmented)
    restored = snowfall_sidecar.read(original, path)
    assert restored.shape == augmented.shape, \
        f"shape mismatch: {restored.shape} vs {augmented.shape}"
    assert np.array_equal(restored, augmented), "synthetic round trip is not bit-exact"

    info = snowfall_sidecar.summary(path)
    assert info["n_input"] == len(original)
    assert info["n_output"] == len(augmented)
    assert info["unaffected"] + info["attenuated"] + info["replaced"] == len(augmented)
    assert info["replaced"] > 0, (
        "no point was replaced by a snowflake, so the replaced-coordinate path "
        "(the only part that stores xyz) was never exercised")
    assert info["attenuated"] > 0, "no point was attenuated"
    size = os.path.getsize(path)
    full = augmented.nbytes
    print(f"  sidecar {size} B vs full float32 copy {full} B "
          f"({100 * size / full:.1f} %)")
    return info


def check_real_scan(tmpdir):
    """The same round trip on a real nuScenes keyframe, when available."""
    import json
    import glob
    import snowfall.simulation as sim

    root = os.environ.get("FOURDENOISE_NUSCENES")
    candidates = [root] if root else [
        os.path.expanduser("~/data/nuscenes"),
        "/run/media/mitch/27e83304-4ef3-4872-8c47-bab789fc814c/nuScenes",
    ]
    base = next((c for c in candidates if c and os.path.isdir(c)), None)
    if base is None:
        print("  SKIP: no nuScenes download found")
        return None
    index = os.path.join(base, "v1.0-trainval", "sample_data.json")
    if not os.path.isfile(index):
        print(f"  SKIP: {index} missing")
        return None

    with open(index) as handle:
        entries = json.load(handle)
    scan = None
    for entry in entries:
        if not entry["is_key_frame"] or not entry["filename"].startswith("samples/LIDAR_TOP"):
            continue
        candidate = os.path.join(base, entry["filename"])
        if os.path.isfile(candidate):
            scan = candidate
            break
    if scan is None:
        print("  SKIP: no extracted LIDAR_TOP keyframe")
        return None

    sim.set_sensor_calibration(sensor_yaml=SENSOR_YAML)
    raw = np.fromfile(scan, dtype=np.float32).reshape(-1, 5)
    rng = np.random.default_rng(11)
    particles = _make_particles(_n_lasers(), rng)
    particles_root, prefix = _prepare_prefix(tmpdir, particles)

    original = raw[np.argsort(raw[:, 4])]
    _, augmented = sim.augment(pc=original.copy(), particle_file_prefix=prefix,
                               beam_divergence=float(np.degrees(3e-3)),
                               shuffle=False, show_progressbar=False,
                               only_camera_fov=False, noise_floor=0.7,
                               root_path=particles_root)

    path = os.path.join(tmpdir, "real.snow.npz")
    snowfall_sidecar.write(path, original, augmented)
    restored = snowfall_sidecar.read(original, path)
    assert np.array_equal(restored, augmented), "real-scan round trip is not bit-exact"

    info = snowfall_sidecar.summary(path)
    size = os.path.getsize(path)
    print(f"  real: {len(original)} -> {len(augmented)} pts "
          f"(unaffected={info['unaffected']} attenuated={info['attenuated']} "
          f"replaced={info['replaced']})")
    print(f"  sidecar {size} B vs full float32 copy {augmented.nbytes} B "
          f"({100 * size / augmented.nbytes:.1f} %)")
    assert info["replaced"] > 0, "no replacements on the real scan"
    assert size < augmented.nbytes / 2, (
        "sidecar is not meaningfully smaller than a full copy "
        f"({size} vs {augmented.nbytes})")
    return info


def main():
    if not os.path.isfile(SENSOR_YAML):
        print(f"FAIL: {SENSOR_YAML} missing; run tools/make_sensor_calib.py")
        return 2
    if not _simulator_available():
        print("FAIL: the snowfall simulator cannot be imported")
        return 2

    with tempfile.TemporaryDirectory(prefix="snowfall_sidecar_") as tmpdir:
        print("sidecar round trip, synthetic cloud")
        check_synthetic(tmpdir)
        print("sidecar round trip, real nuScenes keyframe")
        check_real_scan(tmpdir)

    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
