#!/usr/bin/env python3
"""Build and cache the snowflake particle disks the simulator samples from.

``augment()`` reads one file per LiDAR channel, named
``<prefix>_<n>.npy`` (n = 1..num_lasers), each holding an ``(N, 3)`` array of
``(x, y, radius)`` disks in metres (see
``third_party/LiDAR_snow_sim/snowfall/simulation.py`` ``get_occlusions``).

Two things are deliberate here:

**One independent disk per channel, not one disk reused 32 times.**  The same
disk in every channel would put the same snowflakes at the same azimuth in every
ring, producing vertical streaks that no real snowfall has.  Upstream got
variety by shuffling channel -> disk with the global ``random`` module while
shipping one disk per *laser*; that ordering is unseeded unless the caller seeds
``random``, so it is not reproducible.  Generating 32 independent disks and
asking for ``shuffle=False`` gives the same variety with a fixed mapping.

**One disk per (snowfall_rate, terminal_velocity) pair, cached on disk.**  The
disk depends only on the occupancy ratio and the precipitation rate, so the five
(rate, velocity) combinations the upstream ``precompute.py`` uses
(``SNOWFALL_RATES = [0.5, 1.0, 2.0, 2.5, 1.5]`` mm/h with
``TERMINAL_VELOCITIES = [2.0, 1.6, 2.0, 1.6, 0.6]`` m/s) are built once and
reused across every scan, which is what makes a dataset pass affordable: the
disks take seconds to minutes to build, while the per-scan simulation takes
seconds *per scan*.
"""

import argparse
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SENSOR_YAML = os.path.join(REPO, "config", "snowfall", "sensor_calib_hdl32.yaml")
DEFAULT_CACHE = os.path.join(REPO, "tools", ".cache", "snowfall_particles")

# Make the vendored simulator importable however this module is used (imported
# from another tool, or run as a script).
for _path in (os.path.join(REPO, "third_party", "LiDAR_snow_sim"),
              os.path.join(REPO, "third_party")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

# The five combinations upstream's precompute.py sweeps, kept verbatim so our
# augmented data is comparable with the published SeeingThroughFog simulation.
SNOWFALL_RATES = [0.5, 1.0, 2.0, 2.5, 1.5]        # mm/h
TERMINAL_VELOCITIES = [2.0, 1.6, 2.0, 1.6, 0.6]   # m/s

# Convenience buckets for reporting, following the upstream docstring
# ("0 - 1 light snow, 1 - 2.5 moderate snow, > 2.5 heavy snow").
RATE_BUCKETS = [(0.0, 1.0, "light"), (1.0, 2.5, "moderate"), (2.5, float("inf"), "heavy")]


def bucket_of(rate):
    for low, high, name in RATE_BUCKETS:
        if low <= rate < high:
            return name
    return "unknown"


def n_lasers(sensor_yaml=SENSOR_YAML):
    import yaml
    with open(sensor_yaml) as handle:
        return int(yaml.safe_load(handle)["num_lasers"])


def combo_name(snowfall_rate, terminal_velocity, distribution):
    """Directory name for one (rate, velocity, distribution) particle set.

    Matches upstream's file prefix convention
    (``f'{mode}_{rainfall_rate}_{occupancy_ratio}'``) so the on-disk names are
    recognisable to anyone who knows the original tool, and additionally carries
    the snowfall rate and velocity that generated them.
    """
    from snowfall.sampling import compute_occupancy, snowfall_rate_to_rainfall_rate
    occupancy = compute_occupancy(snowfall_rate, terminal_velocity)
    rainfall = snowfall_rate_to_rainfall_rate(snowfall_rate, terminal_velocity)
    return f"{distribution}_rate{snowfall_rate}_v{terminal_velocity}_rain{rainfall:.6g}_occ{occupancy:.6g}"


def build_combo(snowfall_rate, terminal_velocity, distribution="gunn",
                R_0=80.0, seed=42, verbose=False, num_lasers=None):
    """Return ``{channel_index: disk}`` for one precipitation setting.

    ``num_lasers`` overrides the beam count read from ``SENSOR_YAML``; pass it
    for a lidar whose channel axis is not the HDL-32's 32 beams (MAN
    TruckScenes roof lidars have ~40 elevation lines, see
    ``tools/make_snowfall_truckscenes.py``).
    """
    from snowfall.sampling import compute_occupancy, snowfall_rate_to_rainfall_rate, dart_throwing

    occupancy = compute_occupancy(snowfall_rate, terminal_velocity)
    rainfall = snowfall_rate_to_rainfall_rate(snowfall_rate, terminal_velocity)
    beams = int(num_lasers) if num_lasers is not None else n_lasers()
    disks = {}
    for index in range(beams):
        # Seed per channel so the set is reproducible and each channel differs.
        rng = np.random.default_rng(seed + index)
        disks[index] = dart_throwing(occupancy_ratio=occupancy,
                                     precipitation_rate=rainfall,
                                     R_0=R_0, rng=rng, distribution=distribution)
        if verbose:
            print(f"    channel {index:2d}: {len(disks[index])} disks, "
                  f"mean radius {disks[index][:, 2].mean() * 1000:.3f} mm")
    return disks, occupancy, rainfall


def cached_num_lasers(combo_dir):
    """Beam count recorded in a combo's COMPLETE marker (None if absent)."""
    marker = os.path.join(combo_dir, "COMPLETE")
    try:
        with open(marker) as handle:
            for line in handle:
                if line.startswith("num_lasers="):
                    return int(line.split("=", 1)[1])
    except (OSError, ValueError):
        return None
    return None


def cache_combo(snowfall_rate, terminal_velocity, distribution="gunn",
                cache_dir=DEFAULT_CACHE, seed=42, force=False, verbose=False,
                num_lasers=None):
    """Materialise one combo as ``<cache>/<combo>/<1..num_lasers>.npy``.

    Returns ``(combo_dir, prefix, occupancy, rainfall)``.  ``augment()`` looks
    for ``<root_path>/training/snowflakes/npy/<prefix>_<n>.npy``, so the layout
    below mirrors that: ``<cache>/<combo>/`` maps onto that search path.
    """
    name = combo_name(snowfall_rate, terminal_velocity, distribution)
    combo_dir = os.path.join(cache_dir, name)
    npy_dir = os.path.join(combo_dir, "training", "snowflakes", "npy")
    complete = os.path.isfile(os.path.join(combo_dir, "COMPLETE"))

    if complete and not force:
        from snowfall.sampling import compute_occupancy, snowfall_rate_to_rainfall_rate
        if num_lasers is not None and cached_num_lasers(combo_dir) != int(num_lasers):
            # A cache built for a different beam count cannot serve this run:
            # augment() loads `<prefix>_<channel + 1>.npy` for every channel it
            # sees, so a stale set would either crash mid-scan or silently reuse
            # particle disks sized for another sensor.  Rebuild it.
            print(f"  stale ({cached_num_lasers(combo_dir)} lasers, need "
                  f"{num_lasers}): {name}")
            force = True
    if complete and not force:
        if verbose:
            print(f"  cached: {name}")
        return combo_dir, name, compute_occupancy(snowfall_rate, terminal_velocity), \
            snowfall_rate_to_rainfall_rate(snowfall_rate, terminal_velocity)

    os.makedirs(npy_dir, exist_ok=True)
    print(f"  building: {name}")
    disks, occupancy, rainfall = build_combo(snowfall_rate, terminal_velocity,
                                            distribution=distribution, seed=seed,
                                            verbose=verbose, num_lasers=num_lasers)
    for index, disk in disks.items():
        np.save(os.path.join(npy_dir, f"{name}_{index + 1}.npy"), disk)
    # Written last so an interrupted build is not mistaken for a complete one.
    with open(os.path.join(combo_dir, "COMPLETE"), "w") as handle:
        handle.write(f"snowfall_rate={snowfall_rate}\n"
                     f"terminal_velocity={terminal_velocity}\n"
                     f"distribution={distribution}\n"
                     f"R_0=80.0\n"
                     f"seed={seed}\n"
                     f"num_lasers={len(disks)}\n")
    return combo_dir, name, occupancy, rainfall


def ensure_all(cache_dir=DEFAULT_CACHE, seed=42, force=False, verbose=False,
               num_lasers=None):
    """Build every combo and return ``[(rate, velocity, prefix, dir), ...]``."""
    out = []
    for snowfall_rate, terminal_velocity in zip(SNOWFALL_RATES, TERMINAL_VELOCITIES):
        combo_dir, prefix, occupancy, rainfall = cache_combo(
            snowfall_rate, terminal_velocity, cache_dir=cache_dir, seed=seed,
            force=force, verbose=verbose, num_lasers=num_lasers)
        out.append({"snowfall_rate": snowfall_rate, "terminal_velocity": terminal_velocity,
                    "prefix": prefix, "root_path": combo_dir,
                    "occupancy": occupancy, "rainfall_rate": rainfall,
                    "bucket": bucket_of(snowfall_rate)})
    return out


def pick(combos, snowfall_rate, terminal_velocity):
    """The cached combo matching an exact (rate, velocity) pair."""
    for combo in combos:
        if combo["snowfall_rate"] == snowfall_rate and combo["terminal_velocity"] == terminal_velocity:
            return combo
    raise KeyError(f"no cached combo for rate={snowfall_rate} v={terminal_velocity}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true", help="rebuild even if cached")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    combos = ensure_all(cache_dir=args.cache_dir, seed=args.seed, force=args.force,
                        verbose=args.verbose)
    total = 0
    for combo in combos:
        npy_dir = os.path.join(combo["root_path"], "training", "snowflakes", "npy")
        files = sorted(f for f in os.listdir(npy_dir) if f.endswith(".npy"))
        bytes_here = sum(os.path.getsize(os.path.join(npy_dir, f)) for f in files)
        total += bytes_here
        print(f"  {combo['bucket']:8s} {combo['snowfall_rate']:.1f} mm/h "
              f"v={combo['terminal_velocity']:.1f} m/s: {len(files)} disks, "
              f"{bytes_here / 1e6:.1f} MB")
    print(f"total {total / 1e6:.1f} MB under {args.cache_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
