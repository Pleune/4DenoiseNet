#!/usr/bin/env python3
"""Run the whole nuScenes migration test suite.

Usage
-----
  # with the repo's nix python (numpy/pyyaml), from anywhere:
  nix run --impure --expr '...'  # or simply:
  PY=/nix/store/...-python3-3.12.14-env/bin/python3
  $PY tools/tests/run_all.py

  # a subset:
  $PY tools/tests/run_all.py encoding infer_roundtrip

Tests are independent; each prints its own assertions and ends with an "OK" line.
Everything is written under $FOURDENOISE_TESTDIR (default
/tmp/fourdenoise_nusc_tests) so a run never touches the repo's real configs or
your nuScenes download.
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
WORK = os.environ.get("FOURDENOISE_TESTDIR", "/tmp/fourdenoise_nusc_tests")
SYNTH = os.path.join(WORK, "synth")

TESTS = [
    ("encoding", "test_encoding_contract.py"),
    ("infer_roundtrip", "test_infer_roundtrip.py"),
    ("train_wiring", "test_train_wiring.py"),
    ("dror_regression", "test_dror_regression.py"),
    ("dror_and_weather", "test_dror_and_weather.py"),
    ("dror_semantics", "test_dror_semantics.py"),
    ("static_guards", "test_static_guards.py"),
    # Needs the snowfall simulator's own dependencies (scikit-learn/tqdm/
    # matplotlib), i.e. the /tmp/pyenv-snow interpreter rather than the
    # numpy-only one; see the test header.
    ("snowfall_sidecar", "test_snowfall_sidecar.py"),
    # Pure-numpy: builds sidecars by hand (no simulator), so it runs in the
    # numpy-only interpreter.  Covers dataset/nuscenes/sidecar.py + the parser
    # integration that makes snow reach the training labels as xentropy 3.
    ("snowfall_dataset", "test_snowfall_dataset.py"),
    # Runs against the REAL download and SKIPS (exit 0) when it is absent; the
    # other tests all run on the synthetic fixture, which is what let the
    # path-reconstruction bug hide.  Override the location with
    # FOURDENOISE_NUSCENES=/path/to/nuScenes.
    ("real_data", "test_real_data.py"),
]


def make_fixture():
    script = os.path.join(REPO, "tools", "make_synthetic_nuscenes.py")
    # scene index 0 gets the SYNTHETIC-ONLY snow description so the snow code
    # path stays reachable in tests: real nuScenes-lidarseg has zero snow scenes
    # (0 of 850 scene.json descriptions mention snow).  Everything else uses
    # descriptions that actually occur (rain/clear traffic summaries).
    subprocess.run([sys.executable, script,
                    "--out", SYNTH, "--version", "v1.0-mini",
                    "--scenes", "4", "--frames", "3", "--points", "5000",
                    "--synthetic-snow-scene", "0"],
                   check=True, capture_output=True, text=True)


def _require_deps():
    """Fail early with a useful message: the repo's bare shell has no python3
    at all, and a python without numpy/pyyaml cannot run these tests."""
    missing = []
    for mod in ("numpy", "yaml"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        print("Missing dependency: %s" % ", ".join(missing))
        print("Use the environment from flake.nix, or a python that has them, e.g.:")
        print("  PY=/nix/store/ghnwx7w1ma6ar6kpwsgva7ksbyfq221q-python3-3.12.14-env/bin/python3")
        print("  $PY tools/tests/run_all.py")
        return False
    return True


def main(argv):
    if not _require_deps():
        return 2
    wanted = argv or [name for name, _ in TESTS]
    unknown = [w for w in wanted if w not in dict(
        (n, f) for n, f in TESTS)]
    if unknown:
        print("unknown test(s): %s" % ", ".join(unknown))
        print("available: %s" % ", ".join(n for n, _ in TESTS))
        return 2

    print("work dir   :", WORK)
    print("interpreter:", sys.executable)
    make_fixture()

    results = []
    for name, script in TESTS:
        if name not in wanted:
            continue
        path = os.path.join(HERE, script)
        t0 = time.time()
        proc = subprocess.run([sys.executable, path], cwd=HERE,
                              capture_output=True, text=True)
        dt = time.time() - t0
        ok = proc.returncode == 0
        results.append((name, ok, dt))
        print("\n" + "=" * 72)
        print("%-18s %s  (%.1fs)" % (name, "PASS" if ok else "FAIL", dt))
        print("=" * 72)
        out = (proc.stdout or "") + (proc.stderr or "")
        # keep the tail: the assertions and the summary live at the end
        print("\n".join(out.strip().splitlines()[-25:]))

    print("\n" + "=" * 72)
    print("SUMMARY")
    print("=" * 72)
    for name, ok, dt in results:
        print("  %-18s %-4s %6.1fs" % (name, "PASS" if ok else "FAIL", dt))
    failed = [n for n, ok, _ in results if not ok]
    print("\n%d/%d passed" % (len(results) - len(failed), len(results)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
