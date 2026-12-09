#!/usr/bin/env python3
"""--seed wiring: numpy's global seeding lives on ``numpy.random``.

``train.py`` seeds random/numpy/torch immediately before the model is built.
The numpy line reached for a top-level ``np.seed(...)``, which numpy 2 removed,
so every run with ``--seed`` died before the first batch with::

    AttributeError: module 'numpy' has no attribute 'seed'

The global seeding entry point is ``numpy.random.seed`` (it re-seeds the legacy
``RandomState`` the module-level ``np.random.rand/randn/shuffle`` draw from), so
the check is two-sided:

* the API -- ``numpy.random.seed`` is callable and is what actually drives the
  global stream; on this interpreter ``numpy`` has no top-level ``seed`` at all.
* the call site -- train.py's seeding block uses the attribute chain
  ``numpy_module.random.seed(FLAGS.seed`` and never ``numpy_module.seed(``, while
  ``random.seed`` and ``torch.manual_seed`` stay as they were, and all three run
  before ``params = NN(nclasses, ARCH)``.
* behaviour -- the block is extracted with ast and executed against a stub
  namespace (no torch, no cv2, no dataset, no GPU): the same seed reproduces
  ``np.random.rand`` and a different seed does not, and the fake torch records
  ``manual_seed(seed)``.

train.py cannot be imported here -- it star-imports modules/trainer.py, which
needs cv2 -- so the block is pulled out structurally, exactly like
test_mini_chunk.py does for trainer.py's pure helpers.
"""
import ast
import os
import sys
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import SEMANTIC  # noqa: E402

TRAIN = os.path.join(SEMANTIC, "train.py")
SEED_MODEL_LINE = "params = NN(nclasses, ARCH)"


def seed_block():
    """The ``if FLAGS.seed is not None:`` statement from train.py."""
    tree = ast.parse(open(TRAIN).read())
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if (isinstance(test, ast.Compare) and isinstance(test.left, ast.Attribute)
                and test.left.attr == "seed"
                and isinstance(test.left.value, ast.Name)
                and test.left.value.id == "FLAGS"):
            return node
    raise AssertionError("train.py has no `if FLAGS.seed is not None` block")


def dotted(node):
    """`numpy_module.random.seed` for that Call's callee, else None."""
    parts = []
    func = node.func
    while isinstance(func, ast.Attribute):
        parts.append(func.attr)
        func = func.value
    if not isinstance(func, ast.Name):
        return None
    parts.append(func.id)
    return ".".join(reversed(parts))


def seeding_calls(block):
    """Every call in the block whose callee ends in `seed`/`manual_seed`."""
    found = []
    for node in ast.walk(block):
        if isinstance(node, ast.Call):
            name = dotted(node)
            if name and name.split(".")[-1] in ("seed", "manual_seed"):
                found.append(name)
    return found


def run_block(seed):
    """Execute the extracted block in a stub namespace; return (draws, torch).

    The block reads numpy via ``globals().get("np")`` -- that is how it survives
    the trainer star-import -- so the namespace below stands in for train.py's
    module globals.
    """
    torch = types.SimpleNamespace(seeded=[])
    torch.manual_seed = lambda value: torch.seeded.append(value)
    ns = {"np": np, "random": __import__("random"), "torch": torch,
          "FLAGS": types.SimpleNamespace(seed=seed), "print": lambda *a: None}
    exec(compile(ast.Module(body=[seed_block()], type_ignores=[]),
                 TRAIN, "exec"), ns)
    # np.random.rand reads the global legacy RandomState that np.random.seed sets.
    return list(np.random.rand(6)), torch


def check_api():
    assert callable(np.random.seed), "numpy.random.seed must be the seeding entry point"
    # numpy 2 dropped the top-level alias; on a numpy 1 interpreter the buggy
    # line would have worked, so this is reported rather than asserted.  The
    # call-site check below is what pins the correct API either way.
    print("  numpy %s: top-level numpy.seed present: %s, numpy.random.seed: callable"
          % (np.__version__, hasattr(np, "seed")))
    np.random.seed(7)
    first = np.random.rand(4)
    np.random.seed(7)
    again = np.random.rand(4)
    assert float(np.abs(first - again).max()) == 0.0, (first, again)
    np.random.seed(8)
    other = np.random.rand(4)
    assert float(np.abs(first - other).max()) > 0.0, (first, other)
    print("  ok: numpy.random.seed drives the global stream (same seed -> same draws)")


def check_call_site():
    src = open(TRAIN).read()
    assert "numpy_module.random.seed(FLAGS.seed)" in src, \
        "numpy must be seeded through numpy.random.seed"
    assert "numpy_module.seed(FLAGS.seed)" not in src, \
        "numpy_module.seed(...) is the removed numpy-1 alias -> AttributeError"
    block = seed_block()
    calls = sorted(set(seeding_calls(block)))
    print("  seeding calls:", calls)
    assert calls == sorted(["random.seed", "numpy_module.random.seed",
                            "torch.manual_seed"]), calls
    # All three must precede the model construction, so the head init and the
    # parser/augmentation streams built afterwards are reproducible.
    # Line numbers, not just the substring: the NN(...) line must be downstream.
    nn_line = next(i for i, line in enumerate(src.splitlines(), 1)
                   if SEED_MODEL_LINE in line)
    assert block.lineno < nn_line, (block.lineno, nn_line)
    print("  ok: block at train.py:%d precedes NN(...) at train.py:%d"
          % (block.lineno, nn_line))


def check_block_runs():
    draws_a, torch_a = run_block(1234)
    draws_b, _ = run_block(1234)
    assert draws_a == draws_b, (draws_a, draws_b)
    draws_c, _ = run_block(9999)
    assert draws_a != draws_c, (draws_a, draws_c)
    assert torch_a.seeded == [1234], torch_a.seeded
    print("  ok: extracted block seeds numpy+torch (reproducible, torch.manual_seed(1234))")


def main():
    print("--seed: numpy seeding under numpy.random.seed, ordering, block behaviour")
    check_api()
    check_call_site()
    check_block_runs()
    print("OK: --seed uses numpy.random.seed, seeds before the model is built, "
          "and reproduces the global stream (no torch, no GPU, no dataset)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
