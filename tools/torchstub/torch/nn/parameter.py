"""`torch.nn.parameter` shim (test-only stub).

`modules/FourDenoiseNet.py` does ``from torch.nn.parameter import Parameter``,
so the attribute has to exist as a real submodule for the stub to import the
module at all.  The implementation lives in ``torch/nn/__init__.py``; this file
only re-exports it so the two import paths resolve to the SAME class.
"""
from . import Parameter  # noqa: F401
