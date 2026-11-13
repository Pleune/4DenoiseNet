"""`torch.nn.init` shim (test-only stub).

The real initialisers only need to leave the parameter array in a sane range so
the network runs; exact Kaiming statistics are irrelevant to these tests.

Callers pass either a live ``Parameter`` or a raw tensor, so every entry point
unwraps through :func:`_arr` rather than assuming one of the two.
"""
import math

import numpy as _np

from .. import _T


def _arr(t):
    """The underlying ndarray of a Parameter, a _T tensor, or an array."""
    if isinstance(t, _T):
        return t.array
    data = getattr(t, "data", None)
    if isinstance(data, _np.ndarray):
        return data
    if isinstance(t, _np.ndarray):
        return t
    raise TypeError("cannot initialise {!r}".format(type(t)))


def kaiming_uniform_(tensor, a=0.0, **kwargs):
    data = _arr(tensor)
    fan_in = data.shape[0] if data.ndim else 1
    bound = math.sqrt(6.0 / ((1 + a * a) * max(fan_in, 1)))
    data[...] = _np.random.uniform(-bound, bound, data.shape).astype(data.dtype)
    return tensor


def xavier_uniform_(tensor, **kwargs):
    data = _arr(tensor)
    fan_in = data.shape[0] if data.ndim else 1
    fan_out = data.shape[1] if data.ndim > 1 else 1
    bound = math.sqrt(6.0 / max(fan_in + fan_out, 1))
    data[...] = _np.random.uniform(-bound, bound, data.shape).astype(data.dtype)
    return tensor


def constant_(tensor, val):
    data = _arr(tensor)
    data[...] = val
    return tensor


def zeros_(tensor):
    return constant_(tensor, 0.0)


def ones_(tensor):
    return constant_(tensor, 1.0)


def normal_(tensor, mean=0.0, std=1.0):
    data = _arr(tensor)
    data[...] = _np.random.normal(mean, std, data.shape).astype(data.dtype)
    return tensor


def uniform_(tensor, a=0.0, b=1.0):
    data = _arr(tensor)
    data[...] = _np.random.uniform(a, b, data.shape).astype(data.dtype)
    return tensor
