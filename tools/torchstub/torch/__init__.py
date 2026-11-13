#!/usr/bin/env python3
"""A numpy-backed stand-in for the small slice of `torch` this repo uses.

Why this exists
---------------
`torch` (and especially the XPU build in flake.nix) is a heavy dependency, so
the nuScenes migration's validation had to run without it.  This module provides
just enough of the torch API that `common/laserscan.py`, the nuScenes parser,
`modules/ioueval.py`, `modules/trainer.py` and `DROR_infer.py` touch, so the
test suite can run on a plain `numpy`+`pyyaml` interpreter.

It is TEST-ONLY scaffolding: it deliberately wraps numpy arrays instead of
subclassing `np.ndarray` (an ndarray subclass lets numpy's operators win over
`__add__`/`__radd__` and silently corrupts expressions such as
`x + 2.0 * z * b`).  Real training must use real torch.

Usage
-----
  PYTHONPATH=tools/torchstub:networks/train python3 tools/tests/run_all.py

Known cosmetic artefact: `torch.optim` optimizers print as
`torch.Tensor(array([...]))`.
"""
import numpy as _np

__all__ = ["Tensor", "tensor", "from_numpy", "zeros", "ones", "full", "arange",
           "cat", "stack", "where", "unique", "count_nonzero", "swapaxes",
           "swapdims", "transpose", "linalg", "nn", "optim", "utils", "device",
           "cuda", "xpu", "long", "float32", "float64", "int32", "int64",
           "uint8", "bool", "set_grad_enabled", "no_grad", "is_grad_enabled"]


class _Device(object):
    def __init__(self, name="cpu", index=None):
        self.type = str(name).split(":")[0]
        self.index = index

    def __str__(self):
        return self.type if self.index is None else "%s:%d" % (self.type, self.index)

    def __repr__(self):
        return "device(type='%s')" % self.type

    def __eq__(self, other):
        return str(self) == str(other)


class _Cuda(object):
    @staticmethod
    def is_available():
        return False

    @staticmethod
    def synchronize():
        pass

    @staticmethod
    def empty_cache():
        pass

    @staticmethod
    def current_device():
        return 0


class _Xpu(object):
    @staticmethod
    def is_available():
        return False

    @staticmethod
    def synchronize():
        pass

    @staticmethod
    def empty_cache():
        pass

    @staticmethod
    def current_device():
        return 0


device = _Device
cuda = _Cuda()
xpu = _Xpu()


class _T(object):
    """Thin wrapper around a numpy array."""

    def __init__(self, array):
        self.array = _np.asarray(array)

    # ---------------------------------------------------------------- dunder
    def __array__(self, dtype=None):
        return self.array.astype(dtype) if dtype is not None else self.array

    def __len__(self):
        return len(self.array)

    def __iter__(self):
        for row in self.array:
            yield _wrap(row)

    def __getitem__(self, item):
        if isinstance(item, _T):
            item = item.array
        if isinstance(item, tuple):
            item = tuple(i.array if isinstance(i, _T) else i for i in item)
        return _wrap(self.array[item])

    def __setitem__(self, key, value):
        if isinstance(key, tuple):
            key = tuple(i.array if isinstance(i, _T) else i for i in key)
        self.array[key] = value.array if isinstance(value, _T) else value

    def __repr__(self):
        return "torch.Tensor(%r)" % (self.array,)

    def __eq__(self, other):
        return _wrap(self.array == (other.array if isinstance(other, _T) else other))

    def __ne__(self, other):
        return _wrap(self.array != (other.array if isinstance(other, _T) else other))

    def __lt__(self, other):
        return _wrap(self.array < (other.array if isinstance(other, _T) else other))

    def __le__(self, other):
        return _wrap(self.array <= (other.array if isinstance(other, _T) else other))

    def __gt__(self, other):
        return _wrap(self.array > (other.array if isinstance(other, _T) else other))

    def __ge__(self, other):
        return _wrap(self.array >= (other.array if isinstance(other, _T) else other))

    def __add__(self, other):
        return _wrap(self.array + (other.array if isinstance(other, _T) else other))

    __radd__ = __add__

    def __sub__(self, other):
        return _wrap(self.array - (other.array if isinstance(other, _T) else other))

    def __rsub__(self, other):
        return _wrap((other.array if isinstance(other, _T) else other) - self.array)

    def __mul__(self, other):
        return _wrap(self.array * (other.array if isinstance(other, _T) else other))

    __rmul__ = __mul__

    def __truediv__(self, other):
        return _wrap(self.array / (other.array if isinstance(other, _T) else other))

    def __rtruediv__(self, other):
        return _wrap((other.array if isinstance(other, _T) else other) / self.array)

    def __floordiv__(self, other):
        return _wrap(self.array // (other.array if isinstance(other, _T) else other))

    def __pow__(self, other):
        return _wrap(self.array ** (other.array if isinstance(other, _T) else other))

    def __neg__(self):
        return _wrap(-self.array)

    def __abs__(self):
        return _wrap(abs(self.array))

    def __hash__(self):
        return id(self)

    # ------------------------------------------------------------- shape/type
    @property
    def shape(self):
        return self.array.shape

    @property
    def ndim(self):
        return self.array.ndim

    @property
    def dtype(self):
        return self.array.dtype

    @property
    def device(self):
        return _Device("cpu")

    @property
    def ndimension(self):
        return self.array.ndim

    def dim(self):
        return self.array.ndim

    def numel(self):
        return self.array.size

    def size(self, *args):
        if not args:
            return self.array.shape
        return self.array.shape[args[0]]

    def item(self):
        return self.array.item()

    def tolist(self):
        return self.array.tolist()

    def numpy(self):
        return self.array

    def cpu(self):
        return self

    def clone(self):
        return _wrap(self.array.copy())

    def detach(self):
        return self

    def contiguous(self):
        return _wrap(_np.ascontiguousarray(self.array))

    def float(self):
        return _wrap(self.array.astype(_np.float32))

    def double(self):
        return _wrap(self.array.astype(_np.float64))

    def half(self):
        return _wrap(self.array.astype(_np.float16))

    def int(self):
        return _wrap(self.array.astype(_np.int32))

    def long(self):
        return _wrap(self.array.astype(_np.int64))

    def byte(self):
        return _wrap(self.array.astype(_np.uint8))

    def bool(self):
        return _wrap(self.array.astype(bool))

    def to(self, *args, **kwargs):
        return self

    def cuda(self, *args, **kwargs):
        return self

    def xpu(self, *args, **kwargs):
        return self

    def type(self, *args):
        if args:
            return _wrap(self.array.astype(args[0]))
        return self.array.dtype

    def requires_grad_(self, *args, **kwargs):
        return self

    # --------------------------------------------------------------- reshapes
    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return _wrap(self.array.reshape(shape))

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return _wrap(self.array.reshape(shape))

    def flatten(self, start_dim=0, end_dim=-1):
        arr = self.array
        ndim = arr.ndim
        start = start_dim % ndim
        end = end_dim % ndim
        shape = arr.shape[:start] + (-1,) + arr.shape[end + 1:]
        return _wrap(arr.reshape(shape))

    def permute(self, *dims):
        if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
            dims = tuple(dims[0])
        return _wrap(_np.transpose(self.array, dims))

    def transpose(self, *dims):
        if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
            dims = tuple(dims[0])
        if len(dims) == 2:
            return _wrap(_np.swapaxes(self.array, dims[0], dims[1]))
        return _wrap(_np.transpose(self.array, dims))

    def squeeze(self, dim=None):
        return _wrap(_np.squeeze(self.array, axis=dim))

    def unsqueeze(self, dim):
        return _wrap(_np.expand_dims(self.array, dim))

    def expand(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return _wrap(_np.broadcast_to(self.array, shape).copy())

    def repeat(self, *reps):
        if len(reps) == 1 and isinstance(reps[0], (tuple, list)):
            reps = tuple(reps[0])
        return _wrap(_np.tile(self.array, reps))

    # ------------------------------------------------------------ reductions
    def sum(self, dim=None, axis=None, keepdim=False, dtype=None):
        ax = axis if axis is not None else dim
        out = self.array.sum(axis=ax, keepdims=keepdim, dtype=dtype)
        return _wrap(out)

    def mean(self, dim=None, axis=None, keepdim=False, dtype=None):
        ax = axis if axis is not None else dim
        out = self.array.mean(axis=ax, keepdims=keepdim, dtype=dtype)
        return _wrap(out)

    def max(self, dim=None, axis=None, keepdim=False):
        ax = axis if axis is not None else dim
        if ax is None:
            return _wrap(self.array.max())
        vals = self.array.max(axis=ax, keepdims=keepdim)
        idx = self.array.argmax(axis=ax)
        if keepdim:
            idx = _np.expand_dims(idx, ax)
        return _wrap(vals), _wrap(idx)

    def min(self, dim=None, axis=None, keepdim=False):
        ax = axis if axis is not None else dim
        if ax is None:
            return _wrap(self.array.min())
        vals = self.array.min(axis=ax, keepdims=keepdim)
        idx = self.array.argmin(axis=ax)
        if keepdim:
            idx = _np.expand_dims(idx, ax)
        return _wrap(vals), _wrap(idx)

    def argmax(self, dim=None, axis=None, keepdim=False):
        ax = axis if axis is not None else dim
        if ax is None:
            return _wrap(self.array.argmax())
        out = self.array.argmax(axis=ax)
        return _wrap(_np.expand_dims(out, ax) if keepdim else out)

    def argmin(self, dim=None, axis=None, keepdim=False):
        ax = axis if axis is not None else dim
        if ax is None:
            return _wrap(self.array.argmin())
        out = self.array.argmin(axis=ax)
        return _wrap(_np.expand_dims(out, ax) if keepdim else out)

    def all(self, dim=None, axis=None):
        ax = axis if axis is not None else dim
        return _wrap(self.array.all(axis=ax))

    def any(self, dim=None, axis=None):
        ax = axis if axis is not None else dim
        return _wrap(self.array.any(axis=ax))

    def nonzero(self, **kwargs):
        return _wrap(_np.argwhere(self.array))

    def eq(self, other):
        return _wrap(self.array == (other.array if isinstance(other, _T) else other))

    def ne(self, other):
        return _wrap(self.array != (other.array if isinstance(other, _T) else other))

    def floordiv(self, other):
        return _wrap(self.array // (other.array if isinstance(other, _T) else other))

    def masked_fill(self, mask, value):
        mask = mask.array if isinstance(mask, _T) else mask
        out = self.array.copy()
        out[mask] = value
        return _wrap(out)

    def index_put_(self, indices, values, accumulate=False):
        idx = tuple(i.array if isinstance(i, _T) else i for i in indices)
        val = values.array if isinstance(values, _T) else values
        if accumulate:
            _np.add.at(self.array, idx, val)
        else:
            self.array[idx] = val
        return self

    def zero_(self):
        self.array[...] = 0
        return self

    def fill_(self, value):
        self.array[...] = value
        return self

    def diag(self):
        return _wrap(_np.diag(self.array))

    def triu(self, diagonal=0):
        return _wrap(_np.triu(self.array, diagonal))

    def tril(self, diagonal=0):
        return _wrap(_np.tril(self.array, diagonal))

    def index_select(self, dim, index):
        index = index.array if isinstance(index, _T) else index
        return _wrap(_np.take(self.array, index, axis=dim))

    def scatter_(self, dim, index, src):
        index = index.array if isinstance(index, _T) else index
        src = src.array if isinstance(src, _T) else src
        res = self.array
        it = _np.ndindex(index.shape)
        for idx in it:
            tgt = list(idx)
            tgt[dim] = index[idx]
            res[tuple(tgt)] = src[idx]
        return self

    def gather(self, dim, index):
        index = index.array if isinstance(index, _T) else index
        return _wrap(_np.take_along_axis(self.array, index, axis=dim))

    # ------------------------------------------------------------------ misc
    def backward(self, *args, **kwargs):
        pass

    def softmax(self, dim=None, axis=None):
        ax = axis if axis is not None else dim
        e = _np.exp(self.array - self.array.max(axis=ax, keepdims=True))
        return _wrap(e / e.sum(axis=ax, keepdims=True))

    def clamp(self, min=None, max=None):
        return _wrap(_np.clip(self.array, min, max))

    def to_sparse(self, *args, **kwargs):
        return self


def _wrap(value):
    if isinstance(value, _T):
        return value
    if isinstance(value, _np.ndarray):
        return _T(value)
    return value


# ---------------------------------------------------------------------- ctor
def tensor(data, dtype=None, device=None, requires_grad=False, **kwargs):
    if isinstance(data, _T):
        data = data.array
    return _T(_np.array(data, dtype=dtype))


def from_numpy(array):
    return _T(_np.asarray(array))


def zeros(*shape, **kwargs):
    dtype = kwargs.get("dtype")
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = tuple(shape[0])
    return _T(_np.zeros(shape, dtype=dtype))


def rand(*shape, **kwargs):
    """`torch.rand` subset: uniform [0, 1) of the requested shape."""
    dtype = kwargs.get("dtype", _np.float32)
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = tuple(shape[0])
    return _T(_np.random.rand(*shape).astype(dtype))


def randn(*shape, **kwargs):
    """`torch.randn` subset: standard normal of the requested shape."""
    dtype = kwargs.get("dtype", _np.float32)
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = tuple(shape[0])
    return _T(_np.random.randn(*shape).astype(dtype))


def ones(*shape, **kwargs):
    dtype = kwargs.get("dtype")
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = tuple(shape[0])
    return _T(_np.ones(shape, dtype=dtype))


def full(shape, fill_value, **kwargs):
    dtype = kwargs.get("dtype")
    if isinstance(shape, _T):
        shape = tuple(shape.array.tolist())
    if isinstance(shape, (list,)):
        shape = tuple(shape)
    if isinstance(fill_value, _T):
        fill_value = fill_value.array
    return _T(_np.full(shape, fill_value, dtype=dtype))


def arange(*args, **kwargs):
    dtype = kwargs.get("dtype")
    if len(args) == 1:
        args = (0, args[0])
    return _T(_np.arange(*args, dtype=dtype))


def cat(seq, dim=0, axis=None):
    ax = axis if axis is not None else dim
    seq = [s.array if isinstance(s, _T) else s for s in seq]
    return _T(_np.concatenate(seq, axis=ax))


def stack(seq, dim=0, axis=None):
    ax = axis if axis is not None else dim
    seq = [s.array if isinstance(s, _T) else s for s in seq]
    return _T(_np.stack(seq, axis=ax))


def where(cond, a=None, b=None):
    cond = cond.array if isinstance(cond, _T) else cond
    if a is None and b is None:
        return _wrap(_np.argwhere(cond))
    a = a.array if isinstance(a, _T) else a
    b = b.array if isinstance(b, _T) else b
    return _wrap(_np.where(cond, a, b))


def unique(t, return_inverse=False, return_counts=False, sorted=True, **kwargs):
    t = t.array if isinstance(t, _T) else t
    out = _np.unique(t, return_inverse=return_inverse,
                     return_counts=return_counts)
    if return_inverse or return_counts:
        return tuple(_wrap(o) for o in out)
    return _wrap(out)


def count_nonzero(t, dim=None, axis=None):
    t = t.array if isinstance(t, _T) else t
    ax = axis if axis is not None else dim
    return _wrap(_np.count_nonzero(t, axis=ax))


def swapaxes(t, a, b):
    t = t.array if isinstance(t, _T) else t
    return _wrap(_np.swapaxes(t, a, b))


def swapdims(t, a, b):
    return swapaxes(t, a, b)


def transpose(t, a, b):
    return swapaxes(t, a, b)


# -------------------------------------------------------------------- linalg
class _Linalg(object):
    @staticmethod
    def norm(t, dim=None, axis=None, keepdim=False, ord=None):
        t = t.array if isinstance(t, _T) else t
        ax = axis if axis is not None else dim
        return _wrap(_np.linalg.norm(t, ord=ord, axis=ax, keepdims=keepdim))


linalg = _Linalg()


# --------------------------------------------------------------------- state
class _GradCtx(object):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __call__(self, fn):
        return fn


def set_grad_enabled(flag):
    _GradCtx.enabled = flag


def is_grad_enabled():
    return getattr(_GradCtx, "enabled", False)


no_grad = _GradCtx()
enable_grad = _GradCtx()
inference_mode = _GradCtx()

# dtype aliases must be defined AFTER the builtins they shadow.
long = _np.int64
int8 = _np.int8
int16 = _np.int16
int32 = _np.int32
int64 = _np.int64
uint8 = _np.uint8
float16 = _np.float16
float32 = _np.float32
float64 = _np.float64
double = _np.float64
float = _np.float32
bool = _np.bool_
short = _np.int16

# `torch.Tensor` is used as a constructor in nn/functional.py.
def Tensor(*args, **kwargs):
    """`torch.Tensor(...)` subset.

    Real torch distinguishes `torch.tensor(data)` from `torch.Tensor(shape...)`:
    the latter allocates an UNINITIALISED tensor of the given shape.  The
    modules here do `torch.Tensor(in_chans, out_size, k, k)` to size a weight
    parameter before initialising it, so the integer arguments must be read as a
    SHAPE -- wrapping them as data would produce a tiny rank-1 tensor and the
    network would fail on the first convolution.  Zeros stand in for
    uninitialised; every consumer calls an initialiser next.
    """
    dtype = kwargs.get("dtype", _np.float32)
    if args and all(isinstance(a, int) for a in args):
        return _T(_np.zeros(args, dtype=dtype))
    return tensor(*args, **kwargs) if len(args) == 1 else \
        _T(_np.array(args, dtype=dtype))
