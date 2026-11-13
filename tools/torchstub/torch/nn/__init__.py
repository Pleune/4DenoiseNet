"""`torch.nn` slice used by the 4DenoiseNet modules (test-only stub)."""
import numpy as _np

from .. import _T, _wrap, tensor
from . import functional
from . import init


class Parameter(object):
    def __init__(self, data):
        self.data = data.array if isinstance(data, _T) else _np.asarray(
            data, dtype=_np.float32)

    @property
    def array(self):
        return self.data

    @property
    def shape(self):
        return self.data.shape

    @property
    def dtype(self):
        return self.data.dtype

    def numel(self):
        return self.data.size

    @property
    def requires_grad(self):
        return False

    def requires_grad_(self, flag=True):
        return self

    def __array__(self, dtype=None):
        return self.data.astype(dtype) if dtype is not None else self.data

    def __repr__(self):
        return "Parameter(%r)" % (self.data,)


class Module(object):
    def __init__(self, *args, **kwargs):
        pass

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def parameters(self):
        for value in list(vars(self).values()):
            if isinstance(value, Parameter):
                yield value
            elif isinstance(value, Module):
                for p in value.parameters():
                    yield p

    def named_parameters(self):
        for name, value in list(vars(self).items()):
            if isinstance(value, Parameter):
                yield name, value

    def to(self, *args, **kwargs):
        return self

    def cuda(self, *args, **kwargs):
        return self

    def xpu(self, *args, **kwargs):
        return self

    def eval(self):
        return self

    def train(self, mode=True):
        return self

    def zero_grad(self, *args, **kwargs):
        for p in self.parameters():
            p.data[...] = 0
        return None

    def __setattr__(self, name, value):
        object.__setattr__(self, name, value)

    def register_buffer(self, name, value, **kwargs):
        object.__setattr__(self, name, value)

    def apply(self, fn):
        for k, v in list(vars(self).items()):
            if isinstance(v, Module):
                v.apply(fn)
        return self


class Sequential(Module):
    def __init__(self, *modules):
        super(Sequential, self).__init__()
        self._modules = list(modules)

    def forward(self, x):
        for m in self._modules:
            x = m(x)
        return x


# Re-exported helpers commonly reached through torch.nn.*
Unfold = None  # only nn.functional.unfold is used by DROR
