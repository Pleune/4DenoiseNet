"""`torch.nn.functional` slice used by the 4DenoiseNet modules."""
import numpy as _np

from .. import _T, _wrap


def unfold(input, kernel_size, dilation=1, padding=0, stride=1):
    """NCHW unfold (im2col).  Only the square-kernel, stride-1 case is used."""
    x = input.array if isinstance(input, _T) else _np.asarray(input)
    if isinstance(kernel_size, int):
        kernel_size = (kernel_size, kernel_size)
    if isinstance(padding, int):
        padding = (padding, padding)
    if isinstance(stride, int):
        stride = (stride, stride)
    if isinstance(dilation, int):
        dilation = (dilation, dilation)
    N, C, H, W = x.shape
    kh, kw = kernel_size
    ph, pw = padding
    sh, sw = stride
    dh, dw = dilation
    xp = _np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    oh = (H + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    ow = (W + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    # ATen's im2col is CHANNEL-major: the output block for channel c occupies
    # rows c*kh*kw .. (c+1)*kh*kw-1, and within a channel the kernel positions
    # run row-major (i*kw + j).  This matters: DROR_infer.py slices the unfolded
    # tensor as [:,:25], [:,25:50], [:,50:75] to recover (x, y, z) neighbours,
    # which is only correct under channel-major ordering.  An earlier version of
    # this stub emitted position-major blocks (idx*C), which disagreed with real
    # torch and would have hidden exactly that assumption.
    cols = _np.empty((N, C * kh * kw, oh * ow), dtype=xp.dtype)
    for c in range(C):
        for i in range(kh):
            for j in range(kw):
                row = c * kh * kw + i * kw + j
                cols[:, row, :] = xp[:, c,
                                     i * dh:i * dh + oh * sh:sh,
                                     j * dw:j * dw + ow * sw:sw].reshape(N, -1)
    return _wrap(cols)


def one_hot(t, num_classes=-1):
    arr = t.array if isinstance(t, _T) else _np.asarray(t)
    n = int(arr.max()) + 1 if num_classes in (-1, None) else num_classes
    out = _np.zeros(arr.shape + (n,), dtype=_np.float32)
    _np.put_along_axis(out, arr[..., None].astype(_np.int64), 1.0, axis=-1)
    return _wrap(out)


def relu(x):
    arr = x.array if isinstance(x, _T) else _np.asarray(x)
    return _wrap(_np.maximum(arr, 0))


def softmax(x, dim=None, axis=None, **kwargs):
    ax = axis if axis is not None else dim
    arr = x.array if isinstance(x, _T) else _np.asarray(x)
    e = _np.exp(arr - arr.max(axis=ax, keepdims=True))
    return _wrap(e / e.sum(axis=ax, keepdims=True))


def cross_entropy(inp, target, **kwargs):
    raise NotImplementedError("cross_entropy is not needed by the test suite")


def interpolate(x, size=None, scale_factor=None, mode="nearest", **kwargs):
    arr = x.array if isinstance(x, _T) else _np.asarray(x)
    if size is None:
        size = tuple(int(round(s * scale_factor)) for s in arr.shape[-2:])
    out = arr
    for axis, target in zip((-2, -1), size):
        idx = (_np.arange(target) * arr.shape[axis] // target)
        out = _np.take(out, idx, axis=axis)
    return _wrap(out)
