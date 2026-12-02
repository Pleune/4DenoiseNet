#!/usr/bin/env python3
"""The KNN block must not let invalid (-1) pixels steer neighbour selection.

An empty pixel of the range image carries -1 in EVERY channel, and
`KNNConvBlock.KNN_conv` ranks its window candidates by
`|candidate_range - center_range|`.  A -1 candidate is therefore only
`range + 1` away from the centre, so it can outrank real neighbours; an
invalid centre gathers a neighbourhood of junk; and the pre-frame's
(-1,-1,-1) xyz becomes a fake motion offset.  The block now masks invalid
candidates out of both difference matrices before `topk`, and zeroes the
output where the centre pixel is invalid.

Synthetic images only -- no dataset, no checkpoint.  Needs real torch;
self-skips (exit 0) when torch is not importable.
"""
import os
import sys

try:
    import torch
    import torch.nn.functional as F
except ImportError as exc:                                  # pragma: no cover
    print("skip[knn-invalid-mask]: torch unavailable (%s)" % exc)
    sys.exit(0)

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN = os.path.join(REPO, "networks", "train")
SEMANTIC = os.path.join(TRAIN, "tasks", "semantic")
for p in (TRAIN, SEMANTIC):
    if p not in sys.path:
        sys.path.insert(0, p)
os.chdir(SEMANTIC)

import __init__ as booger                                   # noqa: F401  (task registration)
from modules.FourDenoiseNet import KNNConvBlock             # noqa: E402

torch.manual_seed(0)
# `KNNConvBlock` indexes the flattened window slots with a single batch in
# mind (`center` is a plain column index), so it is fed one frame at a time --
# exactly how the pipeline calls it.
B = 1
INVALID = -1.0
LOW_RANGE = 1.0
# Small synthetic frames.  `CUR` is the 5x7 frame used everywhere; the current
# branch searches 5x5, so a probe at (2, 2) gives a window that stays inside
# the image -- with no padded border cells to absorb the ranking, an invalid
# pixel is the only thing that can wrongly win.  The pre branch searches 7x7,
# which cannot fit inside 5x7 at all, so that assertion gets a frame big enough
# to host an interior 7x7 window (`PRE`).
CUR = dict(H=5, W=7, search=5, probe=(2, 2),
           holes=((2, 3), (0, 0), (4, 6)))
PRE = dict(H=9, W=11, search=7, probe=(4, 5),
           holes=((4, 6), (3, 3), (8, 10)))


def scene(spec, zeroed_invalid=False, with_invalid=True, seed=7):
    """(range, xyz) channels plus the validity mask of a synthetic frame.

    Valid ranges are 30..50 m.  The probe pixel's own range is tiny, so the
    apparent distance to a -1 candidate (`|-1 - 1| = 2`) is far smaller than
    the distance to any real neighbour -- the exact case where the old ranking
    chose padding over returns.
    """
    H, W = spec["H"], spec["W"]
    rng = torch.Generator().manual_seed(seed)
    range_img = 30.0 + 20.0 * torch.rand(B, 1, H, W, generator=rng)
    xyz = torch.randn(B, 3, H, W, generator=rng)
    mask = torch.ones(B, 1, H, W)
    range_img[0, 0, spec["probe"][0], spec["probe"][1]] = LOW_RANGE
    if with_invalid:
        for r, c in spec["holes"]:
            mask[0, 0, r, c] = 0.0
            range_img[0, 0, r, c] = 0.0 if zeroed_invalid else INVALID
            xyz[0, :, r, c] = 0.0 if zeroed_invalid else INVALID
    return torch.cat([range_img, xyz], dim=1), mask


def legacy_indices(range_img, search, knn_nr, center_img=None, pin_center=True):
    """Neighbour slots chosen by the PRE-FIX ranking, reproduced here.

    `center_img` defaults to `range_img`, but the block ranks the pre-window
    candidates against the CURRENT frame's centre range (an upstream quirk the
    fix keeps), and only the current-window difference matrix pins its centre
    slot to -1 -- so the pre branch passes `pin_center=False`.
    """
    pad = int((search - 1) / 2)
    center = int((search ** 2 - 1) / 2)
    unfold = F.unfold(range_img, kernel_size=(search, search),
                      padding=(pad, pad))
    centers = unfold if center_img is None else F.unfold(
        center_img, kernel_size=(search, search), padding=(pad, pad))
    difference = torch.sqrt((unfold - centers[:, center:center + 1, ...]) ** 2)
    if pin_center:
        difference[:, center:center + 1, ...] = -1
    return difference.topk(knn_nr, dim=1, largest=False)[1]


def count_invalid(knn_idx, mask, search, spec):
    """How many NON-CENTRE chosen slots land on an invalid pixel.

    An invalid centre keeps its own slot on purpose (its difference is pinned
    to -1 and its output is zeroed afterwards), so the centre slot is excluded.

    `topk(dim=1)` on the (B, K*K, H*W) difference tensor returns (B, knn_nr,
    H*W), and `F.unfold` lays the slots of window (i, j) out row-major from the
    padded top-left corner, so slot `s` is pixel (i + s//K - pad, j + s%K - pad).
    """
    H, W = spec["H"], spec["W"]
    pad = int((search - 1) / 2)
    center = int((search ** 2 - 1) / 2)
    bad = 0
    for i in range(H):
        for j in range(W):
            for k in range(knn_idx.shape[1]):
                s = int(knn_idx[0, k, i * W + j])
                if s == center:
                    continue
                r, c = i + s // search - pad, j + s % search - pad
                if 0 <= r < H and 0 <= c < W and float(mask[0, 0, r, c]) == 0.0:
                    bad += 1
    return bad


def test_invalid_candidates_dropped():
    block = KNNConvBlock(in_chans=3, out_size=4, pre_chans=3)
    inputs, mask = scene(CUR)
    pre_inputs, pre_mask = scene(CUR, seed=11)
    _, _, knn_idx, pre_knn_idx = block.KNN_conv(
        inputs, pre_inputs, mask=mask, pre_mask=pre_mask,
        return_neighbours=True)
    # The old ranking really did reach for the invalid pixels, so the
    # assertions below are not vacuous.
    legacy = legacy_indices(inputs[:, 0:1], block.search, block.knn_nr)
    legacy_bad = count_invalid(legacy, mask, block.search, CUR)
    assert legacy_bad > 0, "current-frame fixture does not exercise the bug"
    assert count_invalid(knn_idx, mask, block.search, CUR) == 0, \
        "invalid candidates still chosen in the current window"
    assert count_invalid(pre_knn_idx, pre_mask, block.pre_search, CUR) == 0, \
        "invalid candidates still chosen in the pre window"
    assert int(knn_idx.shape[1]) == block.knn_nr
    assert int(knn_idx.shape[2]) == CUR["H"] * CUR["W"]
    # The centre slot must survive for every window, valid or not.
    center = int((block.search ** 2 - 1) / 2)
    assert bool(knn_idx[0, 0, ...].eq(center).all())
    print("  ok[neighbours]: %d invalid candidates under the old ranking "
          "-> 0 now" % legacy_bad)


def test_pre_window_invalid_candidates():
    """The 7x7 pre window masks invalid candidates too.

    Both frames must share a size (the block derives one H, W from the input),
    so this uses a frame big enough for an interior 7x7 window.
    """
    block = KNNConvBlock(in_chans=3, out_size=4, pre_chans=3)
    inputs, mask = scene(PRE)
    pre_inputs, pre_mask = scene(PRE, seed=11)
    _, _, _, pre_knn_idx = block.KNN_conv(inputs, pre_inputs, mask=mask,
                                          pre_mask=pre_mask,
                                          return_neighbours=True)
    legacy_pre = legacy_indices(pre_inputs[:, 0:1], block.pre_search,
                                block.knn_nr, center_img=inputs[:, 0:1],
                                pin_center=False)
    legacy_pre_bad = count_invalid(legacy_pre, pre_mask, block.pre_search, PRE)
    assert legacy_pre_bad > 0, "pre-frame fixture does not exercise the bug"
    assert count_invalid(pre_knn_idx, pre_mask, block.pre_search, PRE) == 0, \
        "invalid candidates still chosen in the pre window"
    print("  ok[pre-window]: %d invalid motion-offset candidates -> 0 now"
          % legacy_pre_bad)


def test_invalid_center_output_zero():
    block = KNNConvBlock(in_chans=3, out_size=4, pre_chans=3)
    inputs, mask = scene(CUR)
    pre_inputs, pre_mask = scene(CUR, seed=11)
    out, pre_out = block.KNN_conv(inputs, pre_inputs, mask=mask,
                                  pre_mask=pre_mask)
    out, pre_out = out.detach(), pre_out.detach()
    valid = mask > 0.5
    valid_pre = pre_mask > 0.5
    assert float(out[~valid.expand_as(out)].abs().max()) == 0.0, \
        "invalid centre not zeroed"
    assert float(pre_out[~valid_pre.expand_as(pre_out)].abs().max()) == 0.0
    assert float(out[valid.expand_as(out)].abs().max()) > 0.0
    assert float(pre_out[valid_pre.expand_as(pre_out)].abs().max()) > 0.0
    print("  ok[centers]: outputs are exactly zero at the %d invalid pixels"
          % int((~valid).sum() + (~valid_pre).sum()))


def test_zeroed_invalid_needs_the_mask():
    """The nuScenes pipeline zeroes empty pixels, so only the mask sees them."""
    block = KNNConvBlock(in_chans=3, out_size=4, pre_chans=3)
    inputs, mask = scene(CUR, zeroed_invalid=True)
    pre_inputs, pre_mask = scene(CUR, zeroed_invalid=True, seed=11)
    out, _ = block.KNN_conv(inputs, pre_inputs, mask=mask, pre_mask=pre_mask)
    out = out.detach()
    valid = mask > 0.5
    assert float(out[~valid.expand_as(out)].abs().max()) == 0.0, \
        "a zeroed empty pixel must still be masked once the dataset hands in proj_mask"
    assert float(out[valid.expand_as(out)].abs().max()) > 0.0
    # Without a mask the range threshold cannot tell a zeroed pixel apart from
    # a real return, which is why the callers pass `proj_mask` through.
    naive, _ = block.KNN_conv(inputs, pre_inputs)
    assert not torch.equal(out, naive)
    print("  ok[mask]: explicit proj_mask zeroes the zeroed-out empty pixels")


def test_all_valid_unchanged():
    block = KNNConvBlock(in_chans=3, out_size=4, pre_chans=3)
    for spec in (CUR, PRE):
        inputs, _ = scene(spec, with_invalid=False)
        pre_inputs, _ = scene(spec, with_invalid=False, seed=11)
        legacy = legacy_indices(inputs[:, 0:1], block.search, block.knn_nr)
        legacy_pre = legacy_indices(pre_inputs[:, 0:1], block.pre_search,
                                    block.knn_nr, center_img=inputs[:, 0:1],
                                    pin_center=False)
        out, pre_out, knn_idx, pre_knn_idx = block.KNN_conv(
            inputs, pre_inputs, return_neighbours=True)
        out, pre_out = out.detach(), pre_out.detach()
        assert torch.equal(knn_idx, legacy), \
            "neighbour selection changed on an all-valid image"
        assert torch.equal(pre_knn_idx, legacy_pre)
        ones = torch.ones(B, 1, spec["H"], spec["W"])
        out_masked, pre_masked = block.KNN_conv(inputs, pre_inputs,
                                               mask=ones, pre_mask=ones)
        assert torch.equal(out, out_masked) and torch.equal(pre_out, pre_masked)
        assert float(out.abs().max()) > 0.0
    print("  ok[all-valid]: neighbours and outputs are identical to before")


def main():
    torch.set_num_threads(2)
    test_invalid_candidates_dropped()
    test_pre_window_invalid_candidates()
    test_invalid_center_output_zero()
    test_zeroed_invalid_needs_the_mask()
    test_all_valid_unchanged()
    print("OK (KNN invalid-pixel masking)")


if __name__ == "__main__":
    main()
