# !/usr/bin/env python3
# This file is covered by the LICENSE file in the root of this project.

from traceback import print_tb

import __init__ as booger
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from torch.nn import init
import math
import time

class KNNConvBlock(nn.Module):

    def __init__(self, in_chans=3, out_size=32, pre_chans=3):
        super(KNNConvBlock, self).__init__()
        kernel_knn_size = 3
        self.search = 5
        self.pre_search = 7
        # `in_chans` is how many channels the CURRENT frame feeds to the KNN
        # convolution; `pre_chans` is how many the PREVIOUS frame feeds.  They
        # are separate because the previous frame is only ever used to build the
        # motion offset, which needs xyz and nothing else.
        self.in_chans = in_chans
        self.pre_chans = pre_chans
        self.range_weight = Parameter(torch.Tensor(in_chans, out_size, * (kernel_knn_size, kernel_knn_size) ))
        init.kaiming_uniform_(self.range_weight, a = math.sqrt(5))
        self.pre_range_weight = Parameter(torch.Tensor(pre_chans, out_size, * (kernel_knn_size, kernel_knn_size) ))
        init.kaiming_uniform_(self.pre_range_weight, a = math.sqrt(5))
        self.out_shape = out_size
        self.knn_nr = kernel_knn_size ** 2
        # Distance assigned to invalid candidate pixels (see `KNN_conv`).  It
        # only has to exceed any real range difference, so the neighbours that
        # survive `topk` are always real returns.
        self.INVALID_SENTINEL = 1e6
        self.act1 = nn.ReLU(inplace=True)
        #self.act1 = nn.LeakyReLU(inplace=True)

    def KNN_conv(self, inputs, pre_inputs, mask=None, pre_mask=None,
                 return_neighbours=False):
        B, H, W = inputs.shape[0], inputs.shape[-2], inputs.shape[-1]
        search_dim = self.search ** 2
        pad = int((self.search - 1) / 2)
        pre_search_dim = self.pre_search ** 2
        pre_pad = int((self.pre_search - 1) / 2)

        proj_range = (inputs[:, 0:1, ...].clone())
        pre_proj_range = (pre_inputs[:, 0:1, ...].clone())
        pre_inputs = (pre_inputs[:, 1:4, ...].clone())

        # Pixel validity for the two branches.  A range image marks empty
        # pixels with -1 in EVERY channel, and the distance used for neighbour
        # selection is `|candidate_range - center_range|`: a -1 candidate is
        # therefore only `range + 1` away, which can outrank a real neighbour,
        # an invalid center gathers garbage neighbours, and the pre-frame's
        # (-1,-1,-1) xyz becomes a fake motion offset.  `mask`/`pre_mask` are
        # (B,1,H,W) bool-ish tensors; when the caller has no mask, the -1
        # padding itself identifies the invalid pixels.  NOTE the nuScenes
        # pipeline zeroes its range channel outside the lidar mask (see
        # `NuScenes.__getitem__`), so a range threshold alone would call those
        # pixels valid -- the dataset hands the real mask in.
        if mask is None:
            mask = proj_range > -0.5
        if pre_mask is None:
            pre_mask = pre_proj_range > -0.5
        mask = mask.to(dtype=torch.bool).view(B, 1, H, W)
        pre_mask = pre_mask.to(dtype=torch.bool).view(B, 1, H, W)

        unfold_proj_range = F.unfold(proj_range,
                            kernel_size=(self.search, self.search),
                            padding=(pad, pad))
        unfold_inputs = F.unfold(inputs,
                            kernel_size=(self.search, self.search),
                            padding=(pad, pad))
        unfold_pre_proj_range = F.unfold(pre_proj_range,
                            kernel_size=(self.pre_search, self.pre_search),
                            padding=(pre_pad, pre_pad))
        unfold_pre_inputs = F.unfold(pre_inputs,
                            kernel_size=(self.pre_search, self.pre_search),
                            padding=(pre_pad, pre_pad))

        # Validity of each window candidate, laid out exactly like the
        # unfolded images.  `unfold` fills its own padded border with zeros,
        # which would read as invalid; the border is not a padded-invalid
        # PIXEL, so the mask is padded with ones first and then unfolded with
        # no padding of its own (this also keeps a window larger than the
        # image, like the 7x7 pre-window, from collapsing to nothing).
        unfold_mask = F.unfold(
            F.pad(mask.to(dtype=torch.float), (pad, pad, pad, pad), value=1.0),
            kernel_size=(self.search, self.search)) > 0.5
        unfold_pre_mask = F.unfold(
            F.pad(pre_mask.to(dtype=torch.float),
                  (pre_pad, pre_pad, pre_pad, pre_pad), value=1.0),
            kernel_size=(self.pre_search, self.pre_search)) > 0.5

        center = int((search_dim - 1) / 2)
        difference = torch.sqrt((unfold_proj_range - unfold_proj_range[:, center:center + 1, ...]) ** 2)
        pre_difference = torch.sqrt((unfold_pre_proj_range - unfold_proj_range[:, center:center + 1, ...]) ** 2) 
        # Push invalid candidates beyond any real distance so `topk` can never
        # pick them.  The center itself stays at -1 (chosen by construction).
        difference = torch.where(unfold_mask, difference,
                                 torch.full_like(difference, self.INVALID_SENTINEL))
        pre_difference = torch.where(unfold_pre_mask, pre_difference,
                                     torch.full_like(pre_difference, self.INVALID_SENTINEL))
        difference[:, center:center + 1, ...] = -1
        _, knn_idx = difference.topk(self.knn_nr, dim=1, largest=False)
        _, pre_knn_idx = pre_difference.topk(self.knn_nr, dim=1, largest=False)
        
        # One group of `knn_nr` indices per input channel: `unfold` lays out a
        # (C, k, k) window as C*k*k columns, so channel c occupies
        # [c*knn_nr, (c+1)*knn_nr).  This is written as a loop over the channel
        # count rather than 4 hardcoded terms so the block works for any number
        # of input channels (lidar-only, or lidar + radar).
        new_knn_idx = torch.cat(
            [knn_idx + c * search_dim for c in range(self.in_chans)], 1)

        pre_new_knn_idx = torch.cat(
            [pre_knn_idx + c * pre_search_dim for c in range(self.pre_chans)], 1)
        
        unfold_inputs = torch.gather(input=unfold_inputs, dim=1, index=new_knn_idx)
        unfold_pre_inputs = torch.gather(input=unfold_pre_inputs, dim=1, index=pre_new_knn_idx)

        anchors = torch.flatten(inputs, start_dim=2)[:, 1:4, None, :]
        x_points = unfold_pre_inputs[:, None, 0*self.knn_nr:1*self.knn_nr, :]
        y_points = unfold_pre_inputs[:, None, 1*self.knn_nr:2*self.knn_nr, :]
        z_points = unfold_pre_inputs[:, None, 2*self.knn_nr:3*self.knn_nr, :]
        xyz_points = torch.cat((x_points, y_points, z_points), 1)
        d = xyz_points - anchors

        # convert d vectors to spherical system
        x_points = d[:, 0, :, :].unsqueeze(dim=1)
        y_points = d[:, 1, :, :].unsqueeze(dim=1)
        z_points = d[:, 2, :, :].unsqueeze(dim=1)
        xy = x_points**2 + y_points**2
        # The three spherical terms are (B, 1, k, N) while the slice of `d` is
        # (B, k, N): torch only folds the leading size-1 axis when B == 1, so a
        # batch of 2 used to die here with
        # `expand(torch.FloatTensor{[2, 1, 9, N]}, size=[2, 9, N])`.  Squeezing
        # the singleton axis is a no-op at B == 1 (the only batch size this repo
        # trains) and makes multi-item batches -- e.g. the CPU radar-motion smoke
        # -- reach the same numbers.
        d[:, 0, :, :] = torch.sqrt(xy + z_points**2).squeeze(1)
        d[:, 1, :, :] = torch.arctan2(torch.sqrt(xy), z_points**2).squeeze(1) # elevation angle defined from Z-axis down
        d[:, 2, :, :] = torch.arctan2(y_points**2, x_points**2).squeeze(1)

        d = torch.flatten(d, start_dim=1, end_dim=2)
        unfold_pre_inputs = d

        output = torch.matmul(self.range_weight.view(self.out_shape, -1), unfold_inputs).view(B, self.out_shape, H, W)
        pre_output = torch.matmul(self.pre_range_weight.view(self.out_shape, -1), unfold_pre_inputs).view(B, self.out_shape, H, W)

        # An invalid center has no features of its own, whatever it gathered;
        # zero it so the later convolutions do not treat the junk as signal.
        output = output * mask.to(dtype=output.dtype)
        pre_output = pre_output * pre_mask.to(dtype=pre_output.dtype)

        # The chosen window slots, for the mask test only; the caller never
        # needs them, so they are returned on request and never stored.
        if return_neighbours:
            return output, pre_output, knn_idx, pre_knn_idx

        return output, pre_output

    def forward(self, x, pre_x, mask=None, pre_mask=None):
        x, pre_x = self.KNN_conv(x, pre_x, mask=mask, pre_mask=pre_mask)
        x = self.act1(x)
        pre_x = self.act1(pre_x)

        return x, pre_x

class MGABlock(nn.Module):

    def __init__(self, in_size=64, out_size=64):
        super(MGABlock, self).__init__()
        self.conv1 = nn.Conv2d(in_size, out_size, 1, bias=True)
        self.conv2 = nn.Conv2d(in_size, 1, 1, bias=True)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))

    def attention(self, x, pre_x):
        
        flow_feat_map = self.conv2(pre_x)
        flow_feat_map = nn.Sigmoid()(flow_feat_map)
        spatial_attentioned_feat = flow_feat_map * x

        feat_vec = self.avg_pool(spatial_attentioned_feat)
        feat_vec = self.conv1(feat_vec)
        feat_vec = nn.Softmax(dim=1)(feat_vec) * feat_vec.shape[1]
        channel_attentioned_feat = spatial_attentioned_feat * feat_vec

        final_feat = channel_attentioned_feat + x
        return final_feat

    def forward(self, x, pre_x):
        x = self.attention(x, pre_x)
        return x

class ResBlock(nn.Module):
    def __init__(self, in_filters, out_filters, dropout_rate, kernel_size=(3, 3), stride=1,
                 pooling=True, drop_out=True):
        super(ResBlock, self).__init__()
        self.pooling = pooling
        self.drop_out = drop_out
        self.conv1 = nn.Conv2d(in_filters, out_filters, kernel_size=(1, 1), stride=stride)
        self.act1 = nn.LeakyReLU()

        self.conv2 = nn.Conv2d(in_filters, out_filters, kernel_size=(3,3), padding=1)
        self.act2 = nn.LeakyReLU()
        self.bn1 = nn.BatchNorm2d(out_filters)

        self.conv3 = nn.Conv2d(out_filters, out_filters, kernel_size=(3,3),dilation=2, padding=2)
        self.act3 = nn.LeakyReLU()
        self.bn2 = nn.BatchNorm2d(out_filters)

        self.conv4 = nn.Conv2d(out_filters, out_filters, kernel_size=(2, 2), dilation=2, padding=1)
        self.act4 = nn.LeakyReLU()
        self.bn3 = nn.BatchNorm2d(out_filters)

        self.conv5 = nn.Conv2d(out_filters*3, out_filters, kernel_size=(1, 1))
        self.act5 = nn.LeakyReLU()
        self.bn4 = nn.BatchNorm2d(out_filters)

        if pooling:
            self.dropout = nn.Dropout2d(p=dropout_rate)
            self.pool = nn.AvgPool2d(kernel_size=kernel_size, stride=2, padding=1)
        else:
            self.dropout = nn.Dropout2d(p=dropout_rate)

    def forward(self, x):
        shortcut = self.conv1(x)
        shortcut = self.act1(shortcut)

        resA = self.conv2(x)
        resA = self.act2(resA)
        resA1 = self.bn1(resA)

        resA = self.conv3(resA1)
        resA = self.act3(resA)
        resA2 = self.bn2(resA)

        resA = self.conv4(resA2)
        resA = self.act4(resA)
        resA3 = self.bn3(resA)

        concat = torch.cat((resA1,resA2,resA3),dim=1)
        resA = self.conv5(concat)
        resA = self.act5(resA)
        resA = self.bn4(resA)
        resA = shortcut + resA


        if self.pooling:
            if self.drop_out:
                resB = self.dropout(resA)
            else:
                resB = resA
            resB = self.pool(resB)

            return resB, resA
        else:
            if self.drop_out:
                resB = self.dropout(resA)
            else:
                resB = resA
            return resB

class UpBlock(nn.Module):
    def __init__(self, in_filters, out_filters, dropout_rate, drop_out=True):
        super(UpBlock, self).__init__()
        self.drop_out = drop_out
        self.in_filters = in_filters
        self.out_filters = out_filters

        self.dropout1 = nn.Dropout2d(p=dropout_rate)

        self.dropout2 = nn.Dropout2d(p=dropout_rate)

        self.conv1 = nn.Conv2d(in_filters//4 + 2*out_filters, out_filters, (3,3), padding=1)
        self.act1 = nn.LeakyReLU()
        self.bn1 = nn.BatchNorm2d(out_filters)

        self.conv2 = nn.Conv2d(out_filters, out_filters, (3,3),dilation=2, padding=2)
        self.act2 = nn.LeakyReLU()
        self.bn2 = nn.BatchNorm2d(out_filters)

        self.conv3 = nn.Conv2d(out_filters, out_filters, (2,2), dilation=2,padding=1)
        self.act3 = nn.LeakyReLU()
        self.bn3 = nn.BatchNorm2d(out_filters)


        self.conv4 = nn.Conv2d(out_filters*3,out_filters,kernel_size=(1,1))
        self.act4 = nn.LeakyReLU()
        self.bn4 = nn.BatchNorm2d(out_filters)

        self.dropout3 = nn.Dropout2d(p=dropout_rate)

    def forward(self, x, skip):
        upA = nn.PixelShuffle(2)(x)
        if self.drop_out:
            upA = self.dropout1(upA)

        upB = torch.cat((upA,skip),dim=1)
        if self.drop_out:
            upB = self.dropout2(upB)

        upE = self.conv1(upB)
        upE = self.act1(upE)
        upE1 = self.bn1(upE)

        upE = self.conv2(upE1)
        upE = self.act2(upE)
        upE2 = self.bn2(upE)

        upE = self.conv3(upE2)
        upE = self.act3(upE)
        upE3 = self.bn3(upE)

        concat = torch.cat((upE1,upE2,upE3),dim=1)
        upE = self.conv4(concat)
        upE = self.act4(upE)
        upE = self.bn4(upE)
        if self.drop_out:
            upE = self.dropout3(upE)

        return upE


class RadarMotionWarp(nn.Module):
    """Radar-velocity warp of the motion-guided attention branch.

    The dataset hands the network a ``(B, 3, H, W)`` plane aligned with the
    lidar range-image grid, holding where the PREVIOUS keyframe's radar return
    sat relative to the current one:

        ch0 ``dcol``   azimuth offset ``(col_prev - col_cur) / W``, wrapped to
                       the shortest path across the azimuth seam.
        ch1 ``drow``   range-bin offset ``(row_prev - row_cur) / H``.
        ch2 ``valid``  1.0 measured radar pixel, 0.5 beam-filled pixel,
                       0.0 nothing.

    Sampling a pre-frame pixel at ``cur_pixel + g * (dcol, drow)`` lets the
    temporal branch compare a moving object against its own t-1 position
    instead of against whatever happened to sit at the same bin.  Radar covers
    only ~1-3k of the 64x1920 pixels, so the gate is the load-bearing part:
    where no beam measured anything the offsets are zero and the branch must
    reduce to the plain motion-guided attention.

    Gate construction.  The spec asks for ``sigmoid`` of a zero-initialized
    1x1 conv, but ``sigmoid(0) == 0.5`` is *not* the identity, so the gate is
    re-centered to ``2 * sigmoid(...) - 1``: zero at initialization (exact
    identity, no perturbation of the warm-started features) with a live
    sigmoid gradient, and in ``(-1, 1)`` afterwards.  DECISION: re-centered
    sigmoid instead of a biased sigmoid, because the alternative either
    saturates the gate at step 0 or kills its gradient.

    Identity proof.  ``warped`` is measured against ``base``, an identity-
    resampled copy of ``pre_down`` on the same grid, so the residual
    ``warped - base`` is purely the effect of the offsets.  Zero offsets
    (empty pixels) therefore give ``pre_eff == pre_down`` regardless of the
    gate value, and the whole module is skipped when ``motion is None``, which
    makes a radar-free forward bit-identical to the baseline.
    """

    def __init__(self, pool_kernel=9):
        super(RadarMotionWarp, self).__init__()
        # Max-pooling the validity map across a wide kernel covers the gaps
        # between radar beams, so a moving object's feature blob can still be
        # pulled toward its t-1 position where nothing was measured.
        self.pool = nn.MaxPool2d(kernel_size=pool_kernel, stride=1,
                                 padding=pool_kernel // 2)
        self.gate = nn.Conv2d(1, 1, kernel_size=1)
        # Zero-init => gate == 0 => identity at step 0 (see class docstring).
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    @staticmethod
    def _identity_grid(batch, height, width, device, dtype):
        """Normalized sampling grid that reproduces a tensor at another size.

        With ``align_corners=False`` a normalized coordinate ``x`` maps to the
        continuous column ``(x + 1) / 2 * W - 0.5`` of the source.  Choosing
        ``x = 2 * ((col + 0.5) / width - 0.5)`` lands each feature pixel on its
        own position in the source grid, whatever the size ratio is -- so full
        resolution offsets can be added in normalized units directly.
        """
        col = (torch.arange(width, device=device, dtype=dtype) + 0.5) * (2.0 / width) - 1.0
        row = (torch.arange(height, device=device, dtype=dtype) + 0.5) * (2.0 / height) - 1.0
        grid_x = col.view(1, 1, width).expand(batch, height, width)
        grid_y = row.view(1, height, 1).expand(batch, height, width)
        return torch.stack((grid_x, grid_y), dim=-1)

    def forward(self, pre_down, motion):
        """Warp ``pre_down`` (B, C, h, w) with the full-resolution motion plane.

        ``motion`` is ``(B, 3, H, W)`` at the input resolution; the feature map
        is normally ``H/2 x W/2``.  Normalized coordinates make the full-grid
        offsets usable at the half-size map: an offset of one full-grid column
        is ``2 / W`` in normalized units either way.
        """
        if motion is None:
            return pre_down
        batch, chans, height, width = pre_down.shape
        if motion.shape[1] < 3:
            raise ValueError(
                "radar motion plane needs >= 3 channels (dcol, drow, valid), "
                "got {}".format(int(motion.shape[1])))
        if motion.shape[0] != batch:
            raise ValueError(
                "radar motion batch {} does not match the feature batch {}"
                .format(int(motion.shape[0]), int(batch)))
        motion = motion.to(dtype=pre_down.dtype, device=pre_down.device)

        grid = self._identity_grid(batch, height, width, pre_down.device,
                                   pre_down.dtype)
        gate = torch.sigmoid(self.gate(self.pool(motion[:, 2:3, ...])))
        gate = 2.0 * gate - 1.0
        # The gate lives at input resolution; average it onto the feature grid.
        gate = F.adaptive_avg_pool2d(gate, (height, width))

        # Read each feature pixel's own radar offset (bilinear, so a pixel
        # between two beams inherits a proportion of both).  Not dilated and
        # not renormalized: raw fractions of the grid.
        offsets = F.grid_sample(motion[:, 0:2, ...], grid, mode="bilinear",
                                padding_mode="zeros", align_corners=False)
        # `gate` stays (B, 1, h, w) for the residual blend, but the offsets go
        # to (B, h, w) before stacking: grid_sample wants the grid as
        # (B, h, w, 2), and keeping the channel axis would broadcast it into a
        # 5-D grid.
        g = gate[:, 0, ...]
        warp_grid = torch.stack((grid[..., 0] + 2.0 * g * offsets[:, 0, ...],
                                 grid[..., 1] + 2.0 * g * offsets[:, 1, ...]),
                                dim=-1)

        warped = F.grid_sample(pre_down, warp_grid, mode="bilinear",
                               padding_mode="zeros", align_corners=False)
        base = F.grid_sample(pre_down, grid, mode="bilinear",
                             padding_mode="zeros", align_corners=False)
        return pre_down + gate * (warped - base)


class RadarPresenceBias(nn.Module):
    """Radar-presence noise prior: an additive per-class logit bias.

    Radar returns are sparse (a few thousand of the 64x1920 range-image
    pixels), but where they DO exist they say something cheap and useful about
    the scene: a scatterer at that azimuth/range bin is a real object, not
    ground.  This module turns the motion plane's ``valid`` channel (ch2: 1.0
    measured, 0.5 beam-filled, 0.0 nothing) into a per-class score offset,
    max-pooled over a wide kernel so a scatterer nudges the whole blob it sits
    in rather than one pixel.

    Identity at step 0.  ``conv`` is a 1x1 projection whose weight AND bias are
    zero-initialized, so a fresh module adds exactly ``0`` and a warm-started
    run begins at the radar-free baseline's function -- the same philosophy as
    ``RadarMotionWarp``'s re-centered gate.  The bias then becomes whatever the
    data supports.

    The bias is added to the classifier's scores BEFORE the softmax, so it acts
    as a logit prior.  Nothing else about the network changes: MGABlock, the
    KNN stack, the U-net and the head are untouched, and the module is skipped
    entirely when no motion plane arrives.
    """

    def __init__(self, nclasses, pool_kernel=9):
        super(RadarPresenceBias, self).__init__()
        self.pool_kernel = pool_kernel
        self.conv = nn.Conv2d(1, nclasses, kernel_size=1)
        # Zero-init => the added term is exactly zero => identity at step 0.
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, scores, motion):
        """Add the presence prior to ``scores`` (B, nclasses, H, W)."""
        g = F.max_pool2d(motion[:, 2:3, ...], kernel_size=self.pool_kernel,
                         stride=1, padding=self.pool_kernel // 2)
        return scores + self.conv(g)


class NN(nn.Module):
    def __init__(self, nclasses, params):
        super(NN, self).__init__()
        self.nclasses = nclasses

        # The parser stacks 10 channels --
        #     range, x, y, z, intensity, rcs, velocity, rcs_prev, velocity_prev,
        #     valid -- but the network consumes ONLY range + xyz.  Radar is no
        # longer an input channel at all: it enters through `RadarMotionWarp`
        # as a velocity field on the temporal branch, so the convolutional
        # stack keeps its pre-radar shape and every radar-free checkpoint loads
        # unchanged.
        #
        # DECISION: `sensor.use_radar` / `radar_mode` / `radar_end_dim` are
        # IGNORED here.  They remain dataset-side switches (the parser still
        # emits the full stack and the radar raster), so old run configs --
        # including the empty-radar warm-start checkpoint's -- load without
        # error while the model stays radar-free in the input.
        self.in_chans = 4
        self.geom_idx = [0, 1, 2, 3]

        self.KNNBlock = KNNConvBlock(self.in_chans, 32)
        self.resBlock1 = ResBlock(32, 2 * 32, 0.2, pooling=True, drop_out=False)
        self.resBlock_pre = ResBlock(32, 2 * 32, 0.2, pooling=True, drop_out=False)
        self.resBlock7 = ResBlock(2 * 32, 2 * 2 * 32, 0.2, pooling=False)
        self.upBlock6 = UpBlock(2 * 2 * 32, 32, 0.2, drop_out=False)
        self.attentionBlock = MGABlock(64, 64) # motion guided attention
        # Radar velocity enters BETWEEN resBlock_pre and MGABlock: the pre-frame
        # features are shifted to the current frame's bin layout before the
        # motion-guided attention compares the two.
        #
        # `radar_warp` is a TOP-LEVEL arch key (`params` IS the ARCH dict).
        # A --radar-presence (W2 bias-only) run still receives the dataset
        # motion plane, so without this gate the warp would silently activate
        # beside the bias and confound the arm.  Default True keeps every
        # existing config -- and every pre-W2 checkpoint -- on the current
        # behavior.
        self.motion_warp = RadarMotionWarp() if params.get("radar_warp", True) else None

        # The 1x1 projection to class scores IS this network's dense layer.
        self.head_dim = 32
        self.logits = nn.Conv2d(self.head_dim, nclasses, kernel_size=(1, 1))
        # W2: optional radar-presence prior.  Created ONLY when the run config
        # asks for it, so a baseline run has no `presence` attribute at all and
        # its state dict stays exactly what a radar-free checkpoint holds.
        if params.get("radar_presence", False):
            self.presence = RadarPresenceBias(nclasses)

    def forward(self, x, pre_x, motion=None, proj_mask=None, pre_mask=None):
        # Current frame: range + xyz only.  The remaining input channels (lidar
        # intensity and the whole radar stack) are dropped by index, exactly as
        # the intensity channel always was.
        x = x[:, self.geom_idx, ...].clone()
        # The previous frame only feeds the motion-offset branch, which needs
        # range + xyz.
        pre_x = pre_x[:, self.geom_idx, ...].clone()

        # `proj_mask` is the (B,1,H,W) lidar validity mask; it cannot travel
        # inside `x` because the channel slice above drops it.  The pre-frame
        # has no mask of its own in the dataset tuple, so `KNN_conv` falls back
        # to the -1 padding sentinel for it.
        KNNBlock, pre_KNNBlock = self.KNNBlock(x, pre_x, mask=proj_mask,
                                               pre_mask=pre_mask)

        down, down_skip = self.resBlock1(KNNBlock)
        pre_down, _ = self.resBlock_pre(pre_KNNBlock)
        # DECISION: `modules/user.py` -- the inference path behind infer.py, and
        # outside this change's file scope -- still hands the `radar_mode: end`
        # vector over as the third POSITIONAL argument.  That vector is 2-D
        # (B, RADAR_END_DIM), not a (B, 3, H, W) plane, and the model consumes no
        # radar vector any more, so anything that is not a plane on this grid is
        # read as "no motion": inference keeps running as the radar-free baseline
        # instead of crashing inside grid_sample.  The plane is the FULL input
        # grid (H, W); `pre_down` is already half that, and `RadarMotionWarp`
        # resamples the offsets onto it in normalized coordinates.
        if motion is not None and (motion.dim() != 4 or motion.shape[1] < 3
                                   or tuple(motion.shape[2:])
                                   != tuple(x.shape[2:])):
            motion = None
        if motion is not None and self.motion_warp is not None:
            pre_down = self.motion_warp(pre_down, motion)
        down = self.attentionBlock(down, pre_down)
        bottom = self.resBlock7(down)
        up = self.upBlock6(bottom, down_skip)

        logits = self.logits(up)
        # `getattr` rather than `self.presence`: a baseline NN never sets the
        # attribute, and nn.Module.__getattr__ would raise for it.
        presence = getattr(self, "presence", None)
        if presence is not None and motion is not None:
            logits = presence(logits, motion)
        logits = F.softmax(logits, dim=1)

        return logits


def _checkpoint_state_dict(ckpt):
    """Pull the parameter dict out of whatever container a checkpoint used."""
    if isinstance(ckpt, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key]
    return ckpt


def load_pretrained_compat(model, ckpt, verbose=True):
    """Warm-start `model` from a checkpoint whose shapes may differ slightly.

    Two mismatches this exists for:

    1. ``KNNBlock.range_weight`` has MORE input channels in the checkpoint than
       the model (e.g. 6 vs 4).  The extra channels were radar brightness fed
       *zeros* in the empty-radar run, so their weights never received gradient
       and slicing ``[:4]`` reproduces the checkpoint's function exactly.
    2. Keys the new model has but the checkpoint does not (``motion_warp.*``),
       which stay at their zero-initialized identity values.

    Returns a dict summarizing what was sliced, missing and unexpected so
    callers can log it.  Unmatched *shapes* that cannot be sliced are reported
    and skipped rather than silently loading garbage.
    """
    state = _checkpoint_state_dict(ckpt)
    # A DataParallel checkpoint stores every tensor under `module.`, while the
    # warm-start target is usually unwrapped.  Strip a uniform prefix instead of
    # reporting the whole checkpoint as unexpected.
    if state and all(name.startswith("module.") for name in state):
        state = {name[len("module."):]: value for name, value in state.items()}
    model_state = model.state_dict()
    sliced, missing, unexpected, skipped = [], [], [], []
    fixed = {}
    for name, tensor in state.items():
        if name not in model_state:
            # Report it, but still hand it to load_state_dict(strict=False),
            # which drops it.  The historical strict load failed loudly on such
            # a key; now it is a named line in the warm-start report.
            unexpected.append(name)
            fixed[name] = tensor
            continue
        target = model_state[name]
        if not (hasattr(tensor, "shape") and hasattr(target, "shape")):
            # Not something we can compare shapes on (a stub payload in the
            # numpy-only tests); hand it to load_state_dict unchanged.
            fixed[name] = tensor
            continue
        if tensor.shape == target.shape:
            fixed[name] = tensor
            continue
        # Wider checkpoint => drop the extra input channels.  Only the KNN
        # input weight is expected to need this; anything else is a real bug.
        if (tensor.dim() == target.dim() and tensor.shape[0] > target.shape[0]
                and tuple(tensor.shape[1:]) == tuple(target.shape[1:])):
            remapped = (_knn_range_weight(tensor, target)
                        if name.endswith("range_weight") else None)
            if remapped is not None:
                fixed[name] = remapped
                sliced.append("{}: {} -> {} (channel-major columns dropped, "
                              "function preserved)"
                              .format(name, tuple(tensor.shape),
                                      tuple(target.shape)))
            else:
                fixed[name] = tensor[:target.shape[0]].clone()
                sliced.append("{}: {} -> {}".format(name, tuple(tensor.shape),
                                                    tuple(target.shape)))
        else:
            skipped.append("{}: ckpt {} vs model {}".format(
                name, tuple(tensor.shape), tuple(target.shape)))
    for name in model_state:
        if name not in fixed and name not in state:
            missing.append(name)
    model.load_state_dict(fixed, strict=False)
    if verbose:
        print("[load_pretrained_compat] sliced {} tensor(s)".format(len(sliced)))
        for line in sliced:
            print("  sliced   {}".format(line))
        if skipped:
            print("[load_pretrained_compat] SKIPPED {} incompatible tensor(s)"
                  .format(len(skipped)))
            for line in skipped:
                print("  skipped  {}".format(line))
        print("[load_pretrained_compat] missing {} key(s) (left at init)"
              .format(len(missing)))
        for name in missing:
            print("  missing  {}".format(name))
        print("[load_pretrained_compat] unexpected {} key(s)"
              .format(len(unexpected)))
        for name in unexpected:
            print("  unexpected {}".format(name))
    return {"sliced": sliced, "missing": missing,
            "unexpected": unexpected, "skipped": skipped}


def _knn_range_weight(tensor, target):
    """Re-map a checkpoint ``KNNBlock.range_weight`` onto a narrower input.

    ``KNNConvBlock.KNN_conv`` consumes it as
    ``matmul(range_weight.view(out_shape, -1), unfold_inputs)``, and
    ``unfold_inputs`` is gathered channel-major
    (``new_knn_idx = cat([knn_idx + c * search_dim ...])``).  Because
    ``view(out_shape, -1)`` flattens a ``(in_chans, out, k, k)`` tensor, a plain
    ``[:4]`` slice re-pairs weight rows with input channels and CHANGES the
    function (measured: max |diff| = 74.6 downstream).  The exact equivalent for
    a checkpoint whose extra channels were fed zeros is to keep the output-row
    mapping and drop the trailing channel-major columns instead.

    Returns None when the shapes do not describe that case.
    """
    if tensor.dim() != 4 or target.dim() != 4:
        return None
    if tuple(tensor.shape[1:]) != tuple(target.shape[1:]):
        return None
    if tensor.shape[0] <= target.shape[0]:
        return None
    out, k, w = target.shape[1], target.shape[2], target.shape[3]
    rows = tensor.reshape(out, -1)
    cols = target.shape[0] * k * w
    if rows.shape[1] <= cols:
        return None
    return rows[:, :cols].reshape(target.shape).contiguous()


def _compat_summary(report):
    """One-line summary of a :func:`load_pretrained_compat` report.

    The verbose print inside the helper lists every key; callers that just want a
    line in the training log use this, and it keeps `skipped` loud because a
    skipped tensor means weights were NOT loaded -- the one outcome that must
    never pass unnoticed.
    """
    parts = []
    for key, word in (("sliced", "sliced"), ("missing", "fresh"),
                      ("unexpected", "ignored"), ("skipped", "SKIPPED")):
        entries = report.get(key) or []
        if entries:
            parts.append("{} {}".format(word, len(entries)))
    return ", ".join(parts) if parts else "exact match"
