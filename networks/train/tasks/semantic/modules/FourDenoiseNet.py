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
        d[:, 0, :, :] = torch.sqrt(xy + z_points**2)
        d[:, 1, :, :] = torch.arctan2(torch.sqrt(xy), z_points**2) # elevation angle defined from Z-axis down
        d[:, 2, :, :] = torch.arctan2(y_points**2, x_points**2)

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


class NN(nn.Module):
    def __init__(self, nclasses, params):
        super(NN, self).__init__()
        self.nclasses = nclasses

        # Optional radar fusion.  The parser stacks `range, x, y, z[, rcs,
        # velocity], intensity`; the network deliberately drops the lidar
        # intensity channel (it always has -- the KNN block only ever saw
        # range + xyz), so the lidar-only input width is 4 and adding radar
        # makes it 6.  With the flag off `in_chans == 4` and every tensor here
        # keeps its historical shape, so checkpoints trained before radar
        # existed still load.
        #
        # `radar_mode` says WHERE radar enters:
        #   "image"  two radar channels are appended to the CNN input (5 -> 7).
        #   "end"    the CNN input stays at 5 channels and an AGGREGATED
        #            per-scan radar vector is concatenated to the head -- the
        #            1x1 conv that projects each pixel's feature vector to the
        #            class scores, i.e. this architecture's dense layer.
        sensor = params.get("dataset", {}).get("sensor", {})
        self.use_radar = bool(sensor.get("use_radar", False))
        self.radar_mode = (str(sensor.get("radar_mode", "image"))
                           if self.use_radar else None)
        if self.radar_mode not in (None, "image", "end"):
            raise ValueError(
                "sensor.radar_mode must be \"image\" or \"end\", got {!r}"
                .format(self.radar_mode))
        if self.radar_mode == "end" and "radar_end_dim" not in sensor:
            raise ValueError(
                "radar_mode: end requires sensor.radar_end_dim (the width of "
                "the aggregated radar vector); regenerate the run config with "
                "--radar-end")
        self.radar_end_dim = (int(sensor["radar_end_dim"])
                              if self.radar_mode == "end" else 0)
        in_chans = 4 + (2 if self.radar_mode == "image" else 0)
        self.in_chans = in_chans
        # Channel layout of the input tensor (see NuScenes._stack_channels):
        #     range, x, y, z, intensity, rcs, velocity
        # The geometry branch takes range+xyz; the lidar intensity at index 4 is
        # DELIBERATELY skipped (it always was -- the KNN block only ever saw
        # range+xyz), and the radar pair sits at 5/6.  Selecting by explicit
        # index rather than a contiguous slice means the layout can grow again
        # without silently feeding the wrong channel to the convolution.
        self.geom_idx = [0, 1, 2, 3]
        self.radar_idx = [5, 6] if self.radar_mode == "image" else []
        self.input_idx = self.geom_idx + self.radar_idx

        self.KNNBlock = KNNConvBlock(in_chans, 32)
        self.resBlock1 = ResBlock(32, 2 * 32, 0.2, pooling=True, drop_out=False)
        self.resBlock_pre = ResBlock(32, 2 * 32, 0.2, pooling=True, drop_out=False)
        self.resBlock7 = ResBlock(2 * 32, 2 * 2 * 32, 0.2, pooling=False)
        self.upBlock6 = UpBlock(2 * 2 * 32, 32, 0.2, drop_out=False)
        self.attentionBlock = MGABlock(64, 64) # motion guided attention

        # The 1x1 projection to class scores IS this network's dense layer: it
        # reads one feature vector per pixel.  In `radar_mode: end` the
        # aggregated radar vector is concatenated to that vector, so the head
        # widens by `radar_end_dim` while the convolutional stack is untouched.
        self.head_dim = 32 + self.radar_end_dim
        self.logits = nn.Conv2d(self.head_dim, nclasses, kernel_size=(1, 1))

    def _radar_context(self, radar, feat):
        """Broadcast the per-scan radar vector over the feature map.

        ``radar`` is ``(B, radar_end_dim)``; it becomes ``(B, N, H, W)`` so it
        concatenates onto every pixel's feature vector -- the same vector for
        every pixel of a scan, which is what "feed the scan-level radar summary
        to the dense layer" means.
        """
        if radar is None:
            raise ValueError(
                "radar_mode 'end' needs the per-scan radar vector, but the "
                "loader sent none; the dataset must run with radar_mode: end")
        if radar.shape[-1] != self.radar_end_dim:
            raise ValueError(
                "radar vector width {} does not match the head width "
                "radar_end_dim {} -- the config and the parser disagree"
                .format(int(radar.shape[-1]), self.radar_end_dim))
        if radar.shape[0] != feat.shape[0]:
            raise ValueError(
                "radar vector batch {} does not match the input batch {}"
                .format(int(radar.shape[0]), int(feat.shape[0])))
        return radar.to(dtype=feat.dtype, device=feat.device).view(
            feat.shape[0], self.radar_end_dim, 1, 1).expand(
            feat.shape[0], self.radar_end_dim, feat.shape[-2], feat.shape[-1])

    def forward(self, x, pre_x, radar=None, proj_mask=None, pre_mask=None):
        # Current frame: range + xyz, plus the radar pair when enabled.  The
        # lidar intensity channel is skipped by index, exactly as it always was
        # (the KNN block only ever saw range+xyz).  The previous frame only
        # feeds the motion-offset branch, which needs range + xyz, so its radar
        # channels (if any) are not consumed here.
        x = x[:, self.input_idx, ...].clone()
        pre_x = pre_x[:, self.geom_idx, ...].clone()
         
        # `proj_mask` is the (B,1,H,W) lidar validity mask; it cannot travel
        # inside `x` because the channel slice above drops it.  The pre-frame
        # has no mask of its own in the dataset tuple, so `KNN_conv` falls back
        # to the -1 padding sentinel for it.
        KNNBlock, pre_KNNBlock = self.KNNBlock(x, pre_x, mask=proj_mask,
                                               pre_mask=pre_mask)

        down, down_skip = self.resBlock1(KNNBlock)
        pre_down, _ = self.resBlock_pre(pre_KNNBlock)
        down = self.attentionBlock(down, pre_down)
        bottom = self.resBlock7(down)
        up = self.upBlock6(bottom, down_skip)

        if self.radar_end_dim:
            up = torch.cat((up, self._radar_context(radar, up)), dim=1)

        logits = self.logits(up)
        logits = F.softmax(logits, dim=1)
        
        return logits
