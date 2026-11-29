#!/usr/bin/env python3

# This file is covered by the LICENSE file in the root of this project.

import numpy as np
import torch


class iouEval:
    def __init__(self, n_classes, device, ignore=None):
        self.n_classes = n_classes
        self.device = device
        # if ignore is larger than n_classes, consider no ignoreIndex
        self.ignore = torch.tensor(ignore).long()
        self.include = torch.tensor(
            [n for n in range(self.n_classes) if n not in self.ignore]).long()
        print("[IOU EVAL] IGNORE: ", self.ignore)
        print("[IOU EVAL] INCLUDE: ", self.include)
        self.reset()

    def num_classes(self):
        return self.n_classes

    def reset(self):
        self.conf_matrix = torch.zeros(
            (self.n_classes, self.n_classes), device=self.device).long()
        self.ones = None
        self.last_scan_size = None  # for when variable scan size is used

    def addBatch(self, x, y):  # x=preds, y=targets
        # if numpy, pass to pytorch
        # to tensor
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(np.array(x)).long().to(self.device)
        if isinstance(y, np.ndarray):
            y = torch.from_numpy(np.array(y)).long().to(self.device)

        # sizes should be "batch_size x H x W"
        x_row = x.reshape(-1)  # de-batchify
        y_row = y.reshape(-1)  # de-batchify

        # idxs are labels and predictions
        idxs = torch.stack([x_row, y_row], dim=0)

        # ones is what I want to add to conf when I
        if self.ones is None or self.last_scan_size != idxs.shape[-1]:
            self.ones = torch.ones((idxs.shape[-1]), device=self.device).long()
            self.last_scan_size = idxs.shape[-1]

        # make confusion matrix (cols = gt, rows = pred)
        self.conf_matrix = self.conf_matrix.index_put_(
            tuple(idxs), self.ones, accumulate=True)

        # print(self.tp.shape)
        # print(self.fp.shape)
        # print(self.fn.shape)

    def getStats(self):
        # remove fp and fn from confusion on the ignore classes cols and rows
        # Note: use float32 on XPU (float64 sum triggers an incompatible SYCL kernel)
        conf = self.conf_matrix.clone().float()
        conf[self.ignore] = 0
        conf[:, self.ignore] = 0

        # get the clean stats
        tp = conf.diag()
        fp = conf.sum(dim=1) - tp
        fn = conf.sum(dim=0) - tp
        return tp, fp, fn

    def getIoU(self):
        tp, fp, fn = self.getStats()
        intersection = tp
        union = tp + fp + fn + 1e-15
        iou = intersection / union
        iou_mean = (intersection[self.include] / union[self.include]).mean()
        return iou_mean, iou  # returns "iou mean", "iou per class" ALL CLASSES

    def getacc(self):
        tp, fp, fn = self.getStats()
        total_tp = tp.sum()
        total = tp[self.include].sum() + fp[self.include].sum() + 1e-15
        acc_mean = total_tp / total
        return acc_mean  # returns "acc mean"

    def getClassMetrics(self):
        """Per-class precision, recall, F1 and macro-F1.

        precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2PR/(P+R).  A class
        with no support (TP+FP+FN == 0) reports 0.0 for all three and is left
        out of the macro average, exactly like getIoU() only averages
        `self.include`.

        Returns (precision, recall, f1, f1_macro); the first three are
        per-class tensors covering ALL classes, `f1_macro` is a scalar.
        """
        tp, fp, fn = self.getStats()
        precision = tp / (tp + fp + 1e-15)
        recall = tp / (tp + fn + 1e-15)
        f1 = 2.0 * precision * recall / (precision + recall + 1e-15)
        support = tp + fp + fn
        f1[support <= 0] = 0.0
        # macro average over the classes that were actually seen
        seen = support[self.include] > 0
        if seen.any():
            f1_macro = (f1[self.include][seen]).mean()
        else:
            f1_macro = torch.zeros((), device=self.device)
        return precision, recall, f1, f1_macro

    def getPrecision(self):
        """Per-class precision TP/(TP+FP) for ALL classes (0.0 without support)."""
        precision, _recall, _f1, _macro = self.getClassMetrics()
        return precision

    def getRecall(self):
        """Per-class recall TP/(TP+FN) for ALL classes (0.0 without support)."""
        _precision, recall, _f1, _macro = self.getClassMetrics()
        return recall

    def getF1(self):
        """Returns "f1 macro avg", "f1 per class" -- mirrors getIoU()."""
        _precision, _recall, f1, f1_macro = self.getClassMetrics()
        return f1_macro, f1
