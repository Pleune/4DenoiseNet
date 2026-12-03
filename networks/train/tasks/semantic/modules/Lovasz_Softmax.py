"""

MIT License

Copyright (c) 2018 Maxim Berman
Copyright (c) 2020 Tiago Cortinhal, George Tzelepis and Eren Erdal Aksoy


Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

"""
import torch
import torch.nn as nn
# Variable is no longer needed (tensors support autograd natively)


try:
    from itertools import ifilterfalse
except ImportError:
    from itertools import filterfalse as ifilterfalse


def isnan(x):
    return x != x


def mean(l, ignore_nan=False, empty=0):
    """
    nanmean compatible with generators.
    """
    l = iter(l)
    if ignore_nan:
        l = ifilterfalse(isnan, l)
    try:
        n = 1
        acc = next(l)
    except StopIteration:
        if empty == 'raise':
            raise ValueError('Empty mean')
        return empty
    for n, v in enumerate(l, 2):
        acc += v
    if n == 1:
        return acc
    return acc / n


def lovasz_grad(gt_sorted):
    """
    Computes gradient of the Lovasz extension w.r.t sorted errors
    See Alg. 1 in paper
    """
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1 - gt_sorted).float().cumsum(0)
    jaccard = 1. - intersection / union
    if p > 1:  # cover 1-pixel case
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


def lovasz_softmax(probas, labels, classes='present', per_image=False, ignore=None):
    """
    Multi-class Lovasz-Softmax loss
      probas: [B, C, H, W] Variable, class probabilities at each prediction (between 0 and 1).
              Interpreted as binary (sigmoid) output with outputs of size [B, H, W].
      labels: [B, H, W] Tensor, ground truth labels (between 0 and C - 1)
      classes: 'all' for all, 'present' for classes present in labels, or a list of classes to average.
      per_image: compute the loss per image instead of per batch
      ignore: void class labels
    """
    if per_image:
        loss = mean(lovasz_softmax_flat(*flatten_probas(prob.unsqueeze(0), lab.unsqueeze(0), ignore), classes=classes)
                    for prob, lab in zip(probas, labels))
    else:
        loss = lovasz_softmax_flat(*flatten_probas(probas, labels, ignore), classes=classes)
    return loss


def lovasz_softmax_flat(probas, labels, classes='present'):
    """
    Multi-class Lovasz-Softmax loss
      probas: [P, C] Variable, class probabilities at each prediction (between 0 and 1)
      labels: [P] Tensor, ground truth labels (between 0 and C - 1)
      classes: 'all' for all, 'present' for classes present in labels, or a list of classes to average.
    """
    if probas.numel() == 0:
        # only void pixels, the gradients should be 0
        return probas * 0.
    C = probas.size(1)
    losses = []
    class_to_sum = list(range(C)) if classes in ['all', 'present'] else classes
    # `classes == 'present'` used to ask the device "is class c empty?" once per
    # class -- one blocking device->host sync per class on the trainer's
    # critical path.  bincount counts exactly what `(labels == c).sum()` counted
    # (`labels` here is already ignore-filtered by flatten_probas, so an ignored
    # class still reports a count of 0 and is still skipped), so the set of
    # classes contributing to the loss -- and every number below -- is unchanged.
    present = (torch.bincount(labels.long(), minlength=C).tolist()
               if classes == 'present' else None)
    for c in class_to_sum:
        fg = (labels == c).float()  # foreground for class c
        if present is not None and present[c] == 0:
            continue
        if C == 1:
            if len(classes) > 1:
                raise ValueError('Sigmoid output possible only with 1 class')
            class_pred = probas[:, 0]
        else:
            class_pred = probas[:, c]
        errors = (fg - class_pred).abs()
        errors_sorted, perm = torch.sort(errors, 0, descending=True)
        perm = perm.data
        fg_sorted = fg[perm]
        # The dot product is deliberately computed on the CPU (float32 BLAS) --
        # a device dot would reduce in a different order.  `errors_sorted` is
        # grad-connected, so these stay plain `.cpu()` copies: packing them into
        # one concatenated buffer would add cat/slice nodes to the autograd
        # graph and change the backward work (and its cost).
        losses.append(torch.dot(errors_sorted.cpu(), lovasz_grad(fg_sorted.cpu())))
    # Each per-class dot product is a CPU scalar tensor.  Averaging them on the
    # CPU and copying the single result to the device replaces one host->device
    # copy per class plus a device-side add per class with cheap CPU adds.  The
    # arithmetic is the same sequential `acc += v` accumulation followed by one
    # division, and IEEE-754 float32 add/div are correctly rounded on both
    # sides, so the loss value -- and every gradient (each branch still gets
    # exactly 1/n) -- is unchanged.
    loss = mean(losses)
    return loss.to(probas.device) if isinstance(loss, torch.Tensor) else loss


def flatten_probas(probas, labels, ignore=None):
    """
    Flattens predictions in the batch
    """
    if probas.dim() == 3:
        # assumes output of a sigmoid layer
        B, H, W = probas.size()
        probas = probas.view(B, 1, H, W)
    B, C, H, W = probas.size()
    probas = probas.permute(0, 2, 3, 1).contiguous().view(-1, C)  # B * H * W, C = P, C
    labels = labels.view(-1)
    if ignore is None:
        return probas, labels
    valid = (labels != ignore)
    # Boolean-mask indexing gathers the same rows as `probas[valid.nonzero().squeeze()]`
    # (identical elements, identical order, pure gather -> identical bits) while
    # skipping the separate `nonzero` and `squeeze` launches.  The count sync that
    # `nonzero` did is still done inside the masked-index kernel, so no sync is
    # added or removed -- there are just fewer dispatches on the critical path.
    vprobas = probas[valid]
    vlabels = labels[valid]
    return vprobas, vlabels


class Lovasz_softmax(nn.Module):
    def __init__(self, classes='present', per_image=False, ignore=None):
        super(Lovasz_softmax, self).__init__()
        self.classes = classes
        self.per_image = per_image
        self.ignore = ignore

    def forward(self, probas, labels):
        return lovasz_softmax(probas, labels, self.classes, self.per_image, self.ignore)
