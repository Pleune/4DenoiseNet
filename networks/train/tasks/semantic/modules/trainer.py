#!/usr/bin/env python3
# This file is covered by the LICENSE file in the root of this project.
import datetime
import os
import time
import importlib.util
import numpy as np
import cv2
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn

import torch.optim as optim
from matplotlib import pyplot as plt
from torch.autograd import Variable
from common.avgmeter import *
from common.logger import Logger
from common.sync_batchnorm.batchnorm import convert_model
from common.warmupLR import *
from tasks.semantic.modules.ioueval import *
from tasks.semantic.modules.FourDenoiseNet import *
#from tasks.semantic.modules.WeatherNet import *
from tasks.semantic.modules.Lovasz_Softmax import Lovasz_softmax

def keep_variance_fn(x):
    return x + 1e-3

def one_hot_pred_from_label(y_pred, labels):
    y_true = torch.zeros_like(y_pred)
    ones = torch.ones_like(y_pred)
    indexes = [l for l in labels]
    y_true[torch.arange(labels.size(0)), indexes] = ones[torch.arange(labels.size(0)), indexes]

    return y_true


def to_device(tensor, device):
    """
    Host -> device copy of one dataloader batch field.

    The copy is asynchronous only when the source tensor is pinned, which is
    the only case where `non_blocking=True` is both genuinely asynchronous and
    safe (an async copy of pageable host memory could otherwise read a buffer
    that was released together with the batch).  The nuScenes loader leaves
    `pin_memory` off on this host -- measured below in parser.py notes -- so
    these copies stay synchronous, exactly as they were before.
    """
    return tensor.to(device, non_blocking=tensor.is_pinned())


def split_batch(batch):
    """Unpack a dataloader batch without pinning its arity.

    The nuScenes parser emits 16 fields, plus a 17th -- the aggregated radar
    vector -- ONLY in `radar_mode: end`.  A fixed 16-name unpack cannot survive
    that extra element, so the fields this path needs are taken by position and
    the radar vector stays optional: the KITTI parser and every lidar-only or
    image-fusion batch simply yields None for it.

    Returns ``(in_vol, pre_in_vol, proj_mask, proj_labels, path_seq, path_name,
    radar_vec)``.
    """
    return (batch[0], batch[1], batch[2], batch[3], batch[5], batch[6],
            batch[16] if len(batch) > 16 else None)


def flush_batch_metrics(pending, *meters):
    """Read a whole group of per-batch metrics from the device in ONE transfer.

    ``pending`` holds ``(loss, accuracy, jaccard, n)`` tuples whose first three
    entries are 0-dim DEVICE tensors produced for one batch each.  Calling
    ``.item()`` on each of them meant three blocking device->host syncs per
    batch on the trainer's main thread, and since that thread is what limits
    throughput here, every sync also delayed launching the NEXT batch.

    ``torch.stack`` copies bits without doing arithmetic, so the numbers handed
    to the AverageMeters are the exact float32 values ``.item()`` returned, in
    the same per-batch order, and ``AverageMeter.update`` is called with the same
    ``n`` in the same sequence -- the reported loss/accuracy/IoU are unchanged.
    """
    if not pending:
        return
    flat = torch.stack([t for entry in pending for t in entry[:3]]).tolist()
    for k, entry in enumerate(pending):
        n = entry[3]
        meters[0].update(flat[3 * k], n)
        meters[1].update(flat[3 * k + 1], n)
        meters[2].update(flat[3 * k + 2], n)


def update_ratio_stats(param_groups):
    """Norm ratio between the last SGD update and the weights it was applied to.

    Same numbers as the historical inline loop, but the device->host traffic is
    collapsed from two blocking copies PER TENSOR (~156 per batch) into two
    ``torch.cat`` copies.  ``torch.cat`` and the slice views only move bytes --
    every ``np.linalg.norm`` still sees the same contiguous float32 values in the
    same order -- so ``update_mean``/``update_std`` are bit-identical.
    """
    weights, updates, lrs = [], [], []
    for group in param_groups:
        lr = group["lr"]
        for param in group["params"]:
            if param.grad is not None:
                weights.append(param.data.reshape(-1))
                updates.append(param.grad.reshape(-1))
                lrs.append(max(lr, 1e-10))
    if not weights:
        return np.zeros(1), np.zeros(1)
    sizes = [t.numel() for t in weights]
    w_all = torch.cat(weights).cpu().numpy()
    u_all = torch.cat(updates).cpu().numpy()
    ratios = []
    offset = 0
    for lr, size in zip(lrs, sizes):
        w = np.linalg.norm(w_all[offset:offset + size])
        update = np.linalg.norm(-lr * u_all[offset:offset + size])
        ratios.append(update / max(w, 1e-10))
        offset += size
    return np.array(ratios).mean(), np.array(ratios).std()


class SoftmaxHeteroscedasticLoss(torch.nn.Module):
    # Currently unused (the trainer optimises NLLLoss + Lovasz).  num_classes is
    # passed in so that re-enabling it cannot silently mismatch the head.
    def __init__(self, num_classes=20):
        super(SoftmaxHeteroscedasticLoss, self).__init__()
        self.num_classes = num_classes

    def forward(self, outputs, targets, eps=1e-5):
        mean, var = self.adf_softmax(*outputs)
        targets = torch.nn.functional.one_hot(targets, num_classes=self.num_classes).permute(0,3,1,2).float()

        precision = 1 / (var + eps)
        return torch.mean(0.5 * precision * (targets - mean) ** 2 + 0.5 * torch.log(var + eps))


def save_to_log(logdir, logfile, message):
    f = open(logdir + '/' + logfile, "a")
    f.write(message + '\n')
    f.close()
    return


def save_checkpoint(to_save, logdir, suffix=""):
    # Save the weights
    torch.save(to_save, logdir +
               "/FourDenoiseNet" + suffix)


class Trainer():
    def __init__(self, ARCH, DATA, datadir, logdir, path=None):
        # parameters
        self.ARCH = ARCH
        self.DATA = DATA
        self.datadir = datadir
        self.log = logdir
        self.path = path

        self.batch_time_t = AverageMeter()
        self.data_time_t = AverageMeter()
        self.batch_time_e = AverageMeter()
        self.epoch = 0

        # put logger where it belongs

        self.info = {"train_update": 0,
                     "train_loss": 0,
                     "train_acc": 0,
                     "train_iou": 0,
                     "valid_loss": 0,
                     "valid_acc": 0,
                     "valid_iou": 0,
                     "best_train_iou": 0,
                     "best_val_iou": 0}

        # get the data
        parser_path = (booger.TRAIN_PATH + '/tasks/semantic/dataset/' +
                       self.DATA["name"] + '/parser.py')
        spec = importlib.util.spec_from_file_location("parserModule", parser_path)
        parserModule = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(parserModule)
        self.parser = parserModule.Parser(root=self.datadir,
                                          train_sequences=self.DATA["split"]["train"],
                                          valid_sequences=self.DATA["split"]["valid"],
                                          test_sequences=None,
                                          split='train',
                                          labels=self.DATA["labels"],
                                          color_map=self.DATA["color_map"],
                                          learning_map=self.DATA["learning_map"],
                                          learning_map_inv=self.DATA["learning_map_inv"],
                                          sensor=self.ARCH["dataset"]["sensor"],
                                          max_points=self.ARCH["dataset"]["max_points"],
                                          batch_size=self.ARCH["train"]["batch_size"],
                                          workers=self.ARCH["train"]["workers"],
                                          gt=True,
                                          shuffle_train=True,
                                          files=self.DATA.get("files"),
                                          version=self.DATA.get("version", "v1.0-trainval"))

        # weights for loss (and bias)

        epsilon_w = self.ARCH["train"]["epsilon_w"]
        content = torch.zeros(self.parser.get_n_classes(), dtype=torch.float)
        for cl, freq in DATA["content"].items():
            x_cl = self.parser.to_xentropy(cl)  # map actual class to xentropy class
            content[x_cl] += freq
        self.loss_w = 1 / (content + epsilon_w)  # get weights
        for x_cl, w in enumerate(self.loss_w):  # ignore the ones necessary to ignore
            if DATA["learning_ignore"][x_cl]:
                # don't weigh
                self.loss_w[x_cl] = 0
        print("Loss weights from content: ", self.loss_w.data)

        with torch.no_grad():
            self.model = NN(self.parser.get_n_classes(), self.ARCH)

        self.tb_logger = Logger(self.log + "/tb") # no tensorflow, no logger

        # GPU?
        self.gpu = False
        self.multi_gpu = False
        self.n_gpus = 0
        self.model_single = self.model
        # XPU support: prefer xpu over cuda over cpu
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            self.device = torch.device("xpu")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        print("Training in device: ", self.device)

        self.gpu = self.device.type in ("cuda", "xpu")
        self.n_gpus = 1
        self.multi_gpu = False

        if self.gpu:
            self.model = self.model.to(self.device)
        if self.gpu and (torch.cuda.device_count() > 1 if self.device.type == "cuda" else torch.xpu.device_count() > 1):
            n = torch.cuda.device_count() if self.device.type == "cuda" else torch.xpu.device_count()
            print("Let's use", n, "GPUs!")
            self.model = nn.DataParallel(self.model)  # spread in gpus
            self.model = convert_model(self.model).to(self.device)  # sync batchnorm
            self.model_single = self.model.module  # single model to get weight names
            self.multi_gpu = True
            self.n_gpus = n

        self.criterion = nn.NLLLoss(weight=self.loss_w).to(self.device)
        self.ls = Lovasz_softmax(ignore=0).to(self.device)
        self.SoftmaxHeteroscedasticLoss = SoftmaxHeteroscedasticLoss(
            self.parser.get_n_classes()).to(self.device)
        # loss as dataparallel too (more images in batch)
        if self.n_gpus > 1:
            self.criterion = nn.DataParallel(self.criterion).to(self.device)
            self.ls = nn.DataParallel(self.ls).to(self.device)
            self.SoftmaxHeteroscedasticLoss = nn.DataParallel(self.SoftmaxHeteroscedasticLoss).to(self.device)
        self.optimizer = optim.SGD([{'params': self.model.parameters()}],
                                   lr=self.ARCH["train"]["lr"],
                                   momentum=self.ARCH["train"]["momentum"],
                                   weight_decay=self.ARCH["train"]["w_decay"])

        # Use warmup learning rate
        # post decay and step sizes come in epochs and we want it in steps
        steps_per_epoch = self.parser.get_train_size()
        up_steps = int(self.ARCH["train"]["wup_epochs"] * steps_per_epoch)
        final_decay = self.ARCH["train"]["lr_decay"] ** (1 / steps_per_epoch)
        self.scheduler = warmupLR(optimizer=self.optimizer,
                                  lr=self.ARCH["train"]["lr"],
                                  warmup_steps=up_steps,
                                  momentum=self.ARCH["train"]["momentum"],
                                  decay=final_decay)

        if self.path is not None:
            torch.nn.Module.dump_patches = True
            # weights_only=False: the checkpoint carries `info` (a dict holding
            # numpy scalars), not just tensors, so torch>=2.6's new default of
            # weights_only=True rejects it -- and resuming a run is the whole
            # point of `-p <logdir>`.  user.py already passes this for the
            # inference path; the training resume path was missed.
            w_dict = torch.load(path + "/FourDenoiseNet",
                                map_location=lambda storage, loc: storage,
                                weights_only=False)
            self.model.load_state_dict(w_dict['state_dict'], strict=True)
            self.optimizer.load_state_dict(w_dict['optimizer'])
            self.epoch = w_dict['epoch'] + 1
            self.scheduler.load_state_dict(w_dict['scheduler'])
            print("dict epoch:", w_dict['epoch'])
            self.info = w_dict['info']
            print("info", w_dict['info'])


    def calculate_estimate(self, epoch, iter):
        estimate = int((self.data_time_t.avg + self.batch_time_t.avg) * \
                       (self.parser.get_train_size() * self.ARCH['train']['max_epochs'] - (
                               iter + 1 + epoch * self.parser.get_train_size()))) + \
                   int(self.batch_time_e.avg * self.parser.get_valid_size() * (
                           self.ARCH['train']['max_epochs'] - (epoch)))
        return str(datetime.timedelta(seconds=estimate))

    @staticmethod
    def get_mpl_colormap(cmap_name):
        cmap = plt.get_cmap(cmap_name)
        # Initialize the matplotlib color map
        sm = plt.cm.ScalarMappable(cmap=cmap)
        # Obtain linear color range
        color_range = sm.to_rgba(np.linspace(0, 1, 256), bytes=True)[:, 2::-1]
        return color_range.reshape(256, 1, 3)

    @staticmethod
    def make_log_img(depth, mask, pred, gt, color_fn):
        # input should be [depth, pred, gt]
        # make range image (normalized to 0,1 for saving)
        depth = (cv2.normalize(depth, None, alpha=0, beta=1,
                               norm_type=cv2.NORM_MINMAX,
                               dtype=cv2.CV_32F) * 255.0).astype(np.uint8)
        out_img = cv2.applyColorMap(
            depth, Trainer.get_mpl_colormap('viridis')) * mask[..., None]
        # make label prediction
        pred_color = color_fn((pred * mask).astype(np.int32))
        out_img = np.concatenate([out_img, pred_color], axis=0)
        # make label gt
        gt_color = color_fn(gt)
        out_img = np.concatenate([out_img, gt_color], axis=0)
        return (out_img).astype(np.uint8)

    @staticmethod
    def save_to_log(logdir, logger, info, epoch, w_summary=False, model=None, img_summary=False, imgs=[]):
        # save scalars
        for tag, value in info.items():
            if 'valid_classes' in tag:
                # solve the bug of saving tensor type of value
                continue
            logger.scalar_summary(tag, value, epoch)

        # save summaries of weights and biases
        if w_summary and model:
            for tag, value in model.named_parameters():
                tag = tag.replace('.', '/')
                logger.histo_summary(tag, value.data.cpu().numpy(), epoch)
                if value.grad is not None:
                    logger.histo_summary(
                        tag + '/grad', value.grad.data.cpu().numpy(), epoch)

        if img_summary and len(imgs) > 0:
            directory = os.path.join(logdir, "predictions")
            if not os.path.isdir(directory):
                os.makedirs(directory)
            for i, img in enumerate(imgs):
                name = os.path.join(directory, str(i) + ".png")
                cv2.imwrite(name, img)

    def train(self):

        self.ignore_class = []
        for i, w in enumerate(self.loss_w):
            if w < 1e-10:
                self.ignore_class.append(i)
                print("Ignoring class ", i, " in IoU evaluation")
        self.evaluator = iouEval(self.parser.get_n_classes(),
                                 self.device, self.ignore_class)

        # train for n epochs
        for epoch in range(self.epoch, self.ARCH["train"]["max_epochs"]):

            # train for 1 epoch
            acc, iou, loss, update_mean,hetero_l = self.train_epoch(train_loader=self.parser.get_train_set(),
                                                           model=self.model,
                                                           criterion=self.criterion,
                                                           optimizer=self.optimizer,
                                                           epoch=epoch,
                                                           evaluator=self.evaluator,
                                                           scheduler=self.scheduler,
                                                           color_fn=self.parser.to_color,
                                                           report=self.ARCH["train"]["report_batch"],
                                                           show_scans=self.ARCH["train"]["show_scans"])

            # update info
            self.info["train_update"] = update_mean
            self.info["train_loss"] = loss
            self.info["train_acc"] = acc
            self.info["train_iou"] = iou
            self.info["train_hetero"] = hetero_l

            # remember best iou and save checkpoint
            state = {'epoch': epoch, 'state_dict': self.model.state_dict(),
                     'optimizer': self.optimizer.state_dict(),
                     'info': self.info,
                     'scheduler': self.scheduler.state_dict()
                     }
            save_checkpoint(state, self.log, suffix="")

            if self.info['train_iou'] > self.info['best_train_iou']:
                print("Best mean iou in training set so far, save model!")
                self.info['best_train_iou'] = self.info['train_iou']
                state = {'epoch': epoch, 'state_dict': self.model.state_dict(),
                         'optimizer': self.optimizer.state_dict(),
                         'info': self.info,
                         'scheduler': self.scheduler.state_dict()
                         }
                save_checkpoint(state, self.log, suffix="_train_best")

            if epoch % self.ARCH["train"]["report_epoch"] == 0:
                # evaluate on validation set
                print("*" * 80)
                acc, iou, loss, rand_img,hetero_l = self.validate(val_loader=self.parser.get_valid_set(),
                                                         model=self.model,
                                                         criterion=self.criterion,
                                                         evaluator=self.evaluator,
                                                         class_func=self.parser.get_xentropy_class_string,
                                                         color_fn=self.parser.to_color,
                                                         save_scans=self.ARCH["train"]["save_scans"])

                # update info
                self.info["valid_loss"] = loss
                self.info["valid_acc"] = acc
                self.info["valid_iou"] = iou
                self.info['valid_heteros'] = hetero_l

            # remember best iou and save checkpoint
            if self.info['valid_iou'] > self.info['best_val_iou']:
                print("Best mean iou in validation so far, save model!")
                print("*" * 80)
                self.info['best_val_iou'] = self.info['valid_iou']

                # save the weights!
                state = {'epoch': epoch, 'state_dict': self.model.state_dict(),
                         'optimizer': self.optimizer.state_dict(),
                         'info': self.info,
                         'scheduler': self.scheduler.state_dict()
                         }
                save_checkpoint(state, self.log, suffix="_valid_best")

            print("*" * 80)

            # save to log 
            Trainer.save_to_log(logdir=self.log,
                                logger=self.tb_logger,
                                info=self.info,
                                epoch=epoch,
                                w_summary=self.ARCH["train"]["save_summary"],
                                model=self.model_single,
                                img_summary=self.ARCH["train"]["save_scans"],
                                imgs=rand_img)

        print('Finished Training')

        return

    def train_epoch(self, train_loader, model, criterion, optimizer, epoch, evaluator, scheduler, color_fn, report=10,
                    show_scans=False):
        losses = AverageMeter()
        acc = AverageMeter()
        iou = AverageMeter()
        hetero_l = AverageMeter()
        update_ratio_meter = AverageMeter()

        # empty the cache to train now
        if self.gpu:
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            elif self.device.type == "xpu":
                torch.xpu.empty_cache()

        # switch to train mode
        model.train()

        end = time.time()
        report_batch = self.ARCH["train"]["report_batch"]
        # (loss, acc, iou, batch_size) device scalars, flushed in bulk below.
        pending = []
        for i, batch in enumerate(train_loader):
            (in_vol, pre_in_vol, proj_mask, proj_labels, path_seq, path_name,
             radar_vec) = split_batch(batch)
            # measure data loading time
            self.data_time_t.update(time.time() - end)
            if not self.multi_gpu and self.gpu:
                # `to_device` overlaps the copy when the loader hands over
                # pinned buffers and blocks otherwise; see its docstring.
                in_vol = to_device(in_vol, self.device)
                pre_in_vol = to_device(pre_in_vol, self.device)
            if self.gpu:
                proj_labels = to_device(proj_labels, self.device).long()
                if radar_vec is not None:
                    radar_vec = to_device(radar_vec, self.device)

            output = model(in_vol, pre_in_vol, radar_vec)
            loss_m = criterion(torch.log(output.clamp(min=1e-8)), proj_labels.long()) + self.ls(output, proj_labels.long())

            optimizer.zero_grad()
            if self.n_gpus > 1:
                idx = torch.ones(self.n_gpus).to(self.device)
                loss_m.backward(idx)
            else:
                loss_m.backward()
            optimizer.step()

            # measure accuracy and record loss
            with torch.no_grad():
                # `detach()` before `mean()` skips building an autograd node for
                # the reduction; the value is bit-identical to the previous
                # `loss_m.mean().detach()` (same kernel on the same tensor).
                loss = loss_m.detach().mean()
                evaluator.reset()
                argmax = output.argmax(dim=1)
                evaluator.addBatch(argmax, proj_labels)
                # One confusion-matrix pass yields both scalars; getacc() and
                # getIoU() used to each clone + sum the matrix separately.  The
                # per-class IoU vector is not needed here (validate() still
                # calls getIoU()), so this saves a clone, two axis sums, a diag
                # and a division per batch.
                accuracy, jaccard = evaluator.get_acc_iou()

            # Keep the three scalars on the device; `flush_batch_metrics` reads
            # the whole reporting group back with a single copy below.
            pending.append((loss, accuracy, jaccard, in_vol.size(0)))

            # measure elapsed time
            self.batch_time_t.update(time.time() - end)
            end = time.time()

            # get gradient updates and weights, so I can print the relationship of
            # their norms
            update_mean, update_std = update_ratio_stats(self.optimizer.param_groups)
            update_ratio_meter.update(update_mean)  # over the epoch

            if show_scans:
                # get the first scan in batch and project points
                mask_np = proj_mask[0].cpu().numpy()
                depth_np = in_vol[0][0].cpu().numpy()
                pred_np = argmax[0].cpu().numpy()
                gt_np = proj_labels[0].cpu().numpy()
                out = Trainer.make_log_img(depth_np, mask_np, pred_np, gt_np, color_fn)

                mask_np = proj_mask[1].cpu().numpy()
                depth_np = in_vol[1][0].cpu().numpy()
                pred_np = argmax[1].cpu().numpy()
                gt_np = proj_labels[1].cpu().numpy()
                out2 = Trainer.make_log_img(depth_np, mask_np, pred_np, gt_np, color_fn)

                out = np.concatenate([out, out2], axis=0)
                cv2.imshow("sample_training", out)
                cv2.waitKey(1)
            
            # Read the accumulated metrics back in one bulk copy, right before
            # they are printed, so the meters hold this batch's values and the
            # printed Loss/acc/IoU are exactly what they used to be.
            if i % report_batch == 0:
                lr = self.optimizer.param_groups[-1]["lr"]
                flush_batch_metrics(pending, losses, acc, iou)
                pending.clear()
                print('Lr: {lr:.3e} | '
                        'Update: {umean:.3e} mean,{ustd:.3e} std | '
                        'Epoch: [{0}][{1}/{2}] | '
                        'Time {batch_time.val:.3f} ({batch_time.avg:.3f}) | '
                        'Data {data_time.val:.3f} ({data_time.avg:.3f}) | '
                        'Loss {loss.val:.4f} ({loss.avg:.4f}) | '
                        'acc {acc.val:.3f} ({acc.avg:.3f}) | '
                        'IoU {iou.val:.3f} ({iou.avg:.3f}) | [{estim}]'.format(
                    epoch, i, len(train_loader), batch_time=self.batch_time_t,
                    data_time=self.data_time_t, loss=losses, acc=acc, iou=iou, lr=lr,
                    umean=update_mean, ustd=update_std, estim=self.calculate_estimate(epoch, i)))

                save_to_log(self.log, 'log.txt', 'Lr: {lr:.3e} | '
                                                    'Update: {umean:.3e} mean,{ustd:.3e} std | '
                                                    'Epoch: [{0}][{1}/{2}] | '
                                                    'Time {batch_time.val:.3f} ({batch_time.avg:.3f}) | '
                                                    'Data {data_time.val:.3f} ({data_time.avg:.3f}) | '
                                                    'Loss {loss.val:.4f} ({loss.avg:.4f}) | '
                                                    'acc {acc.val:.3f} ({acc.avg:.3f}) | '
                                                    'IoU {iou.val:.3f} ({iou.avg:.3f}) | [{estim}]'.format(
                    epoch, i, len(train_loader), batch_time=self.batch_time_t,
                    data_time=self.data_time_t, loss=losses, acc=acc, iou=iou, lr=lr,
                    umean=update_mean, ustd=update_std, estim=self.calculate_estimate(epoch, i)))

            # step scheduler
            scheduler.step()

        # the tail of the epoch: batches after the last reporting point
        flush_batch_metrics(pending, losses, acc, iou)
        pending.clear()

        return acc.avg, iou.avg, losses.avg, update_ratio_meter.avg,hetero_l.avg

    def validate(self, val_loader, model, criterion, evaluator, class_func, color_fn, save_scans):
        losses = AverageMeter()
        jaccs = AverageMeter()
        wces = AverageMeter()
        acc = AverageMeter()
        iou = AverageMeter()
        hetero_l = AverageMeter()
        rand_imgs = []

        # switch to evaluate mode
        model.eval()
        evaluator.reset()

        # empty the cache to infer in high res
        if self.gpu:
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            elif self.device.type == "xpu":
                torch.xpu.empty_cache()

        with torch.no_grad():
            end = time.time()
            # (loss, jaccard, wce, batch_size) device scalars; read back in bulk.
            pending = []
            report_batch = self.ARCH["train"]["report_batch"]
            for i, batch in enumerate(val_loader):
                (in_vol, pre_in_vol, proj_mask, proj_labels, path_seq,
                 path_name, radar_vec) = split_batch(batch)
                if not self.multi_gpu and self.gpu:
                    in_vol = to_device(in_vol, self.device)
                    proj_mask = to_device(proj_mask, self.device)
                    pre_in_vol = to_device(pre_in_vol, self.device)
                if self.gpu:
                    proj_labels = to_device(proj_labels, self.device).long()
                    if radar_vec is not None:
                        radar_vec = to_device(radar_vec, self.device)

                # compute output
                output = model(in_vol, pre_in_vol, radar_vec)
                log_out = torch.log(output.clamp(min=1e-8))
                jacc = self.ls(output, proj_labels)
                wce = criterion(log_out, proj_labels.long()) # RuntimeError: expected scalar type Long but found Int
                loss = wce + jacc

                # measure accuracy and record loss
                argmax = output.argmax(dim=1)
                evaluator.addBatch(argmax, proj_labels)
                pending.append((loss.mean().detach(), jacc.mean().detach(),
                                wce.mean().detach(), in_vol.size(0)))
                if len(pending) >= report_batch:
                    # Same values, same order -- one device->host copy instead
                    # of three blocking `.item()` syncs per batch.
                    flush_batch_metrics(pending, losses, jaccs, wces)
                    pending.clear()

                if save_scans:
                    # get the first scan in batch and project points
                    mask_np = proj_mask[0].cpu().numpy()
                    depth_np = in_vol[0][0].cpu().numpy()
                    pred_np = argmax[0].cpu().numpy()
                    gt_np = proj_labels[0].cpu().numpy()
                    out = Trainer.make_log_img(depth_np,
                                               mask_np,
                                               pred_np,
                                               gt_np,
                                               color_fn)
                    rand_imgs.append(out)

                # measure elapsed time
                self.batch_time_e.update(time.time() - end)
                end = time.time()

            accuracy = evaluator.getacc()
            jaccard, class_jaccard = evaluator.getIoU()
            flush_batch_metrics(pending, losses, jaccs, wces)
            pending.clear()
            acc.update(accuracy.item(), in_vol.size(0))
            iou.update(jaccard.item(), in_vol.size(0))

            print('Validation set:\n'
                    'Time avg per batch {batch_time.avg:.3f}\n'
                    'Loss avg {loss.avg:.4f}\n'
                    'Jaccard avg {jac.avg:.4f}\n'
                    'WCE avg {wces.avg:.4f}\n'
                    'Acc avg {acc.avg:.3f}\n'
                    'IoU avg {iou.avg:.3f}'.format(batch_time=self.batch_time_e,
                                                    loss=losses,
                                                    jac=jaccs,
                                                    wces=wces,
                                                    acc=acc, iou=iou))

            save_to_log(self.log, 'log.txt', 'Validation set:\n'
                                                'Time avg per batch {batch_time.avg:.3f}\n'
                                                'Loss avg {loss.avg:.4f}\n'
                                                'Jaccard avg {jac.avg:.4f}\n'
                                                'WCE avg {wces.avg:.4f}\n'
                                                'Acc avg {acc.avg:.3f}\n'
                                                'IoU avg {iou.avg:.3f}'.format(batch_time=self.batch_time_e,
                                                                            loss=losses,
                                                                            jac=jaccs,
                                                                            wces=wces,
                                                                            acc=acc, iou=iou))
            # print also classwise
            for i, jacc in enumerate(class_jaccard):
                print('IoU class {i:} [{class_str:}] = {jacc:.3f}'.format(
                    i=i, class_str=class_func(i), jacc=jacc))
                save_to_log(self.log, 'log.txt', 'IoU class {i:} [{class_str:}] = {jacc:.3f}'.format(
                    i=i, class_str=class_func(i), jacc=jacc))
                self.info["valid_classes/" + class_func(i)] = jacc

            # classification metrics beyond IoU/Acc, one metric per line so
            # tools/compare_runs.py can grep them (older logs lack these lines)
            precision, recall, f1, f1_macro = evaluator.getClassMetrics()
            for i in range(len(class_jaccard)):
                class_str = class_func(i)
                for metric, value in (('Precision', precision[i]),
                                      ('Recall', recall[i]),
                                      ('F1', f1[i])):
                    line = '{metric} class {i:} [{class_str:}] = {value:.3f}'.format(
                        metric=metric, i=i, class_str=class_str, value=value)
                    print(line)
                    save_to_log(self.log, 'log.txt', line)
                self.info["valid_precision/" + class_str] = precision[i]
                self.info["valid_recall/" + class_str] = recall[i]
                self.info["valid_f1/" + class_str] = f1[i]
            self.info["valid_f1"] = f1_macro
            print('F1 macro avg {f1:.3f}'.format(f1=f1_macro))
            save_to_log(self.log, 'log.txt',
                        'F1 macro avg {f1:.3f}'.format(f1=f1_macro))


        return acc.avg, iou.avg, losses.avg, rand_imgs, hetero_l.avg

