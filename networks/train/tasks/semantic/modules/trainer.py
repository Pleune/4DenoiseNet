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
# `_compat_summary` and `load_pretrained_compat` are underscore/compat helpers
# that a star-import cannot bring in (the leading underscore hides one of them
# from `import *`), and both warm-start paths below need them.
from tasks.semantic.modules.FourDenoiseNet import (_compat_summary,
                                                   load_pretrained_compat)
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

    The nuScenes parser emits 16 fields, plus up to two OPTIONAL trailing ones:
    the aggregated radar vector (`sensor.radar_mode: end`) and the
    ``(3, H, W)`` radar-motion plane (`sensor.radar_motion`).  A fixed 16-name
    unpack cannot survive either, so the fields this path needs are taken by
    position and the two extras are identified by SHAPE -- a 4-D tensor is the
    plane, anything else is the end vector -- which keeps working when a config
    emits only one of them, and yields None for both on the KITTI parser and on
    every lidar-only batch.

    Returns ``(in_vol, pre_in_vol, proj_mask, proj_labels, path_seq, path_name,
    radar_vec, radar_motion)``.  `radar_vec` is still reported because the
    dataset emits it, but the model no longer consumes it: radar reaches the
    network only through `radar_motion`.
    """
    radar_vec = None
    radar_motion = None
    for extra in batch[16:]:
        if radar_motion is None and extra.dim() == 4:
            radar_motion = extra
        elif radar_vec is None:
            radar_vec = extra
    return (batch[0], batch[1], batch[2], batch[3], batch[5], batch[6],
            radar_vec, radar_motion)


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


def load_resume_checkpoint(ckpt_path, model, optimizer, scheduler):
    """Restore model/optimizer/scheduler from a trainer checkpoint.

    Works on any file written by ``save_checkpoint`` -- the `last`
    (`FourDenoiseNet`), `_train_best`, `_valid_best`, or a per-epoch
    `FourDenoiseNet_epoch_<N>` -- because they all carry the same dict:
    ``{epoch, state_dict, optimizer, info, scheduler}``.

    Returns ``(epoch, info)``; the caller continues at ``epoch + 1``.  This is
    the shared loader for `--resume` (train.py / Trainer) and for
    tools/tests/test_checkpoint_resume.py, which exercises it on CPU with a
    tiny module.

    `weights_only=False`: the checkpoint carries `info` (a dict holding numpy
    scalars in real runs), which torch>=2.6's `weights_only=True` default
    rejects -- same reason the existing `-p` pretrained path passes it.
    ``map_location`` mirrors that path: storage stays on the device it was
    saved from, which is correct on the same machine (the resume use case).
    """
    ckpt = torch.load(ckpt_path,
                      map_location=lambda storage, loc: storage,
                      weights_only=False)
    missing = [k for k in ("epoch", "state_dict", "optimizer", "scheduler")
               if k not in ckpt]
    if missing:
        raise KeyError("%s is not a trainer checkpoint; missing keys: %s"
                       % (ckpt_path, ", ".join(missing)))
    # Same warm-start rule as the `-p` path: a checkpoint from an earlier
    # architecture (wider KNN input, no `motion_warp`) must still resume, and
    # the report tells the operator which tensors were sliced or left fresh.
    report = load_pretrained_compat(model, ckpt)
    print("warm start :", _compat_summary(report))
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    return int(ckpt["epoch"]), ckpt.get("info", {})


def mini_epoch_slices(epoch, train_size, chunk):
    """(start, end) train slice for `epoch` in mini-epoch mode.

    The train split is cut into `chunk`-sized disjoint chunks; the chunk for
    an epoch is ``c = epoch % ceil(train_size / chunk)`` so epochs past the
    last chunk WRAP CYCLICALLY, and `end` is clamped so the final chunk may
    be short (e.g. 25 items / chunk 10 -> [0,10) [10,20) [20,25) then wrap).
    `chunk <= 0` means mode off -> the whole split.

    Mini-epoch mode exists so validation blocks (and progress graphs) arrive
    every chunk instead of every full epoch; the keys come from
    `files.epoch_chunk_size`, written by tools/make_run_configs.py
    (--mini-chunk).  Pure stdlib on purpose: tools/tests/test_mini_chunk.py
    extracts this function from the module source with ast and drives it on a
    fake dataset, so it must never touch torch.
    """
    epoch, train_size, chunk = int(epoch), int(train_size), int(chunk)
    if train_size <= 0 or chunk <= 0:
        return (0, max(train_size, 0))
    n_chunks = -(-train_size // chunk)  # ceil
    start = (epoch % n_chunks) * chunk
    return (start, min(start + chunk, train_size))


def valid_slice(val_size, limit):
    """(start, end) validation slice: the fixed first `limit` val items.

    Deliberately epoch-INdependent: a constant subset makes every epoch's IoU
    comparable across the run (different subsets would make the curve jump).
    `limit <= 0` means mode off -> the full split; a limit beyond the split
    clamps to it.  Pure stdlib; see the note on mini_epoch_slices.
    """
    val_size, limit = int(val_size), int(limit)
    if val_size <= 0:
        return (0, max(val_size, 0))
    if limit <= 0:
        return (0, val_size)
    return (0, min(limit, val_size))


def mini_chunk_log_line(start, end, total):
    """Per-epoch marker written to log.txt: `mini chunk [a,b)/total`.

    Pure stdlib; see the note on mini_epoch_slices.
    """
    return "mini chunk [%d,%d)/%d" % (start, end, total)


class Trainer():
    def __init__(self, ARCH, DATA, datadir, logdir, path=None, resume=None):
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

        # Mini-epoch mode (tools/make_run_configs.py --mini-chunk/--mini-valid,
        # forwarded by tools/pipeline.sh): every epoch trains on ONE
        # deterministic `epoch_chunk_size`-keyframe chunk of the train split
        # (mini_epoch_slices wraps cyclically) and validates a FIXED
        # `epoch_valid_size` subset, so validation blocks arrive every chunk
        # and the curves stay comparable.  0/absent = off, and then every
        # loader below is exactly the parser's own loader.
        files_cfg = self.DATA.get("files") or {}
        self.mini_chunk = int(files_cfg.get("epoch_chunk_size") or 0)
        self.mini_valid = int(files_cfg.get("epoch_valid_size") or 0)
        if self.mini_chunk > 0 or self.mini_valid > 0:
            print("mini-epoch mode ON: %d-kf chunks, fixed %d-kf validation"
                  % (self.mini_chunk, self.mini_valid))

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
        # Mini-epoch mode note: these step counts come from the FULL train
        # loader (parser.get_train_size()), never from the per-chunk loader,
        # so a short chunk cannot make warmup_steps or the decay exponent
        # blow up, and the schedule is NEVER reset or re-warmed per chunk --
        # it simply continues across chunk boundaries.  Consequence: with
        # wup_epochs=1 and a 1000-kf chunk out of a ~14.5k-kf split, warmup
        # spans ~14.5 mini-epochs, i.e. the same number of optimizer steps
        # (same amount of data) as a full-data warmup.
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
            # Warm start, not a restore: the run may continue from a checkpoint
            # of a DIFFERENT architecture (e.g. the radar-empty run whose KNN
            # input weight has 6 channels, or a checkpoint predating
            # `motion_warp`).  `load_pretrained_compat` slices the wider tensor
            # and leaves the new zero-initialized modules alone, which preserves
            # the checkpoint's function; a strict load would refuse the very
            # comparison this experiment needs.
            report = load_pretrained_compat(self.model, w_dict)
            print("warm start :", _compat_summary(report))
            self.optimizer.load_state_dict(w_dict['optimizer'])
            self.epoch = w_dict['epoch'] + 1
            self.scheduler.load_state_dict(w_dict['scheduler'])
            print("dict epoch:", w_dict['epoch'])
            self.info = w_dict['info']
            print("info", w_dict['info'])

        if resume is not None:
            # `--resume <ckpt>` (train.py): load one explicit checkpoint file --
            # any suffix, including a per-epoch `FourDenoiseNet_epoch_<N>` --
            # restoring weights, optimizer, scheduler and info so the epoch
            # loop continues where the interrupted run stopped.  train.py has
            # already rejected the exhausted case (epoch+1 >= max_epochs) and
            # the mutual exclusion with `--pretrained`, so only the happy path
            # reaches here.
            epoch, info = load_resume_checkpoint(resume, self.model,
                                                 self.optimizer,
                                                 self.scheduler)
            self.epoch = epoch + 1
            self.info = info
            print("Resumed from", resume, "-> next epoch", self.epoch)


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

    def _mini_train_loader(self, epoch):
        """Chunk loader for this (mini-)epoch -- see mini_epoch_slices above.

        Returns ``(loader, log_line)``; BOTH are None when mini mode is off
        (or cannot apply), so train() hands the parser's own loader to
        train_epoch() untouched.  The chunk loader mirrors the parser's train
        DataLoader attribute-for-attribute (batch_size, shuffle, num_workers,
        drop_last -- both parsers pass exactly these); only the dataset is
        swapped for a torch.utils.data.Subset over the SAME underlying dataset
        object, so samples, transforms and collation are unchanged.  A new
        loader per epoch is required because the slice depends on the epoch;
        get_train_set() itself just returns the parser's stored loader.

        `shuffle` is INFERRED from the base loader's sampler, not read off an
        attribute: a torch DataLoader has no `.shuffle` (the flag is folded
        into the sampler it builds), so `base.shuffle` raised
        `AttributeError: 'DataLoader' object has no attribute 'shuffle'` on the
        first batch of every mini-epoch run.  A RandomSampler means the base
        was built with shuffle=True (the train loaders of both the
        mantruckscenes and nuscenes parsers); a SequentialSampler means
        shuffle=False.
        """
        if self.mini_chunk <= 0:
            return None, None
        base = self.parser.get_train_set()
        dataset = getattr(self.parser, "train_dataset", None)
        if dataset is None:
            dataset = getattr(base, "dataset", None)
        if dataset is None or len(dataset) == 0:
            return None, None
        train_size = len(dataset)
        start, end = mini_epoch_slices(epoch, train_size, self.mini_chunk)
        line = mini_chunk_log_line(start, end, train_size)
        if end - start >= train_size:
            return None, line  # chunk covers the whole split
        subset = torch.utils.data.Subset(dataset, range(start, end))
        return torch.utils.data.DataLoader(
            subset,
            batch_size=base.batch_size,
            shuffle=isinstance(base.sampler, torch.utils.data.RandomSampler),
            num_workers=base.num_workers,
            drop_last=base.drop_last), line

    def _mini_valid_loader(self):
        """The fixed first `epoch_valid_size` val items as a Subset loader when
        mini validation is on (identical every epoch -- see valid_slice above),
        else None so train() uses the parser's own loader.  Mirrors the
        parser's val DataLoader attributes, and `shuffle` is INFERRED from the
        base loader's sampler rather than read off an attribute -- a DataLoader
        has no `.shuffle`, so `base.shuffle` used to raise
        `AttributeError: 'DataLoader' object has no attribute 'shuffle'`.  Val
        loaders are built shuffle=False -> SequentialSampler, so the inferred
        value is False and the subset iteration stays deterministic.
        """
        if self.mini_valid <= 0:
            return None
        base = self.parser.get_valid_set()
        dataset = getattr(self.parser, "valid_dataset", None)
        if dataset is None:
            dataset = getattr(base, "dataset", None)
        if dataset is None or len(dataset) == 0:
            return None
        val_size = len(dataset)
        start, end = valid_slice(val_size, self.mini_valid)
        if end - start >= val_size:
            return None
        subset = torch.utils.data.Subset(dataset, range(start, end))
        return torch.utils.data.DataLoader(
            subset,
            batch_size=base.batch_size,
            shuffle=isinstance(base.sampler, torch.utils.data.RandomSampler),
            num_workers=base.num_workers,
            drop_last=base.drop_last)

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

            # train for 1 epoch; in mini-epoch mode a chunk Subset loader
            # replaces the parser's loader, and the chunk range is recorded in
            # log.txt so a reader can map epoch N -> keyframes.  The parser's
            # get_train_set() stays the DEFAULT branch: off mode is literally
            # the original call, and tools/tests/
            # test_mantruckscenes_trainer_path.py pins that call site.
            mini_loader, mini_line = self._mini_train_loader(epoch)
            if mini_line is not None:
                print("epoch %d |" % epoch, mini_line)
                save_to_log(self.log, 'log.txt', mini_line)
            acc, iou, loss, update_mean,hetero_l = self.train_epoch(train_loader=self.parser.get_train_set() if mini_loader is None else mini_loader,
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
                # evaluate on validation set; mini-epoch mode swaps in the
                # FIXED subset (see _mini_valid_loader), keeping the parser
                # loader as the default branch for the same reason as above.
                mini_val = self._mini_valid_loader()
                acc, iou, loss, rand_img,hetero_l = self.validate(val_loader=self.parser.get_valid_set() if mini_val is None else mini_val,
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

            # Durable per-epoch checkpoint.  Unlike `FourDenoiseNet` (the
            # `last` file, overwritten every epoch) this file is never touched
            # again, so `--resume` can restart from ANY completed epoch.  It is
            # written at the END of the iteration -- after validation -- so
            # `info` also holds this epoch's valid_* metrics; a crash during
            # epoch N+1's validation still leaves epoch N resumable here and
            # `last` (saved earlier in the loop) resumable at epoch N+1's
            # weights.  Same dict shape as the saves above; the existing
            # last/train_best/valid_best behavior is untouched.  With
            # max_epochs <= 100 and ~5 MB per file, keeping every epoch costs
            # at most ~500 MB -- no pruning on purpose.
            save_checkpoint({'epoch': epoch,
                             'state_dict': self.model.state_dict(),
                             'optimizer': self.optimizer.state_dict(),
                             'info': self.info,
                             'scheduler': self.scheduler.state_dict()},
                            self.log, suffix="_epoch_" + str(epoch))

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
             radar_vec, radar_motion) = split_batch(batch)
            # measure data loading time
            self.data_time_t.update(time.time() - end)
            if not self.multi_gpu and self.gpu:
                # `to_device` overlaps the copy when the loader hands over
                # pinned buffers and blocks otherwise; see its docstring.
                in_vol = to_device(in_vol, self.device)
                pre_in_vol = to_device(pre_in_vol, self.device)
            if self.gpu:
                proj_labels = to_device(proj_labels, self.device).long()
                if radar_motion is not None:
                    radar_motion = to_device(radar_motion, self.device)

            # `radar_vec` is deliberately NOT passed: the aggregated radar vector
            # was the `radar_mode: end` fusion input, and that fusion measured
            # worse than the baseline.  The only radar signal the model sees is
            # the velocity plane, which warps the temporal branch's features.
            output = model(in_vol, pre_in_vol, motion=radar_motion)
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
                 path_name, radar_vec, radar_motion) = split_batch(batch)
                if not self.multi_gpu and self.gpu:
                    in_vol = to_device(in_vol, self.device)
                    proj_mask = to_device(proj_mask, self.device)
                    pre_in_vol = to_device(pre_in_vol, self.device)
                if self.gpu:
                    proj_labels = to_device(proj_labels, self.device).long()
                    if radar_motion is not None:
                        radar_motion = to_device(radar_motion, self.device)

                # compute output
                # Same contract as the train loop: `motion=None` on a batch
                # without a radar plane makes this forward the radar-free
                # baseline, bit for bit.
                output = model(in_vol, pre_in_vol, motion=radar_motion)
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

