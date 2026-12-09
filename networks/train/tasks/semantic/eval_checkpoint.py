#!/usr/bin/env python3
# This file is covered by the LICENSE file in the root of this project.
"""Score a saved checkpoint on the valid split, without the training loop.

Why this exists
---------------
* `infer.py`/`evaluate_iou.py` build a plain `LaserScan` and are NOT
  radar-aware, so a checkpoint trained with `sensor.use_radar: true` cannot be
  scored with them -- the input tensor would have the wrong channel count.
* `train.py` only ever validates weights it just trained, so a saved run
  cannot be re-scored (or a mid-training checkpoint compared to a finished
  run) without starting a run.

This tool rebuilds the trainer's own validation path -- same `Parser`, same
valid `DataLoader`, same `NLLLoss` + Lovasz, same `iouEval` -- loads one
checkpoint, runs a single no-backprop pass, and prints the validation block in
the exact format `log.txt` uses, so two runs can be compared with
`tools/compare_runs.py` or by eye.  Nothing is trained, no LR/scheduler is
stepped, and no checkpoint is written.

Usage (run from `networks/train/tasks/semantic`, like `train.py`):
  python eval_checkpoint.py -d /mnt/nuScenes \
      --arch_cfg ../../../logs/pipeline/<run>/arch_cfg.yaml \
      --data_cfg ../../../logs/pipeline/<run>/data_cfg.yaml \
      --checkpoint ../../../logs/pipeline/<run>/log/logs/<run>snowfall/FourDenoiseNet_valid_best
"""
import argparse
import datetime
import os
import sys
import time

import numpy as np
import torch
import yaml

# `booger` is only needed for its side effect: semantic/__init__.py puts
# networks/train on sys.path, which is what makes `common.*` and `tasks.*`
# importable.  train.py does the same.
import __init__ as booger  # noqa: F401

from common.avgmeter import AverageMeter
from common.dataset_paths import scene_dir_name
from tasks.semantic.modules.FourDenoiseNet import (_compat_summary,
                                                   load_pretrained_compat)
from tasks.semantic.modules.ioueval import iouEval
from tasks.semantic.modules.trainer import Trainer, save_to_log

# train.py already resolves the repo's default data config; reuse it rather
# than duplicating the repo-root search here.
from train import _DEFAULT_DATA_CFG

# The trainer writes weights as FILES named `FourDenoiseNet<suffix>` into its
# log dir (see `save_checkpoint`), not as directories.
CKPT_BASENAME = "FourDenoiseNet"
WEIGHTS = {
    "latest": "",           # whatever epoch the run last reached
    "train_best": "_train_best",
    "valid_best": "_valid_best",
}


# --------------------------------------------------------------------------
# checkpoint plumbing
# --------------------------------------------------------------------------
def checkpoint_candidates(directory):
    """The weight files `save_checkpoint` would have written in `directory`."""
    return [os.path.join(directory, CKPT_BASENAME + suffix)
            for suffix in WEIGHTS.values()]


def resolve_checkpoint(path, weights="latest"):
    """Map `--checkpoint` (file or run/log directory) to a weights file.

    A directory is accepted because that is how the task is usually described
    ("the run's FourDenoiseNet dir"), and it is where the files live.  A plain
    file is used as given, whatever its name.
    """
    if os.path.isdir(path):
        wanted = os.path.join(path, CKPT_BASENAME + WEIGHTS[weights])
        if os.path.isfile(wanted):
            return wanted
        found = [c for c in checkpoint_candidates(path) if os.path.isfile(c)]
        if found:
            raise ValueError(
                "no '%s' in %s; found: %s"
                % (os.path.basename(wanted), path,
                   ", ".join(os.path.basename(f) for f in found)))
        raise ValueError("no FourDenoiseNet checkpoint in directory %s" % path)
    if os.path.isfile(path):
        return path
    raise ValueError("checkpoint not found: %s" % path)


def extract_state_dict(payload):
    """The tensor map inside a saved checkpoint.

    Trainer saves `{'epoch', 'state_dict', 'optimizer', 'info', 'scheduler'}`;
    inference-style dumps can be a bare state dict.  A DataParallel run also
    prefixes every key with `module.`, which a single-device model cannot load
    as-is, so unwrap when every key carries it.
    """
    if isinstance(payload, dict) and "state_dict" in payload:
        state = payload["state_dict"]
    else:
        state = payload
    if state and all(str(k).startswith("module.") for k in state):
        state = {str(k)[len("module."):]: v for k, v in state.items()}
    return state


def load_checkpoint(model, ckpt_path, device):
    """Load weights onto an already-placed model and report what was loaded."""
    # weights_only=False: the trainer checkpoint carries `info` (numpy scalars),
    # which torch >= 2.6's default weights_only=True rejects.  Same reason the
    # trainer's own resume path passes it.
    payload = torch.load(ckpt_path,
                         map_location=lambda storage, loc: storage,
                         weights_only=False)
    state = extract_state_dict(payload)
    # A DataParallel-wrapped model stores its weights under `module.`, which
    # `extract_state_dict` has just stripped, so load into the inner model.
    # `or model` also covers objects whose `module` attribute is unset/None.
    target = getattr(model, "module", None) or model
    # Warm start, not a strict restore: a checkpoint written by an earlier
    # architecture (wider `KNNBlock.range_weight`, no `motion_warp`) is exactly
    # what this tool has to score, and a strict load would refuse it.  The
    # helper slices the wider tensor -- those extra channels were fed zeros, so
    # slicing preserves the saved function -- and reports every mismatch.
    report = load_pretrained_compat(target, payload)
    print("  compat     :", _compat_summary(report))
    epoch = payload.get("epoch") if isinstance(payload, dict) else None
    print("checkpoint   :", ckpt_path)
    print("  epoch      :", epoch if epoch is not None else "n/a")
    print("  tensors    :", len(state))
    return payload


# --------------------------------------------------------------------------
# the validation pass
# --------------------------------------------------------------------------
class Validator(object):
    """The pieces of `Trainer` a validation pass needs.

    `Trainer.validate()` is not reused directly because it writes into the
    trainer's own log dir and cannot dump predictions.  The maths below is a
    line-for-line copy of that method (same meter types, same `.3f`/`.4f`
    formats, same `iouEval` usage) so the numbers reproduce the trainer's own
    block -- re-scoring the baseline run reproduces its logged block exactly.
    """

    def __init__(self, model, criterion, ls, evaluator, device, gpu,
                 class_func, to_original, batch_time=None):
        self.model = model
        self.criterion = criterion
        self.ls = ls
        self.evaluator = evaluator
        self.device = device
        self.gpu = gpu
        self.class_func = class_func
        self.to_original = to_original
        self.batch_time = batch_time or AverageMeter()
        self.multi_gpu = False
        self.dump_count = 0

    def empty_cache(self):
        if not self.gpu:
            return
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        elif self.device.type == "xpu":
            torch.xpu.empty_cache()

    def dump_predictions(self, argmax, batch, index, dump_dir):
        """Write `<dump_dir>/sequences/<scene>/predictions/<scan>.label`.

        Same convention as `modules/user.py`: unproject through the projection
        indices, force points outside the scan to class 1 (clean), map back to
        the original label ids, and save as int32.
        """
        (in_vol, pre_in_vol, proj_mask, proj_labels, unproj_labels, path_seq,
         path_name, proj_x, proj_y) = batch[:9]
        unproj_xyz = batch[12] if len(batch) > 12 else None
        seq = path_seq[index] if isinstance(path_seq, (list, tuple)) else path_seq
        name = path_name[index] if isinstance(path_name, (list, tuple)) else path_name
        pred = argmax[index][proj_y[index], proj_x[index]]
        if unproj_xyz is not None:
            # hack to prevent unvalid points to be classified wrongly
            pred[torch.all(unproj_xyz[index] == -1.0, dim=1)] = 1
        pred_np = pred.cpu().numpy().reshape((-1)).astype(np.int32)
        pred_np = self.to_original(pred_np)
        out_dir = os.path.join(dump_dir, "sequences", scene_dir_name(seq),
                               "predictions")
        os.makedirs(out_dir, exist_ok=True)
        pred_np.tofile(os.path.join(out_dir, name))

    def run(self, val_loader, dump_dir=None, limit=None, logdir=None):
        """One no-backprop pass; returns the numbers the block reports."""
        self.model.eval()
        self.evaluator.reset()
        self.empty_cache()

        losses = AverageMeter()
        jaccs = AverageMeter()
        wces = AverageMeter()
        acc = AverageMeter()
        iou = AverageMeter()
        batches = 0

        with torch.no_grad():
            end = time.time()
            for index, batch in enumerate(val_loader):
                in_vol, pre_in_vol, proj_mask, proj_labels = batch[:4]
                # Trailing optional fields, told apart by shape: the aggregated
                # radar vector (`sensor.radar_mode: end`, 2-D per sample) and the
                # radar-motion plane (`sensor.radar_motion`, (B, 3, H, W)).  Only
                # the plane reaches the model -- it warps the temporal branch --
                # and a batch without one runs the radar-free baseline.
                motion = None
                for extra in batch[16:]:
                    if isinstance(extra, torch.Tensor) and extra.dim() == 4:
                        motion = extra
                        break
                if not self.multi_gpu and self.gpu:
                    in_vol = in_vol.to(self.device)
                    proj_mask = proj_mask.to(self.device)
                    pre_in_vol = pre_in_vol.to(self.device)
                if self.gpu:
                    proj_labels = proj_labels.to(self.device,
                                                 non_blocking=True).long()
                    if motion is not None:
                        motion = motion.to(self.device)

                output = self.model(in_vol, pre_in_vol, motion=motion,
                                    proj_mask=proj_mask.to(in_vol.device))
                log_out = torch.log(output.clamp(min=1e-8))
                jacc = self.ls(output, proj_labels)
                wce = self.criterion(log_out, proj_labels.long())
                loss = wce + jacc

                argmax = output.argmax(dim=1)
                self.evaluator.addBatch(argmax, proj_labels)
                losses.update(loss.mean().item(), in_vol.size(0))
                jaccs.update(jacc.mean().item(), in_vol.size(0))
                wces.update(wce.mean().item(), in_vol.size(0))

                if dump_dir is not None:
                    for b in range(argmax.size(0)):
                        self.dump_predictions(argmax, batch, b, dump_dir)
                        self.dump_count += 1

                self.batch_time.update(time.time() - end)
                end = time.time()
                batches += 1
                if limit is not None and batches >= limit:
                    break

        if batches == 0:
            raise ValueError("validation split produced no batches")

        # the last batch's size is what the trainer uses here too
        accuracy = self.evaluator.getacc()
        jaccard, class_jaccard = self.evaluator.getIoU()
        acc.update(accuracy.item(), in_vol.size(0))
        iou.update(jaccard.item(), in_vol.size(0))

        block = ('Validation set:\n'
                 'Time avg per batch {batch_time.avg:.3f}\n'
                 'Loss avg {loss.avg:.4f}\n'
                 'Jaccard avg {jac.avg:.4f}\n'
                 'WCE avg {wces.avg:.4f}\n'
                 'Acc avg {acc.avg:.3f}\n'
                 'IoU avg {iou.avg:.3f}'.format(batch_time=self.batch_time,
                                                loss=losses, jac=jaccs,
                                                wces=wces, acc=acc, iou=iou))
        print(block)
        if logdir is not None:
            save_to_log(logdir, 'log.txt', block)
        # print also classwise
        for i, jacc in enumerate(class_jaccard):
            line = 'IoU class {i:} [{class_str:}] = {jacc:.3f}'.format(
                i=i, class_str=self.class_func(i), jacc=jacc)
            print(line)
            if logdir is not None:
                save_to_log(logdir, 'log.txt', line)

        # precision/recall/F1, same one-metric-per-line layout as the trainer
        precision, recall, f1, f1_macro = self.evaluator.getClassMetrics()
        for i in range(len(class_jaccard)):
            class_str = self.class_func(i)
            for metric, value in (('Precision', precision[i]),
                                  ('Recall', recall[i]),
                                  ('F1', f1[i])):
                line = '{metric} class {i:} [{class_str:}] = {value:.3f}'.format(
                    metric=metric, i=i, class_str=class_str, value=value)
                print(line)
                if logdir is not None:
                    save_to_log(logdir, 'log.txt', line)
        print('F1 macro avg {f1:.3f}'.format(f1=f1_macro))
        if logdir is not None:
            save_to_log(logdir, 'log.txt',
                        'F1 macro avg {f1:.3f}'.format(f1=f1_macro))

        return {
            "batches": batches,
            "loss": losses.avg,
            "jaccard": jaccs.avg,
            "wce": wces.avg,
            "acc": acc.avg,
            "iou": iou.avg,
            "class_iou": [float(j) for j in class_jaccard],
            "class_precision": [float(p) for p in precision],
            "class_recall": [float(r) for r in recall],
            "class_f1": [float(f) for f in f1],
            "f1_macro": float(f1_macro),
            "time_per_batch": self.batch_time.avg,
        }


def validator_from_trainer(trainer):
    """Build a `Validator` from a `Trainer`, mirroring `Trainer.train()`."""
    # Same ignored-class rule the trainer uses when it builds its evaluator.
    ignore_class = []
    for x_cl, w in enumerate(trainer.loss_w):
        if w < 1e-10:
            ignore_class.append(x_cl)
    evaluator = iouEval(trainer.parser.get_n_classes(), trainer.device,
                        ignore_class)
    return Validator(model=trainer.model,
                     criterion=trainer.criterion,
                     ls=trainer.ls,
                     evaluator=evaluator,
                     device=trainer.device,
                     gpu=trainer.gpu,
                     class_func=trainer.parser.get_xentropy_class_string,
                     to_original=trainer.parser.to_original,
                     batch_time=trainer.batch_time_e)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def default_logdir():
    return (os.path.expanduser("~") + '/output/logs/' +
            datetime.datetime.now().strftime("%Y-%-m-%d-%H:%M") + '-eval')


def refuse_run_dir(logdir, ckpt_path):
    """Never let the eval block be appended to a training run's own log.txt."""
    run_log = os.path.realpath(os.path.dirname(ckpt_path))
    if os.path.realpath(logdir) == run_log:
        raise ValueError("--log points at the run's trainer log dir (%s); that "
                         "would append to its log.txt.  Give --log a fresh "
                         "directory." % run_log)


def main(argv=None):
    parser = argparse.ArgumentParser("./eval_checkpoint.py")
    parser.add_argument(
        '--dataset', '-d',
        type=str,
        required=True,
        help='Dataset to validate on. No Default'
    )
    parser.add_argument(
        '--arch_cfg', '-ac',
        type=str,
        required=True,
        help='Arch config of the run to score (its copy, from the run dir).'
    )
    parser.add_argument(
        '--data_cfg', '-dc',
        type=str,
        required=False,
        default=_DEFAULT_DATA_CFG,
        help='Data config of the run to score. Defaults to %(default)s'
    )
    parser.add_argument(
        '--log', '-l',
        type=str,
        required=False,
        default=None,
        help='Directory for this eval pass (log.txt + tb/). Default: '
             '~/output/logs/date+time-eval. Never the run dir.'
    )
    parser.add_argument(
        '--checkpoint', '-c',
        type=str,
        required=False,
        default=None,
        help='Weights file, or the directory holding FourDenoiseNet*. '
             'Default: looked for next to --arch_cfg and in its log/logs/*.'
    )
    parser.add_argument(
        '--weights', '-w',
        type=str,
        required=False,
        default='latest',
        choices=sorted(WEIGHTS),
        help='Which weights to take when --checkpoint is a directory.'
    )
    parser.add_argument(
        '--predictions', '-P',
        type=str,
        required=False,
        default=None,
        help='Optional: dump per-scan predictions (original label ids, '
             '<dir>/sequences/<scene>/predictions/<scan>.label).'
    )
    parser.add_argument(
        '--limit', '-L',
        type=int,
        required=False,
        default=None,
        help='Optional: stop after N batches.  Only for smoke tests -- the '
             'block then describes a subset, not the split.'
    )
    FLAGS, unparsed = parser.parse_known_args(argv)

    # open arch config file
    try:
        print("Opening arch config file %s" % FLAGS.arch_cfg)
        ARCH = yaml.safe_load(open(FLAGS.arch_cfg, 'r'))
    except Exception as e:
        print(e)
        print("Error opening arch yaml file.")
        quit()

    # open data config file
    try:
        print("Opening data config file %s" % FLAGS.data_cfg)
        DATA = yaml.safe_load(open(FLAGS.data_cfg, 'r'))
    except Exception as e:
        print(e)
        print("Error opening data yaml file.")
        quit()

    # radar-aware automatically: the dataset builds the radar channels from
    # ARCH['dataset']['sensor'], which is why this file is the radar-capable
    # replacement for infer.py/evaluate_iou.py.
    sensor = ARCH["dataset"].get("sensor", {})
    use_radar = bool(sensor.get("use_radar", False))
    radar_mode = sensor.get("radar_mode", "image") if use_radar else None
    # The radar-empty ablation needs NOTHING here beyond reading the flag: the
    # Parser sees `sensor.radar_empty` in the same arch block and emits zero-filled
    # radar channels, so the 7-channel tensor and the checkpoint's `radar_idx`
    # weights line up exactly as in a --radar run.  It is printed separately only
    # so nobody reads an ablation's score as a radar fusion result.
    radar_empty = bool(sensor.get("radar_empty", False))
    radar_shuffle = bool(sensor.get("radar_shuffle", False))
    # `radar_motion` is the only radar signal the model reads now; the keys above
    # are dataset-side switches that still shape the emitted stack, so they stay
    # informational here.
    radar_motion = bool(sensor.get("radar_motion", False))

    try:
        ckpt = FLAGS.checkpoint or find_checkpoint(FLAGS.arch_cfg)
        ckpt = resolve_checkpoint(ckpt, FLAGS.weights)
    except ValueError as e:
        print("Error: %s" % e)
        quit()

    logdir = FLAGS.log or default_logdir()
    try:
        refuse_run_dir(logdir, ckpt)
        os.makedirs(logdir, exist_ok=True)
    except Exception as e:
        print(e)
        print("Error creating log directory. Check permissions!")
        quit()

    print("----------")
    print("INTERFACE:")
    print("dataset", FLAGS.dataset)
    print("arch_cfg", FLAGS.arch_cfg)
    print("data_cfg", FLAGS.data_cfg)
    print("log", logdir)
    print("checkpoint", ckpt)
    print("mode", "radar-{}-shuffle".format(radar_mode) if radar_shuffle
          else "radar-{}-empty".format(radar_mode) if radar_empty
          else "radar-{}".format(radar_mode) if use_radar else "lidar-only",
          sensor.get("radar_channels", []) if use_radar else "")
    print("radar_motion", radar_motion)
    print("predictions", FLAGS.predictions if FLAGS.predictions else "none")
    print("limit", FLAGS.limit if FLAGS.limit else "full valid split")
    print("----------\n")

    # Same construction path as train.py: the Parser builds the valid split
    # (radar range images included when the arch asks for it) and the Trainer
    # gives us model + losses + device.  `path=None` means no resume, so no
    # optimizer/scheduler state is restored -- nothing below steps them.
    trainer = Trainer(ARCH, DATA, FLAGS.dataset, logdir, None)
    print("valid set    :", trainer.parser.get_valid_size(), "scans")

    load_checkpoint(trainer.model, ckpt, trainer.device)

    validator = validator_from_trainer(trainer)
    result = validator.run(trainer.parser.get_valid_set(),
                           dump_dir=FLAGS.predictions,
                           limit=FLAGS.limit,
                           logdir=logdir)

    print("----------")
    print("evaluated    :", result["batches"], "batches of",
          trainer.parser.get_valid_size())
    if FLAGS.limit is not None and result["batches"] >= FLAGS.limit:
        print("NOTE: --limit truncated the pass; these numbers describe a "
              "subset of the valid split, not the split itself.")
    if FLAGS.predictions:
        print("predictions  :", validator.dump_count, "scans written to",
              FLAGS.predictions)
    return 0


def find_checkpoint(arch_cfg):
    """Locate weights from the run's arch config path.

    Run copies live at `logs/pipeline/<ts>/arch_cfg.yaml` while the weights sit
    one level down in `log/logs/<ts><task>/`, so check both.
    """
    # Return a DIRECTORY so `--weights` still decides which file is taken.
    run_dir = os.path.dirname(os.path.abspath(arch_cfg))
    if any(os.path.isfile(c) for c in checkpoint_candidates(run_dir)):
        return run_dir
    logs = os.path.join(run_dir, "log", "logs")
    if os.path.isdir(logs):
        for sub in sorted(os.listdir(logs), reverse=True):
            sub_dir = os.path.join(logs, sub)
            if any(os.path.isfile(c) for c in checkpoint_candidates(sub_dir)):
                return sub_dir
    raise ValueError("no checkpoint found near %s; pass --checkpoint" % run_dir)


if __name__ == '__main__':
    sys.exit(main())
