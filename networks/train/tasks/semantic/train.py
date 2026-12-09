#!/usr/bin/env python3
# This file is covered by the LICENSE file in the root of this project.

import argparse
import datetime
import os
import random
import shutil
import sys
from shutil import copyfile
import __init__ as booger
import yaml
from tasks.semantic.modules.trainer import *


from tasks.semantic.modules.FourDenoiseNet import *
#from tasks.semantic.modules.WeatherNet import *
import math
from decimal import Decimal

# networks/train.sh cds into networks/train/tasks/semantic before invoking this
# script, while the nuScenes data config lives at the repository root, so a
# CWD-relative default would silently not resolve.  Anchor it on __file__.
def _find_repo_root(start):
    """Walk up until the repository root is found.

    Do NOT stop at the first `config/labels` -- networks/train/tasks/semantic has
    one too (holding snowy-kitti.yaml), and this script lives below it.
    """
    cur = os.path.abspath(start)
    while True:
        if (os.path.isdir(os.path.join(cur, "config", "labels"))
                and os.path.isdir(os.path.join(cur, "tools"))
                and os.path.isdir(os.path.join(cur, "utils"))):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            return os.path.dirname(os.path.abspath(start))  # give up gracefully
        cur = parent


_REPO_ROOT = _find_repo_root(__file__)
_DEFAULT_DATA_CFG = os.path.join(_REPO_ROOT, "config", "labels",
                                 "nuscenes-lidarseg.yaml")

def remove_exponent(d):
    return d.quantize(Decimal(1)) if d == d.to_integral() else d.normalize()

def millify(n, precision=0, drop_nulls=True, prefixes=[]):
    millnames = ['', 'k', 'M', 'B', 'T', 'P', 'E', 'Z', 'Y']
    if prefixes:
        millnames = ['']
        millnames.extend(prefixes)
    n = float(n)
    millidx = max(0, min(len(millnames) - 1,
                         int(math.floor(0 if n == 0 else math.log10(abs(n)) / 3))))
    result = '{:.{precision}f}'.format(n / 10**(3 * millidx), precision=precision)
    if drop_nulls:
        result = remove_exponent(Decimal(result))
    return '{0}{dx}'.format(result, dx=millnames[millidx])


def str2bool(v):
    if isinstance(v, bool):
       return v
    if v.lower() in ('yes', 'true', 't', 'y'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean expected')

if __name__ == '__main__':
    parser = argparse.ArgumentParser("./train.py")
    parser.add_argument(
        '--dataset', '-d',
        type=str,
        required=True,
        help='Dataset to train with. No Default',
    )
    parser.add_argument(
        '--arch_cfg', '-ac',
        type=str,
        required=True,
        help='Architecture yaml cfg file. See /config/arch for sample. No default!',
    )
    parser.add_argument(
        '--data_cfg', '-dc',
        type=str,
        required=False,
        default=_DEFAULT_DATA_CFG,
        help='Classification yaml cfg file. See /config/labels for sample. Defaults to %(default)s',
    )
    parser.add_argument(
        '--log', '-l',
        type=str,
        default="~/output",
        help='Directory to put the log data. Default: ~/logs/date+time'
    )
    parser.add_argument(
        '--name', '-n',
        type=str,
        default="",
        help='If you want to give an aditional discriptive name'
    )
    parser.add_argument(
        '--pretrained', '-p',
        type=str,
        required=False,
        default=None,
        help='Directory to get the pretrained model. If not passed, do from scratch!'
    )
    parser.add_argument(
        '--resume', '-r',
        type=str,
        required=False,
        default=None,
        help='Checkpoint FILE to resume training from, e.g. <logdir>/FourDenoiseNet_epoch_12 '
             '(also works on FourDenoiseNet, _train_best and _valid_best). Restores '
             'model/optimizer/scheduler/info and continues the epoch loop at epoch+1.'
    )
    parser.add_argument(
        '--seed',
        type=int,
        required=False,
        default=None,
        help='Deterministic seed for random/numpy/torch, applied before the model is '
             'built. Omit to keep the historical non-seeded behaviour.'
    )

    FLAGS, unparsed = parser.parse_known_args()
    # --resume takes an explicit checkpoint FILE written by the trainer (any
    # suffix).  Decision recorded here because the task left it open:
    #   * it continues into the checkpoint's OWN log dir -- the same place the
    #     historical `-p <logdir>` resume wrote to -- instead of creating a new
    #     timestamped subdir, so last/train_best/valid_best and the per-epoch
    #     files all stay in one run;
    #   * it is mutually exclusive with --pretrained (that flag loads
    #     <dir>/FourDenoiseNet into an otherwise-fresh run; mixing the two has
    #     no sensible meaning), so passing both is an operator error and quits.
    if FLAGS.resume is not None:
        if FLAGS.pretrained not in ("", None):
            print("--resume and --pretrained are mutually exclusive; pass one.")
            sys.exit(1)
        if not os.path.isfile(FLAGS.resume):
            print("Resume checkpoint not found: %s" % FLAGS.resume)
            sys.exit(1)
        FLAGS.log = os.path.dirname(os.path.abspath(FLAGS.resume))
    else:
        FLAGS.log = FLAGS.log + '/logs/' + datetime.datetime.now().strftime("%Y-%-m-%d-%H:%M") + FLAGS.name
    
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

    # A finished run must exit here, BEFORE the expensive work below (building
    # NN, instantiating the parser, Trainer reloading the file again).
    # torch is available via the trainer star-import.
    if FLAGS.resume is not None:
        ckpt = torch.load(FLAGS.resume,
                          map_location=lambda storage, loc: storage,
                          weights_only=False)
        ckpt_epoch = int(ckpt["epoch"])
        max_epochs = ARCH["train"]["max_epochs"]
        if ckpt_epoch + 1 >= max_epochs:
            print("Checkpoint %s finished at epoch %d; training is configured "
                  "for %d epochs -- nothing left to do." %
                  (FLAGS.resume, ckpt_epoch, max_epochs))
            sys.exit(0)
    
    # nclasses must match the data config (it is len(learning_map_inv)), not a
    # hardcoded 20 -- otherwise the reported parameter count is wrong and the
    # head shape disagrees with what the trainer builds.
    # Seeding happens HERE, immediately before the model is constructed, so the
    # random head initialization and the dataset/augmentation streams that the
    # parser builds afterwards are reproducible.  numpy reaches this module
    # through the trainer star-import (`import numpy as np`), so it is only
    # seeded when that name is actually present.  The global seeding entry point
    # lives on the `numpy.random` submodule -- numpy has no top-level `seed` (it
    # was removed in numpy 2), so `np.seed(...)` raises AttributeError.
    if FLAGS.seed is not None:
        random.seed(FLAGS.seed)
        numpy_module = globals().get("np")
        if numpy_module is not None:
            numpy_module.random.seed(FLAGS.seed)
        torch.manual_seed(FLAGS.seed)
        print("Seeding random/numpy/torch with %d" % FLAGS.seed)

    nclasses = len(DATA["learning_map_inv"])
    params = NN(nclasses, ARCH)
    pytorch_total_params = sum(p.numel() for p in params.parameters() if p.requires_grad)
    # print summary of what we will do
    print("----------")
    print("INTERFACE:")
    print("dataset", FLAGS.dataset)
    print("arch_cfg", FLAGS.arch_cfg)
    print("data_cfg", FLAGS.data_cfg)
    print("Total of Trainable Parameters: {}".format(millify(pytorch_total_params,2)))
    print("log", FLAGS.log)
    print("pretrained", FLAGS.pretrained)
    print("resume", FLAGS.resume)
    print("----------\n")

    # create log folder
    try:
        # With --resume the checkpoint's log dir necessarily exists (we just
        # loaded a file from it): create nothing, prompt for nothing, and above
        # all never rmtree() the run we are about to continue.
        if FLAGS.resume is not None:
            print("Not creating new log file. Resuming into %s" % FLAGS.log)
        # `--pretrained` defaults to None but this test used to be `== ""`, so
        # omitting -p/--pretrained fell through to the else branch, set
        # `FLAGS.log = None`, and then died in the copyfile calls below with
        # `unsupported operand type(s) for +: 'NoneType' and 'str'`.
        # networks/train.sh always passes `-p "$p"` (empty by default), which is
        # the only reason upstream never hit it.  Treat both as "no pretrained".
        if FLAGS.pretrained in ("", None):
            FLAGS.pretrained = None
            if os.path.isdir(FLAGS.log):
                if os.listdir(FLAGS.log):
                    answer = input("Log Directory is not empty. Do you want to proceed? [y/n]  ")
                    if answer == 'n':
                        quit()
                    else:
                        shutil.rmtree(FLAGS.log)
            os.makedirs(FLAGS.log)
        else:
            FLAGS.log = FLAGS.pretrained
            print("Not creating new log file. Using pretrained directory")
    except Exception as e:
        print(e)
        print("Error creating log directory. Check permissions!")
        quit()

    # does model folder exist?
    if FLAGS.resume is not None:
        print("Resuming from checkpoint %s" % (FLAGS.resume))
    elif FLAGS.pretrained is not None:
        if os.path.isdir(FLAGS.pretrained):
            print("model folder exists! Using model from %s" % (FLAGS.pretrained))
        else:
            print("model folder doesnt exist! Start with random weights...")
    else:
        print("No pretrained directory found.")

    # copy all files to log folder (to remember what we did, and make inference
    # easier). Also, standardize name to be able to open it later
    try:
        print("Copying files to %s for further reference." % FLAGS.log)
        # Resuming passes `-p <logdir>`, which sets FLAGS.log to the logdir, and
        # the natural `-ac` to resume from is that logdir's OWN arch_cfg.yaml.
        # shutil.copyfile raises SameFileError for that, the broad `except`
        # below turned it into "check permissions", and the run quit -- so
        # resume was broken whenever the configs came from the run being
        # resumed, which is the documented way to do it.
        for source, name in ((FLAGS.arch_cfg, "arch_cfg.yaml"),
                             (FLAGS.data_cfg, "data_cfg.yaml")):
            target = os.path.join(FLAGS.log, name)
            if os.path.exists(target) and os.path.samefile(source, target):
                continue
            copyfile(source, target)
    except Exception as e:
        print(e)
        print("Error copying files, check permissions. Exiting...")
        quit()

    # create trainer and start the training
    trainer = Trainer(ARCH, DATA, FLAGS.dataset, FLAGS.log, FLAGS.pretrained,
                      resume=FLAGS.resume)#,FLAGS.uncertainty)
    trainer.train()

