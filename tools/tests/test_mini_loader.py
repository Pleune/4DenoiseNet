#!/usr/bin/env python3
# This file is covered by the LICENSE file in the root of this project.
"""Guard: the mini-epoch loaders must read `shuffle` off the SAMPLER, not off
the base ``DataLoader``.

Why this file exists
--------------------
``modules/trainer.py`` builds its per-chunk loaders out of the parser's own
loader (``base = self.parser.get_train_set()`` / ``get_valid_set()``).  By the
getter contract -- pinned by tools/tests/test_mantruckscenes_trainer_path.py --
those return ``torch.utils.data.DataLoader`` objects, and a ``DataLoader`` has
no ``.shuffle`` attribute: the flag is folded into the sampler the constructor
builds.  So ``shuffle=base.shuffle`` raised, on the very first batch of the
live mann mini-epoch run::

    AttributeError: 'DataLoader' object has no attribute 'shuffle'

Both ``_mini_train_loader`` and ``_mini_valid_loader`` now infer it::

    shuffle=isinstance(base.sampler, torch.utils.data.RandomSampler)

which matches what the two parsers do: ``dataset/nuscenes/parser.py:1646`` and
``dataset/mantruckscenes/parser.py:695`` build the train loader with
``shuffle=self.shuffle_train`` (True from trainer.py) and both val loaders with
``shuffle=False`` (nuscenes ``:1654``/:1663, mann ``:701``/:705), all with
``drop_last=True``.  A shuffled base therefore yields a ``RandomSampler`` and an
unshuffled base a ``SequentialSampler``, and the mini loader reproduces the
base's ``batch_size``/``num_workers``/``drop_last`` on the Subset.

Three halves
------------
1. STATIC, always runs (no torch needed): no *code* line of trainer.py may
   reference a ``.shuffle`` attribute (checked on the AST so the explanatory
   docstrings, which quote the old buggy expression, don't trip it), and both
   mini loaders must use the sampler test.
2. LOADER CONSTRUCTION (real torch, CPU): a stub parser whose getters return
   DataLoaders over tiny tensor datasets.  Assert the base genuinely has no
   ``.shuffle`` (that is the crash), the mini train loader shuffles iff the base
   used a ``RandomSampler`` (checked for shuffle_train True AND False), the mini
   val loader never shuffles, the Subsets hold the chunk / first-M indices, and
   ``batch_size``/``num_workers``/``drop_last`` are mirrored.
3. END-TO-END (real torch, CPU): drive the REAL ``Trainer.train()`` for one
   epoch -- 2 mini-batches of a 4-item chunk out of a 6-item train split, then
   mini validation over the fixed first 4 of a 6-item val split -- with the stub
   parser and a tiny conv net, and assert the ``mini chunk [a,b)/total`` line is
   printed AND appended to log.txt, that the indices consumed are exactly the
   chunk and exactly the first-M subset, and that the checkpoints land.  The
   instance is built with ``Trainer.__new__`` plus exactly the attributes
   ``train()``/``train_epoch()``/``validate()`` read, so no parser module is
   loaded, no dataset is opened, and the device is pinned to CPU (this host also
   reports a torch.xpu device, which ``__init__`` would have preferred).

Everything is synthetic: no /mnt dataset, no checkpoint, no training run.
Halves 2 and 3 self-skip (exit 0) when torch -- or cv2, which trainer.py imports
at module scope -- is unavailable, like the other torch-dependent tests.

Decisions taken without asking (headless run):
* ``num_workers`` is mirrored as 0 so no worker process is ever spawned; the
  assertion compares against the base loader, so it holds for any value.
* ``drop_last=True`` mirrors BOTH parsers.  Recorded consequence: with an odd
  first-M validation size the tail item is dropped, exactly as a full validation
  run drops its tail -- so half 3 uses an even M (4) and asserts all M items are
  consumed.
* Labels and the tiny net are aligned so IoU is exactly 1: the net's logits are
  bias-only (conv weights zeroed), so its argmax is a fixed class, and the
  dataset labels are that class.  That makes the ``*_best`` checkpoint writes
  deterministic instead of a coin flip on a random argmax.
* Artifacts (log.txt + checkpoints) go under the repo, never /tmp, and are
  removed at the end; set ``FOURDENOISE_MINI_TESTDIR`` to put them elsewhere.
"""
import ast
import contextlib
import io
import os
import re
import shutil
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN = os.path.join(REPO, "networks", "train")
SEMANTIC = os.path.join(TRAIN, "tasks", "semantic")
TRAINER_PY = os.path.join(SEMANTIC, "modules", "trainer.py")
WORK = os.environ.get("FOURDENOISE_MINI_TESTDIR") or os.path.join(
    REPO, ".test_work_mini_loader")

# Sizes are deliberately tiny; one "sample" is a (7, H, W) range-image frame.
N_CLASSES = 5
H, W = 6, 8
BATCH = 2
TRAIN_SIZE = 6
VALID_SIZE = 6
CHUNK = 4          # 4 items / batch 2 -> exactly 2 mini-batches
VALID_M = 4        # fixed first 4 of the 6-item val split (even: drop_last=True)
PRED_CLASS = 1     # non-ignored class the tiny net always predicts

SAMPLER_TEST = "shuffle=isinstance(base.sampler, torch.utils.data.RandomSampler)"

try:
  import torch
except ImportError:                              # pragma: no cover - torch optional
  torch = None

FAILED = []


def check(fn):
  """Run one assertion bundle, recording a failure instead of aborting."""
  try:
    fn()
  except Exception as exc:                     # noqa: BLE001 - test harness
    import traceback

    FAILED.append("{}: {}".format(type(exc).__name__, exc))
    print("  FAIL {}".format(exc))
    traceback.print_exc()


def check_args(fn, *args):
  """`check` with positional args (keeps the failure-recording wrapper)."""
  check(lambda: fn(*args))


# ------------------------------------------------------------- static half
def check_static():
  """No code line may read a `.shuffle` attribute that DataLoader lacks."""
  src = open(TRAINER_PY).read()

  # AST-level: an `Attribute` node named `shuffle` is the crash, whatever the
  # docstrings say about it.
  hits = []
  for node in ast.walk(ast.parse(src)):
    if isinstance(node, ast.Attribute) and node.attr == "shuffle":
      owner = getattr(node.value, "id", type(node.value).__name__)
      hits.append("line %d: %s.shuffle" % (node.lineno, owner))
  assert not hits, "trainer.py still reads a `.shuffle` attribute: %s" % hits

  # Both loaders must infer it, and their docstrings must say so.
  for name in ("_mini_train_loader", "_mini_valid_loader"):
    body = _loader_body(src, name)
    assert SAMPLER_TEST in body, \
        "%s must infer shuffle from the base sampler" % name
    doc = re.search(r'"""(.*?)"""', body, re.S)
    assert doc and "INFERRED" in doc.group(1), \
        "%s docstring must say shuffle is inferred from the base sampler" % name
  assert src.count(SAMPLER_TEST) == 2, \
      "exactly the two mini loaders should use the sampler test"
  print("static: trainer.py reads no `.shuffle` attribute anywhere; both mini "
        "loaders infer it from the base sampler and their docstrings say so")


def _loader_body(src, name):
  """Source of one Trainer method, from its `def` to the next method."""
  start = src.index("def %s(self" % name)
  nxt = re.search(r"\n    def ", src[start + 1:])
  return src[start:start + 1 + nxt.start()] if nxt else src[start:]


# ------------------------------------------------------- shared scaffolding
class RecordingDataset:
  """`size` synthetic frames; records every index the loader consumed.

  Item i is the 7-field tuple ``split_batch`` (trainer.py:51) unpacks:
  ``in_vol, pre_in_vol, proj_mask, proj_labels, <filler>, path_seq, path_name``.
  All seven are tensors, so ``default_collate`` needs no string support and the
  test never depends on torch's collate extensions; the trainer uses fields 0-3
  and the optional 16th (radar) field, which stays absent here.
  """

  N_FIELDS = 7

  def __init__(self, size, tag):
    self.size = size
    self.tag = tag
    self.consumed = []
    labels = torch.full((H, W), PRED_CLASS, dtype=torch.long)
    self.samples = [(
        torch.full((7, H, W), float(i), dtype=torch.float),           # in_vol
        torch.full((7, H, W), float(i) * 0.5, dtype=torch.float),     # pre_in_vol
        torch.ones((H, W), dtype=torch.float),                        # proj_mask
        labels,                                                       # labels
        torch.zeros(1, dtype=torch.float),                            # filler
        torch.tensor([i], dtype=torch.long),                          # path_seq
        torch.tensor([i], dtype=torch.long),                          # path_name
    ) for i in range(size)]
    assert all(len(s) == self.N_FIELDS for s in self.samples)

  def __len__(self):
    return self.size

  def __getitem__(self, index):
    self.consumed.append(index)
    return self.samples[index]


class StubParser:
  """The parser contract the trainer relies on, minus any dataset on disk.

  ``get_train_set()``/``get_valid_set()`` return DataLoaders, built with the
  same kwargs the real parsers use: ``shuffle=shuffle_train`` for train,
  ``shuffle=False`` for val, ``drop_last=True``.
  """

  def __init__(self, train_dataset, valid_dataset, n_classes, batch_size,
               num_workers, drop_last, shuffle_train):
    self.train_dataset = train_dataset
    self.valid_dataset = valid_dataset
    self.n_classes = n_classes
    self.trainloader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=shuffle_train,
        num_workers=num_workers, drop_last=drop_last)
    self.validloader = torch.utils.data.DataLoader(
        valid_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, drop_last=drop_last)

  def get_train_set(self):
    return self.trainloader

  def get_valid_set(self):
    return self.validloader

  def get_n_classes(self):
    return self.n_classes

  def get_train_size(self):
    # The parsers count BATCHES here; trainer.py uses it as steps_per_epoch.
    return len(self.trainloader)

  def get_valid_size(self):
    return len(self.validloader)

  def get_xentropy_class_string(self, i):
    return "class_%d" % i

  def to_color(self, label):
    return label


class StubLogger:
  """Stands in for common.logger.Logger so no tb directory is needed."""

  def __init__(self):
    self.scalars = []

  def scalar_summary(self, tag, value, epoch):
    self.scalars.append((tag, value, epoch))

  def histo_summary(self, tag, values, epoch):
    pass


def make_mini_trainer(parser, mini_chunk, mini_valid):
  """A Trainer carrying only what the two mini loader helpers read."""
  t = Trainer.__new__(Trainer)
  t.parser = parser
  t.mini_chunk = int(mini_chunk)
  t.mini_valid = int(mini_valid)
  return t


def make_tiny_net(n_classes):
  """Bias-only 1x1 convs: the argmax is `PRED_CLASS` for ANY input.

  Zeroing the conv weights makes the logits input-independent, so IoU is
  exactly 1 and the `*_best` checkpoint writes are deterministic rather than a
  coin flip on a random argmax.  The optimizer still steps -- the biases have
  real gradients.
  """
  class TinyNet(torch.nn.Module):
    def __init__(self):
      super().__init__()
      self.cur = torch.nn.Conv2d(7, n_classes, 1)
      self.pre = torch.nn.Conv2d(7, n_classes, 1)
      with torch.no_grad():
        for conv in (self.cur, self.pre):
          conv.weight.zero_()
          conv.bias.zero_()
          conv.bias[PRED_CLASS] += 1.0

    def forward(self, in_vol, pre_in_vol, motion=None, radar_vec=None):
      assert radar_vec is None, "the stub parser emits no radar vector"
      return torch.softmax(self.cur(in_vol) + self.pre(pre_in_vol), dim=1)

  return TinyNet()


def make_full_trainer(parser, logdir, n_classes, mini_chunk, mini_valid,
                      batch_size, max_epochs):
  """A Trainer carrying the attributes train()/train_epoch()/validate() read.

  ``__init__`` is bypassed on purpose: it loads a parser module off disk and
  builds FourDenoiseNet, neither of which this test needs.  The device is pinned
  to CPU and ``gpu`` stays False, so every branch of `to_device`/empty_cache is
  skipped and nothing can reach the accelerator.
  """
  t = Trainer.__new__(Trainer)
  t.ARCH = {"train": {"max_epochs": max_epochs, "report_batch": 1,
                      "report_epoch": 1, "show_scans": False,
                      "save_scans": False, "save_summary": False,
                      "batch_size": batch_size, "workers": 0, "lr": 0.05,
                      "momentum": 0.9, "w_decay": 0.0, "epsilon_w": 1e-3,
                      "wup_epochs": 1, "lr_decay": 0.98}}
  t.DATA = {}
  t.datadir = logdir
  t.log = logdir
  t.path = None
  t.epoch = 0
  t.info = {"train_update": 0, "train_loss": 0, "train_acc": 0,
            "train_iou": 0, "valid_loss": 0, "valid_acc": 0, "valid_iou": 0,
            "best_train_iou": 0, "best_val_iou": 0}
  t.mini_chunk = int(mini_chunk)
  t.mini_valid = int(mini_valid)
  t.parser = parser
  # Class 0 gets weight 0, which is what makes train() build an ignore_class.
  weights = torch.ones(n_classes)
  weights[0] = 0.0
  t.loss_w = weights
  t.model = make_tiny_net(n_classes)
  t.model_single = t.model
  t.device = torch.device("cpu")
  t.gpu = False
  t.multi_gpu = False
  t.n_gpus = 1
  t.criterion = torch.nn.NLLLoss(weight=t.loss_w)
  t.ls = Lovasz_softmax(ignore=0)
  t.optimizer = torch.optim.SGD([{"params": t.model.parameters()}],
                                lr=t.ARCH["train"]["lr"],
                                momentum=t.ARCH["train"]["momentum"],
                                weight_decay=t.ARCH["train"]["w_decay"])
  steps_per_epoch = parser.get_train_size()
  t.scheduler = warmupLR(optimizer=t.optimizer, lr=t.ARCH["train"]["lr"],
                         warmup_steps=int(t.ARCH["train"]["wup_epochs"]
                                          * steps_per_epoch),
                         momentum=t.ARCH["train"]["momentum"],
                         decay=t.ARCH["train"]["lr_decay"] ** (1 / steps_per_epoch))
  t.tb_logger = StubLogger()
  t.batch_time_t = AverageMeter()
  t.data_time_t = AverageMeter()
  t.batch_time_e = AverageMeter()
  return t


# ------------------------------------------------------- loader-construction
def check_loaders():
  """The base has no `.shuffle`; the mini loaders must still build and mirror it."""
  train_ds = RecordingDataset(TRAIN_SIZE, "train")
  valid_ds = RecordingDataset(VALID_SIZE, "valid")
  parser = StubParser(train_ds, valid_ds, N_CLASSES, BATCH, 0, True, True)

  base = parser.get_train_set()
  assert isinstance(base, torch.utils.data.DataLoader)
  assert not hasattr(base, "shuffle"), \
      "a DataLoader should not expose .shuffle -- that is the crash this guards"
  assert isinstance(base.sampler, torch.utils.data.RandomSampler)

  t = make_mini_trainer(parser, mini_chunk=CHUNK, mini_valid=VALID_M)
  loader, line = t._mini_train_loader(0)
  assert line == "mini chunk [0,%d)/%d" % (CHUNK, TRAIN_SIZE), line
  assert isinstance(loader, torch.utils.data.DataLoader)
  assert isinstance(loader.sampler, torch.utils.data.RandomSampler), \
      "a shuffled base must give a shuffled chunk loader"
  assert isinstance(loader.dataset, torch.utils.data.Subset)
  assert list(loader.dataset.indices) == list(range(CHUNK))
  for attr in ("batch_size", "num_workers", "drop_last"):
    assert getattr(loader, attr) == getattr(base, attr), \
        "%s not mirrored: %s vs %s" % (attr, getattr(loader, attr),
                                       getattr(base, attr))
  assert loader.batch_size == BATCH and loader.drop_last is True

  val = t._mini_valid_loader()
  assert isinstance(val, torch.utils.data.DataLoader)
  assert isinstance(val.sampler, torch.utils.data.SequentialSampler), \
      "validation must never shuffle"
  assert list(val.dataset.indices) == list(range(VALID_M)), \
      "mini validation must be the fixed first-M subset"
  vbase = parser.get_valid_set()
  assert isinstance(vbase.sampler, torch.utils.data.SequentialSampler)
  for attr in ("batch_size", "num_workers", "drop_last"):
    assert getattr(val, attr) == getattr(vbase, attr), \
        "val %s not mirrored" % attr

  # An unshuffled base must give an UNshuffled chunk loader (the iff half).
  quiet = StubParser(train_ds, valid_ds, N_CLASSES, BATCH, 0, True, False)
  assert isinstance(quiet.get_train_set().sampler,
                    torch.utils.data.SequentialSampler)
  quiet_tr = make_mini_trainer(quiet, mini_chunk=CHUNK, mini_valid=0)
  loader2, _line = quiet_tr._mini_train_loader(0)
  assert isinstance(loader2.sampler, torch.utils.data.SequentialSampler), \
      "the chunk loader must shuffle only when the base did"

  # Off mode and a whole-split chunk/subset keep the parser's own loader.
  off = make_mini_trainer(parser, mini_chunk=0, mini_valid=0)
  assert off._mini_train_loader(0) == (None, None)
  assert off._mini_valid_loader() is None
  whole, wline = make_mini_trainer(parser, mini_chunk=TRAIN_SIZE,
                                   mini_valid=0)._mini_train_loader(0)
  assert whole is None and wline == "mini chunk [0,%d)/%d" % (TRAIN_SIZE,
                                                             TRAIN_SIZE), wline
  assert make_mini_trainer(parser, mini_chunk=0,
                           mini_valid=VALID_SIZE)._mini_valid_loader() is None, \
      "a val subset covering the whole split must fall back to the parser loader"
  # Cyclic wrap: epoch 1 of a 6-item split with chunk 4 -> [4,6).
  _l, line1 = make_mini_trainer(parser, mini_chunk=CHUNK,
                                mini_valid=0)._mini_train_loader(1)
  assert line1 == "mini chunk [%d,%d)/%d" % (CHUNK, TRAIN_SIZE, TRAIN_SIZE), line1
  print("loaders: base DataLoader has no .shuffle; the chunk loader shuffles "
        "iff the base used RandomSampler; the val loader never shuffles; "
        "batch_size/num_workers/drop_last mirrored; off/whole-split stay None")


# ------------------------------------------------------------ end-to-end half
def check_end_to_end(logdir):
  """One REAL Trainer epoch: 2 mini-batches + mini validation, on CPU."""
  train_ds = RecordingDataset(TRAIN_SIZE, "train")
  valid_ds = RecordingDataset(VALID_SIZE, "valid")
  parser = StubParser(train_ds, valid_ds, N_CLASSES, BATCH, 0, True, True)
  torch.manual_seed(0)
  t = make_full_trainer(parser, logdir, N_CLASSES,
                        mini_chunk=CHUNK, mini_valid=VALID_M,
                        batch_size=BATCH, max_epochs=1)

  stdout = io.StringIO()
  with contextlib.redirect_stdout(stdout):
    t.train()
  out = stdout.getvalue()

  log_path = os.path.join(logdir, "log.txt")
  assert os.path.isfile(log_path), "trainer never wrote log.txt"
  log = open(log_path).read()

  # 1. The chunk marker: printed AND appended to log.txt.
  want = "mini chunk [%d,%d)/%d" % (0, CHUNK, TRAIN_SIZE)
  assert re.search(r"^epoch 0 \| " + re.escape(want) + r"$", out, re.M), \
      "stdout lacks the chunk line %r; got:\n%s" % (want, out)
  assert re.search(r"^" + re.escape(want) + r"$", log, re.M), \
      "log.txt lacks the chunk line %r; got:\n%s" % (want, log)

  # 2. Exactly 2 batches of the 4-item chunk, and nothing outside it.
  assert len(train_ds.consumed) == CHUNK, train_ds.consumed
  assert sorted(train_ds.consumed) == list(range(CHUNK)), train_ds.consumed
  assert "Epoch: [0][1/2]" in out, \
      "train_epoch() did not report 2 batches; got:\n%s" % out

  # 3. Validation ran over the FIXED first-M subset only.
  assert valid_ds.consumed == list(range(VALID_M)), \
      "mini validation must walk the first %d val items in order, got %s" \
      % (VALID_M, valid_ds.consumed)
  assert len(parser.validloader.dataset) == VALID_SIZE, \
      "the split itself must be bigger than the subset"
  assert len(parser.get_valid_set()) == VALID_SIZE // BATCH == 3, \
      "the full val loader would have been %d batches" % (VALID_SIZE // BATCH)
  assert "Validation set:" in out, "validation never ran"
  assert "IoU class 0 [class_0]" in out, "per-class IoU lines missing"
  assert t.info["valid_iou"] > 0 and t.info["valid_loss"] > 0, t.info
  assert t.info["train_iou"] > 0 and t.info["train_loss"] > 0, t.info

  # 4. Checkpoints landed, including the durable per-epoch file.
  for suffix in ("", "_train_best", "_valid_best", "_epoch_0"):
    path = os.path.join(logdir, "FourDenoiseNet" + suffix)
    assert os.path.isfile(path), "missing checkpoint %s" % path
  ck = torch.load(os.path.join(logdir, "FourDenoiseNet_epoch_0"),
                  map_location="cpu", weights_only=False)
  assert ck["epoch"] == 0
  assert "train_hetero" in ck["info"], ck["info"].keys()

  # 5. The epoch actually stepped the optimizer and logged scalars.
  assert len(t.tb_logger.scalars) > 0, "no scalar summaries recorded"
  print("end-to-end: one epoch ran on CPU -- 2 mini-batches over "
        "[0,%d)/%d, validation over the fixed first %d of %d items, `%s` in "
        "stdout and log.txt, 4 checkpoints written"
        % (CHUNK, TRAIN_SIZE, VALID_M, VALID_SIZE, want))


def import_trainer_stack():
  """Bind the trainer stack into MODULE globals (the helpers below use them).

  Returns False -- after printing a skip note -- when trainer.py cannot be
  imported on this interpreter (it imports cv2/matplotlib at module scope).
  """
  global Trainer, AverageMeter, warmupLR, Lovasz_softmax
  for p in (TRAIN, SEMANTIC):
    if p not in sys.path:
      sys.path.insert(0, p)
  os.chdir(SEMANTIC)
  try:
    import __init__ as booger                    # noqa: F401,E402
    from common.avgmeter import AverageMeter     # noqa: E402
    from common.warmupLR import warmupLR         # noqa: E402
    from tasks.semantic.modules.Lovasz_Softmax import Lovasz_softmax  # noqa: E402
    from tasks.semantic.modules.trainer import Trainer  # noqa: E402
  except ImportError as exc:                     # pragma: no cover
    print("skip[mini-loader]: trainer import unavailable (%s); static half "
          "already checked" % exc)
    return False
  return True


def main():
  check(check_static)

  if torch is None:                              # pragma: no cover
    print("skip[mini-loader]: torch unavailable; static half already checked")
    return 1 if FAILED else 0
  if not import_trainer_stack():
    return 1 if FAILED else 0

  check(check_loaders)

  shutil.rmtree(WORK, ignore_errors=True)
  logdir = os.path.join(WORK, "epoch")
  os.makedirs(logdir, exist_ok=True)
  print("work dir:", logdir)
  try:
    check_args(check_end_to_end, logdir)
  finally:
    if FAILED:
      log_path = os.path.join(logdir, "log.txt")
      if os.path.isfile(log_path):
        print("--- log.txt tail ---")
        print("\n".join(open(log_path).read().splitlines()[-15:]))
    shutil.rmtree(WORK, ignore_errors=True)

  if FAILED:
    print("\nFAILURES (%d):" % len(FAILED))
    for f in FAILED:
      print("  - %s" % f)
    return 1
  print("OK: the mini-epoch loaders infer shuffle from the base sampler, and "
        "the real Trainer mini path trains one chunk, logs `mini chunk "
        "[a,b)/total`, and validates the fixed first-M subset (CPU, synthetic, "
        "no dataset)")
  return 0


if __name__ == "__main__":
  sys.exit(main())
