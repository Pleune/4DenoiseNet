#!/usr/bin/env python3
"""Compare two pipeline training runs side by side.

    python3 tools/compare_runs.py logs/pipeline/2026-11-12-201931 \
                                     logs/pipeline/2026-11-28-112120

Each argument is a `tools/pipeline.sh` run directory (the one holding
`run.json`, `data_cfg.yaml`, `arch_cfg.yaml` and the trainer output under
`log/logs/<timestamp>snowfall/log.txt`).  The tool reads only that trainer
log -- stdlib regex over text, no torch, no yaml -- and prints:

  * the FINAL validation block of each run (Loss, Jaccard, WCE, Acc, IoU avg,
    the per-class IoU lines, and -- when the trainer emitted them -- the
    per-class precision/recall/F1 lines plus macro F1), with B - A deltas;
  * the end-of-epoch training progression (the running averages the trainer
    reports on its last line of each epoch);
  * mean epoch wall-time per run.

This exists because the radar-fusion run has to be judged against the
lidar-only baseline, and eyeballing two 6 MB `log.txt` files is how a
comparison gets mis-read: the running averages are cumulative, so the number
on a mid-epoch line is not the epoch's number.

A run whose training is still going is handled, not failed: a log with no
`Validation set:` block yet (or no `log.txt` at all) is reported as
"in progress" and compared for whatever exists.  Malformed blocks are a hard
error, because silently skipping one is how a bad run looks like a good one.

Note on the epoch wall-time: `trainer.py` never resets its `batch_time_t` /
`data_time_t` meters between epochs, so the parenthesised average on a line is
cumulative over the whole run.  Epoch time is therefore estimated as
`(Time.avg + Data.avg) * iters_in_epoch` from the epoch's last line -- close
to the trainer's own `[ETA]` bracket, but smoothed across epochs rather than
exact for one of them.
"""
import argparse
import glob
import json
import os
import re
import sys

LOG_GLOB = os.path.join("log", "logs", "*snowfall", "log.txt")
LOG_GLOB_ANY = os.path.join("log", "logs", "*", "log.txt")

TRAIN_RE = re.compile(
    r"Epoch: \[(?P<epoch>\d+)\]\[(?P<iter>\d+)/(?P<iters>\d+)\] \| "
    r"Time (?P<time_val>\S+) \((?P<time_avg>\S+)\) \| "
    r"Data (?P<data_val>\S+) \((?P<data_avg>\S+)\) \| "
    r"Loss (?P<loss_val>\S+) \((?P<loss_avg>\S+)\) \| "
    r"acc (?P<acc_val>\S+) \((?P<acc_avg>\S+)\) \| "
    r"IoU (?P<iou_val>\S+) \((?P<iou_avg>\S+)\)")

VALID_KEY_RE = re.compile(r"^(?P<key>Loss|Jaccard|WCE|Acc|IoU) avg (?P<val>\S+)$")
BATCH_TIME_RE = re.compile(r"^Time avg per batch (?P<val>\S+)$")
CLASS_RE = re.compile(r"^IoU class (?P<idx>\d+) \[(?P<name>[^]]*)\] = (?P<val>\S+)$")
# trainer.py also emits per-class precision/recall/F1 and a macro F1; logs
# written before that simply contain no such lines, so these stay optional.
PRF_RE = re.compile(
    r"^(?P<key>Precision|Recall|F1) class (?P<idx>\d+)"
    r" \[(?P<name>[^]]*)\] = (?P<val>\S+)$")
MACRO_F1_RE = re.compile(r"^F1 macro avg (?P<val>\S+)$")


class RunError(Exception):
    """The argument is not a pipeline run directory."""


class LogFormatError(Exception):
    """log.txt contains a block the parser refuses to guess about."""


def number(token):
    """float() that keeps 'nan'/'inf' readable instead of raising."""
    try:
        return float(token)
    except ValueError:
        return float("nan")


class Epoch:
    """The trainer's last reported line of one epoch (running averages)."""

    def __init__(self, epoch, iters):
        self.epoch = epoch
        self.iters = iters          # batches per epoch, from `[i/N]`
        self.last_iter = None       # index of the last reported batch
        self.loss = None
        self.acc = None
        self.iou = None
        self.batch_avg = None       # cumulative Time.avg at that line
        self.data_avg = None        # cumulative Data.avg at that line
        self.validated = False      # a validation block follows this epoch

    @property
    def seconds(self):
        """Estimated epoch wall-time; see the module docstring."""
        if self.batch_avg is None or self.data_avg is None or not self.iters:
            return None
        return (self.batch_avg + self.data_avg) * self.iters

    @property
    def complete(self):
        return self.validated


class Validation:
    """One `Validation set:` block."""

    def __init__(self, line_no):
        self.line_no = line_no
        self.batch_time = None
        self.loss = None
        self.jaccard = None
        self.wce = None
        self.acc = None
        self.iou = None
        self.classes = []           # [(name, value)] in log order
        self.precision = []         # [(name, value)]; empty in older logs
        self.recall = []
        self.f1 = []
        self.f1_macro = None

    def class_map(self):
        return dict(self.classes)

    def prf_map(self, key):
        """{class name: value} for 'precision', 'recall' or 'f1'."""
        return dict(getattr(self, key))

    @property
    def has_class_metrics(self):
        """True when this block carries the precision/recall/F1 lines."""
        return bool(self.precision or self.recall or self.f1
                    or self.f1_macro is not None)


def parse_log_text(text, source="<log>"):
    """Parse trainer log text -> (epochs dict keyed by epoch, validations)."""
    epochs = {}
    validations = []
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if line.startswith("Validation set:"):
            block, index = parse_validation(lines, index, source)
            validations.append(block)
            if epochs:
                # The block closes the epoch that precedes it.
                epochs[max(epochs)].validated = True
            continue
        match = TRAIN_RE.search(lines[index])
        if match:
            epoch = int(match.group("epoch"))
            row = epochs.get(epoch)
            if row is None:
                row = Epoch(epoch, int(match.group("iters")))
                epochs[epoch] = row
            # Later lines of the same epoch supersede earlier ones: the running
            # average at the END of the epoch is the epoch's number.
            row.last_iter = int(match.group("iter"))
            row.loss = number(match.group("loss_avg"))
            row.acc = number(match.group("acc_avg"))
            row.iou = number(match.group("iou_avg"))
            row.batch_avg = number(match.group("time_avg"))
            row.data_avg = number(match.group("data_avg"))
        index += 1
    return epochs, validations


def parse_validation(lines, header_index, source):
    """Read the metric lines after a `Validation set:` header.

    Returns (block, next_index).  The line that ends the block is NOT consumed,
    so a training line printed immediately after the block is still parsed.
    """
    block = Validation(header_index + 1)
    seen = 0
    junk = None
    index = header_index + 1
    while index < len(lines):
        line = lines[index].strip()
        batch = BATCH_TIME_RE.match(line)
        metric = VALID_KEY_RE.match(line)
        class_line = CLASS_RE.match(line)
        prf_line = PRF_RE.match(line)
        macro_line = MACRO_F1_RE.match(line)
        if batch:
            block.batch_time = number(batch.group("val"))
            seen += 1
        elif metric:
            setattr(block, metric.group("key").lower(),
                    number(metric.group("val")))
            seen += 1
        elif class_line:
            block.classes.append((class_line.group("name"),
                                 number(class_line.group("val"))))
            seen += 1
        elif macro_line:
            block.f1_macro = number(macro_line.group("val"))
            seen += 1
        elif prf_line:
            getattr(block, prf_line.group("key").lower()).append(
                (prf_line.group("name"), number(prf_line.group("val"))))
            seen += 1
        elif not line:
            pass                                    # blank line inside a block
        else:
            junk = (index + 1, line)
            break                                   # block ends at foreign text
        index += 1
    if not seen:
        detail = ("first line after the header is %r (line %d)"
                  % (junk[1], junk[0])) if junk else "the block is empty"
        raise LogFormatError(
            "%s:%d: 'Validation set:' block has no metric lines -- %s"
            % (source, header_index + 1, detail))
    return block, index


def find_log(run_dir):
    """The trainer log.txt for a run dir, or None when it does not exist yet."""
    if not os.path.isdir(run_dir):
        raise RunError("no such directory: %s" % run_dir)
    if not os.path.isdir(os.path.join(run_dir, "log", "logs")):
        raise RunError("%s is not a pipeline run dir (no log/logs/; pass the "
                       "dir tools/pipeline.sh created)" % run_dir)
    hits = glob.glob(os.path.join(run_dir, LOG_GLOB))
    fallback = False
    if not hits:
        hits = glob.glob(os.path.join(run_dir, LOG_GLOB_ANY))
        fallback = bool(hits)
    if not hits:
        return None, None
    hits.sort(key=lambda p: os.path.getmtime(p))
    note = None
    if len(hits) > 1:
        note = ("%d trainer logs under %s; using the newest (%s)"
                % (len(hits), run_dir, os.path.relpath(hits[-1], run_dir)))
    elif fallback:
        note = ("no *snowfall log dir under %s; matched %s"
                % (run_dir, os.path.relpath(hits[-1], run_dir)))
    return hits[-1], note


def read_run(run_dir, label):
    """Everything the report needs about one run."""
    run = {"label": label, "dir": run_dir, "log": None, "note": None,
           "meta": {}, "meta_error": None, "epochs": {}, "validations": [],
           "in_progress": False}
    run["log"], run["note"] = find_log(run_dir)
    path = os.path.join(run_dir, "run.json")
    if os.path.isfile(path):
        try:
            with open(path) as handle:
                run["meta"] = json.load(handle)
        except (ValueError, OSError) as exc:
            run["meta_error"] = "run.json unreadable: %s" % exc
    if run["log"] is None:
        run["in_progress"] = True
        return run
    with open(run["log"], errors="replace") as handle:
        epochs, validations = parse_log_text(handle.read(), source=run["log"])
    run["epochs"] = epochs
    run["validations"] = validations
    if not validations:
        run["in_progress"] = True
    return run


def mean_epoch_seconds(run):
    """Mean estimated epoch wall-time over COMPLETED epochs (or None)."""
    values = [row.seconds for _epoch, row in sorted(run["epochs"].items())
              if row.complete and row.seconds is not None]
    if not values:
        return None
    return sum(values) / len(values)


def describe(run):
    """One-line label, e.g. `lidar-only` / `radar`, from run.json."""
    meta = run["meta"]
    radar = meta.get("use_radar")
    if radar is None:
        return ""
    return "radar" if radar else "lidar-only"


def cell(value, width, prec):
    if value is None:
        return "-".rjust(width)
    return ("%.*f" % (prec, value)).rjust(width)


def delta_cell(a, b, width, prec):
    if a is None or b is None:
        return "-".rjust(width)
    return "%+.3f" % (b - a) if prec <= 3 else "%+.4f" % (b - a)


def seconds_cell(value, width=10):
    """One token, so a table row stays whitespace-parsable."""
    if value is None:
        return "-".rjust(width)
    if value < 60:
        text = "%.1fs" % value
    elif value < 3600:
        text = "%.1fmin" % (value / 60)
    else:
        text = "%.2fh" % (value / 3600)
    return text.rjust(width)


METRICS = [
    ("Loss", "loss", 4),
    ("Jaccard", "jaccard", 4),
    ("WCE", "wce", 4),
    ("Acc", "acc", 3),
    ("IoU avg", "iou", 3),
]


def header(run):
    print("run %s  %s" % (run["label"], run["dir"]))
    if run["meta"]:
        bits = []
        for key in ("dataset_root", "version", "epochs", "keyframes", "n_scenes",
                    "use_radar"):
            if key in run["meta"]:
                bits.append("%s=%s" % (key, run["meta"][key]))
        if bits:
            print("       %s" % "  ".join(bits))
    if run["meta_error"]:
        print("       %s" % run["meta_error"])
    tag = describe(run)
    if tag:
        print("       mode: %s" % tag)
    if run["log"]:
        print("       trainer log: %s" % run["log"])
    else:
        print("       trainer log: none yet -- training has not written log.txt")
    if run["note"]:
        print("       note: %s" % run["note"])


def print_final(a, b):
    va = a["validations"][-1] if a["validations"] else None
    vb = b["validations"][-1] if b["validations"] else None
    print("\nFINAL VALIDATION BLOCK")
    if va is None and vb is None:
        print("  neither run has completed a validation pass yet.")
        return
    print("  %-10s %10s %10s %12s" % ("metric", "A", "B", "delta (B-A)"))
    for name, key, prec in METRICS:
        print("  %-10s %s %s %s"
              % (name, cell(getattr(va, key) if va else None, 10, prec),
                 cell(getattr(vb, key) if vb else None, 10, prec),
                 delta_cell(getattr(va, key) if va else None,
                            getattr(vb, key) if vb else None, 12, prec)))
    if va is None or vb is None:
        missing = [r["label"] for r, v in ((a, va), (b, vb)) if v is None]
        print("  (no validation block yet in run %s)" % "/".join(missing))
    names = []
    for block in (va, vb):
        if block:
            for name, _value in block.classes:
                if name not in names:
                    names.append(name)
    if names:
        print("\n  per-class IoU (final validation)")
        print("  %-12s %10s %10s %12s" % ("class", "A", "B", "delta (B-A)"))
        map_a = va.class_map() if va else {}
        map_b = vb.class_map() if vb else {}
        for name in names:
            print("  %-12s %s %s %s"
                  % (name, cell(map_a.get(name), 10, 3),
                     cell(map_b.get(name), 10, 3),
                     delta_cell(map_a.get(name), map_b.get(name), 12, 3)))
    print_class_metrics(va, vb)


def print_class_metrics(va, vb):
    """Per-class precision/recall/F1 rows, with '-' for logs that lack them."""
    present = any(block is not None and block.has_class_metrics
                  for block in (va, vb))
    if not present:
        print("\n  per-class precision / recall / F1: neither log has those lines"
              " (trainer.py emits them only in newer runs)")
        return
    names = []
    for block in (va, vb):
        if not block:
            continue
        for key in ("precision", "recall", "f1"):
            for name, _value in getattr(block, key):
                if name not in names:
                    names.append(name)
    maps = {}
    for label, block in (("A", va), ("B", vb)):
        maps[label] = {key: (block.prf_map(key) if block else {})
                       for key in ("precision", "recall", "f1")}
    print("\n  per-class precision / recall / F1 (final validation)")
    print("  %-12s %7s %7s %7s %7s %7s %7s %10s"
          % ("class", "A prec", "A rec", "A f1", "B prec", "B rec", "B f1",
             "delta f1"))
    for name in names:
        values = [maps["A"][key].get(name) for key in
                  ("precision", "recall", "f1")] \
            + [maps["B"][key].get(name) for key in ("precision", "recall", "f1")]
        fa, fb = values[2], values[5]
        delta = "-" if fa is None or fb is None else "%+.3f" % (fb - fa)
        print("  %-12s %s %s %s %s %s %s %s"
              % (name, cell(values[0], 7, 3), cell(values[1], 7, 3),
                 cell(values[2], 7, 3), cell(values[3], 7, 3),
                 cell(values[4], 7, 3), cell(values[5], 7, 3),
                 delta.rjust(10)))
    ma = va.f1_macro if va else None
    mb = vb.f1_macro if vb else None
    delta = "-" if ma is None or mb is None else "%+.3f" % (mb - ma)
    print("  %-12s %s %s %s %s %s %s %s"
          % ("F1 macro avg", "-".rjust(7), "-".rjust(7), cell(ma, 7, 3),
             "-".rjust(7), "-".rjust(7), cell(mb, 7, 3), delta.rjust(10)))
    missing = [label for label, block in (("A", va), ("B", vb))
               if block is not None and not block.has_class_metrics]
    if missing:
        print("  (run %s logged no precision/recall/F1 lines)" % "/".join(missing))


def print_progression(a, b):
    print("\nTRAINING PROGRESSION (end-of-epoch running averages)")
    epochs = sorted(set(a["epochs"]) | set(b["epochs"]))
    if not epochs:
        print("  no training lines parsed in either run.")
        return
    print("  epoch |       A: loss      acc      iou   epoch time | "
          "       B: loss      acc      iou   epoch time")
    for epoch in epochs:
        ea = a["epochs"].get(epoch)
        eb = b["epochs"].get(epoch)
        print("  %5d | %10s %8s %8s %11s | %10s %8s %8s %11s"
              % (epoch,
                 cell(ea.loss if ea else None, 10, 4),
                 cell(ea.acc if ea else None, 8, 3),
                 cell(ea.iou if ea else None, 8, 3),
                 seconds_cell(ea.seconds if ea else None, 11),
                 cell(eb.loss if eb else None, 10, 4),
                 cell(eb.acc if eb else None, 8, 3),
                 cell(eb.iou if eb else None, 8, 3),
                 seconds_cell(eb.seconds if eb else None, 11)))
    partial = [r for r in (a, b)
               if any(not e.complete for e in r["epochs"].values())]
    if partial:
        print("  (rows marked without a following validation block are an epoch "
              "still in progress or interrupted)")


def print_summary(a, b):
    print("\nSUMMARY")
    rows = [
        ("validation passes", len(a["validations"]), len(b["validations"]), 0),
        ("epochs logged", len(a["epochs"]), len(b["epochs"]), 0),
        ("mean epoch time", mean_epoch_seconds(a), mean_epoch_seconds(b), 1),
    ]
    print("  %-16s %10s %10s %12s" % ("", "A", "B", "delta (B-A)"))
    for name, value_a, value_b, prec in rows:
        if name == "mean epoch time":
            change = ("-" if value_a is None or value_b is None
                      else "%+.1fs" % (value_b - value_a))
            print("  %-16s %s %s %s"
                  % (name, seconds_cell(value_a, 10),
                     seconds_cell(value_b, 10), change.rjust(12)))
        else:
            print("  %-16s %s %s %s"
                  % (name, cell(value_a, 10, prec), cell(value_b, 10, prec),
                     delta_cell(value_a, value_b, 12, prec)))
    for run in (a, b):
        if run["in_progress"]:
            print("  run %s is still training (no completed validation block)."
                  % run["label"])


def compare(a, b):
    print("=" * 72)
    header(a)
    header(b)
    print("=" * 72)
    print_final(a, b)
    print_progression(a, b)
    print_summary(a, b)


def main(argv):
    parser = argparse.ArgumentParser(
        description="Compare two pipeline run dirs (trainer log.txt) side by side.")
    parser.add_argument("run_a", help="baseline run dir, e.g. logs/pipeline/<ts>")
    parser.add_argument("run_b", help="candidate run dir; deltas are B - A")
    args = parser.parse_args(argv)
    try:
        a = read_run(os.path.normpath(args.run_a), "A")
        b = read_run(os.path.normpath(args.run_b), "B")
    except RunError as exc:
        print("error: %s" % exc)
        return 2
    except LogFormatError as exc:
        print("error: %s" % exc)
        return 1
    except OSError as exc:
        print("error: cannot read %s: %s" % (args.run_a if exc.filename is None
                                             else exc.filename, exc))
        return 1
    compare(a, b)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
