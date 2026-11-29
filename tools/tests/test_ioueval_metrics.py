#!/usr/bin/env python3
# This file is covered by the LICENSE file in the root of this project.
"""iouEval precision / recall / F1 must match hand-computed values.

What this test defends
----------------------
`Trainer.validate()` and `eval_checkpoint.py` both print per-class
`Precision class N [name] = x`, `Recall class N [name] = x`,
`F1 class N [name] = x` and `F1 macro avg x`, and `tools/compare_runs.py`
diffs those numbers between runs.  Nothing else checks the arithmetic, so a
wrong denominator or an unguarded divide-by-zero would quietly publish
plausible-but-wrong scores -- and would crash on a validation pass where some
class never appears (the unlabelled class is ignored, so it has zero support).

The counts below are written as pred/gt pairs so the real `addBatch()`
accumulation path is exercised, not a hand-set confusion matrix.  Rows are
predictions, columns are ground truth, which is what `getStats()` assumes
(`fp = conf.sum(dim=1) - tp`, `fn = conf.sum(dim=0) - tp`).

Needs a torch-capable interpreter; self-skips on the suite's stub torch, the
same way `test_eval_checkpoint.py` does.
"""
import importlib.util
import os
import sys

import _common as C

# The stub torch in tools/torchstub has no tensor arithmetic; load the real
# module from its file so nothing else on sys.path can shadow it.
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != C.STUB]

IOEVAL = os.path.join(C.SEMANTIC, "modules", "ioueval.py")
TOL = 1e-4
FAILED = []


def torch_available():
    try:
        import torch
    except Exception:
        return False
    return hasattr(torch, "tensor") and hasattr(torch, "backends")


def load_ioueval():
    spec = importlib.util.spec_from_file_location("ioueval_under_test", IOEVAL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluator(module, n_classes, ignore, counts):
    """iouEval fed `counts = {(pred, gt): n}` through the real addBatch()."""
    import torch
    evaluator = module.iouEval(n_classes, torch.device("cpu"), ignore)
    if counts:
        preds = []
        gts = []
        for (pred, gt), n in counts.items():
            preds.extend([pred] * n)
            gts.extend([gt] * n)
        evaluator.addBatch(torch.tensor([preds]), torch.tensor([gts]))
    return evaluator


def close(name, got, want):
    assert abs(got - want) < TOL, "%s: got %.6f, want %.6f" % (name, got, want)


def check_supported_classes():
    """tp/fp/fn of 100/20/30 and 50/30/20 give exact textbook values."""
    module = load_ioueval()
    ev = evaluator(module, 4, [0], {(1, 0): 10, (1, 1): 100, (1, 2): 20,
                                    (2, 0): 5, (2, 1): 30, (2, 2): 50})
    precision, recall, f1, macro = ev.getClassMetrics()
    # class 1: tp 100, fp 20, fn 30
    close("clean precision", precision[1], 100.0 / 120.0)
    close("clean recall", recall[1], 100.0 / 130.0)
    close("clean f1", f1[1], 0.800)
    # class 2: tp 50, fp 30, fn 20
    close("noise precision", precision[2], 50.0 / 80.0)
    close("noise recall", recall[2], 50.0 / 70.0)
    close("noise f1", f1[2], 2 * 50.0 / (2 * 50.0 + 30.0 + 20.0))
    close("macro f1", macro, (0.800 + 2 * 50.0 / 150.0) / 2.0)
    print("  ok: precision/recall/F1 match hand-computed values "
          "(%.3f/%.3f/%.3f and %.3f/%.3f/%.3f, macro %.3f)"
          % (precision[1], recall[1], f1[1], precision[2], recall[2], f1[2],
             macro))


def check_ignored_and_empty_classes():
    """An ignored class and a never-seen class are 0.0 and out of the macro."""
    module = load_ioueval()
    ev = evaluator(module, 4, [0], {(1, 0): 10, (1, 1): 100, (1, 2): 20,
                                    (2, 0): 5, (2, 1): 30, (2, 2): 50})
    precision, recall, f1, macro = ev.getClassMetrics()
    for i in (0, 3):
        close("class %d precision" % i, precision[i], 0.0)
        close("class %d recall" % i, recall[i], 0.0)
        close("class %d f1" % i, f1[i], 0.0)
    assert macro > 0.0, macro
    # macro averages only classes with support, so class 3 does not dilute it
    assert abs(macro - (f1[1] + f1[2]) / 2.0) < TOL, macro
    print("  ok: ignored/unseen classes report 0.0 and stay out of macro F1")


def check_zero_divide_guards():
    """Predicted-only, ground-truth-only and empty evaluators must not crash."""
    module = load_ioueval()
    # class 1 predicted but never present in the truth: fp only,
    # class 2 in the truth but never predicted: fn only.
    ev = evaluator(module, 3, [0], {(1, 2): 7})
    precision, recall, f1, macro = ev.getClassMetrics()
    close("fp-only precision", precision[1], 0.0)
    close("fp-only recall", recall[1], 0.0)
    close("fp-only f1", f1[1], 0.0)
    close("fn-only precision", precision[2], 0.0)
    close("fn-only recall", recall[2], 0.0)
    close("fn-only f1", f1[2], 0.0)
    # both classes have support and score 0, so the macro average is 0, not NaN
    close("macro with no correct prediction", macro, 0.0)
    # nothing added at all: every class lacks support
    ev = evaluator(module, 3, [0], {})
    precision, recall, f1, macro = ev.getClassMetrics()
    assert [float(v) for v in (precision.sum(), recall.sum(), f1.sum())] \
        == [0.0, 0.0, 0.0]
    close("macro of an empty run", macro, 0.0)
    print("  ok: divide-by-zero guarded (fp-only, fn-only and empty evaluator)")


def check_perfect_class():
    module = load_ioueval()
    ev = evaluator(module, 3, [0], {(1, 1): 10, (2, 2): 5})
    precision, recall, f1, macro = ev.getClassMetrics()
    for i in (1, 2):
        close("class %d precision" % i, precision[i], 1.0)
        close("class %d recall" % i, recall[i], 1.0)
        close("class %d f1" % i, f1[i], 1.0)
    close("macro of a perfect run", macro, 1.0)
    print("  ok: a perfect class gives precision = recall = F1 = 1.000")


def check_single_metric_helpers():
    """getPrecision/getRecall/getF1 must agree with getClassMetrics()."""
    module = load_ioueval()
    ev = evaluator(module, 4, [0], {(1, 1): 100, (1, 2): 20, (2, 1): 30,
                                    (2, 2): 50})
    precision, recall, f1, macro = ev.getClassMetrics()
    helper_p = ev.getPrecision()
    helper_r = ev.getRecall()
    helper_macro, helper_f1 = ev.getF1()
    for got, want in ((helper_p, precision), (helper_r, recall),
                      (helper_f1, f1)):
        assert [round(float(v), 6) for v in got] \
            == [round(float(v), 6) for v in want], (got, want)
    close("getF1 macro", helper_macro, macro)
    # getF1() mirrors getIoU(): (mean, per-class over ALL classes)
    assert len(helper_f1) == 4, len(helper_f1)
    print("  ok: getPrecision/getRecall/getF1 mirror getClassMetrics")


def check_iou_and_acc_unchanged():
    """The new metrics must not have disturbed the existing IoU/Acc maths."""
    module = load_ioueval()
    counts = {(1, 0): 10, (1, 1): 100, (1, 2): 20, (2, 0): 5, (2, 1): 30,
              (2, 2): 50}
    ev = evaluator(module, 4, [0], counts)
    iou_mean, iou = ev.getIoU()
    # class 1: 100/(100+20+30), class 2: 50/(50+30+20), class 3: 0
    close("iou class 1", iou[1], 100.0 / 150.0)
    close("iou class 2", iou[2], 50.0 / 100.0)
    close("iou class 0 ignored", iou[0], 0.0)
    close("iou mean", iou_mean, (100.0 / 150.0 + 0.5 + 0.0) / 3.0)
    # acc = all tp / (tp + fp over included classes) = 150 / (150 + 50)
    close("acc", ev.getacc(), 150.0 / 200.0)
    print("  ok: getIoU/getacc still report the same numbers (iou %.3f, acc %.3f)"
          % (iou_mean, ev.getacc()))


def main():
    print("--- ioueval precision/recall/F1 checks")
    if not torch_available():
        print("IOUEVAL METRICS SKIPPED (no torch interpreter; run in the devshell)")
        return 0
    for check in (check_supported_classes, check_ignored_and_empty_classes,
                  check_zero_divide_guards, check_perfect_class,
                  check_single_metric_helpers, check_iou_and_acc_unchanged):
        try:
            check()
        except AssertionError as exc:
            FAILED.append("%s: %s" % (check.__name__, exc))
    if FAILED:
        print("\nFAILURES:")
        for failure in FAILED:
            print("  " + failure)
        return 1
    print("\nIOUEVAL METRICS OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
