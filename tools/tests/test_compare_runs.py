#!/usr/bin/env python3
"""The run-comparison tool: tools/compare_runs.py.

What this guards, in the order it would bite:

1. End-of-epoch values come from the LAST line of an epoch.  The trainer prints
   a running average on every 10th batch, so a mid-epoch line is not the
   epoch's number, and reading the first line instead of the last quietly
   reports the wrong progression.
2. A validation block must end WITHOUT swallowing the training line printed
   immediately after it.  The real log has `IoU class 2 ... = 0.545` followed
   straight by `Epoch: [1][0/34149]`; a scanner that consumes the terminator
   loses the first batch of every epoch after the first.
3. Deltas are B - A, including negative ones (a run that got worse).
4. A run that is still training is compared for what exists, not failed: the
   radar run typically has no `log.txt` yet when you want its config echoed
   next to the baseline's numbers.
5. A malformed validation block is a hard error.  Silently skipping it would
   let a truncated log look like a completed one.

numpy is imported only to match the suite's interpreter requirement; the tool
itself is stdlib-only, which is the point -- comparing runs must not need the
training environment.
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy  # noqa: F401  -- the suite's baseline interpreter requirement

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import REPO  # noqa: E402

sys.path.insert(0, os.path.join(REPO, "tools"))
import compare_runs  # noqa: E402

PY = sys.executable
TOOL = os.path.join(REPO, "tools", "compare_runs.py")
ITERS = 20

TRAIN_HEAD = ("Lr: 1.000e-04 | Update: 1.000e-01 mean,1.000e-01 std | ")


def train_line(epoch, index, time_avg, data_avg, loss, acc, iou):
    """One trainer progress line, shaped exactly like networks/train output."""
    return (TRAIN_HEAD +
            "Epoch: [%d][%d/%d] | Time %.3f (%.3f) | Data %.3f (%.3f) | "
            "Loss %.4f (%.4f) | acc %.3f (%.3f) | IoU %.3f (%.3f) | "
            "[0 days, 0:00:01]"
            % (epoch, index, ITERS, time_avg, time_avg, data_avg, data_avg,
               loss, loss, acc, acc, iou, iou))


def validation_block(loss, jaccard, wce, acc, iou, classes):
    lines = ["Validation set:", "Time avg per batch 0.031",
             "Loss avg %.4f" % loss, "Jaccard avg %.4f" % jaccard,
             "WCE avg %.4f" % wce, "Acc avg %.3f" % acc, "IoU avg %.3f" % iou]
    for index, (name, value) in enumerate(classes):
        lines.append("IoU class %d [%s] = %.3f" % (index, name, value))
    return "\n".join(lines)


CLASSES = [("unlabelled", 0.000), ("clean", 0.914), ("noise", 0.545)]


def log_text(two_epochs=True):
    """A complete two-epoch run log, or a single in-progress epoch."""
    parts = []
    # Epoch 0: a mid-epoch line whose averages must NOT be reported.
    parts.append(train_line(0, 0, 3.000, 0.100, 2.0000, 0.400, 0.200))
    parts.append(train_line(0, 10, 1.200, 0.050, 1.0000, 0.700, 0.500))
    parts.append(train_line(0, 19, 1.000, 0.040, 0.8000, 0.850, 0.650))
    parts.append(validation_block(0.7000, 0.3000, 0.4000, 0.900, 0.700, CLASSES))
    if not two_epochs:
        return "\n".join(parts) + "\n"
    # Epoch 1 continues immediately after the block -- the terminator check.
    parts.append(train_line(1, 0, 0.900, 0.030, 0.7000, 0.880, 0.700))
    parts.append(train_line(1, 19, 0.800, 0.020, 0.6000, 0.900, 0.750))
    parts.append(validation_block(0.6500, 0.3500, 0.3800, 0.930, 0.760,
                                  [("unlabelled", 0.010), ("clean", 0.930),
                                   ("noise", 0.600)]))
    return "\n".join(parts) + "\n"


def make_run(root, name, text=None, meta=None, log_dir="2026-01-01-00:00snowfall"):
    """A pipeline-shaped run dir: run.json + log/logs/<ts>snowfall/log.txt."""
    run = os.path.join(root, name)
    os.makedirs(os.path.join(run, "log", "logs"), exist_ok=True)
    if meta is not None:
        with open(os.path.join(run, "run.json"), "w") as handle:
            json.dump(meta, handle)
    if text is not None:
        directory = os.path.join(run, "log", "logs", log_dir)
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, "log.txt"), "w") as handle:
            handle.write(text)
    return run


def run_tool(*args):
    proc = subprocess.run([PY, TOOL] + list(args), capture_output=True,
                          text=True, cwd=REPO)
    return proc.returncode, proc.stdout + proc.stderr


def row_tail(out, label):
    """The three printed values of the table row whose row name is `label`."""
    for line in out.splitlines():
        stripped = line.strip()
        if stripped.startswith(label):
            return stripped[len(label):].split()
    raise AssertionError("no %r row in output:\n%s" % (label, out))


def table_row(out, label):
    """Floats from the `A  B  delta (B-A)` tail of a named table row."""
    return [float(value) for value in row_tail(out, label)]


def check_parses_a_validation_block():
    epochs, validations = compare_runs.parse_log_text(log_text())
    assert len(validations) == 2, [v.line_no for v in validations]
    first = validations[0]
    assert first.loss == 0.7 and first.jaccard == 0.3 and first.wce == 0.4
    assert first.acc == 0.9 and first.iou == 0.7
    assert first.batch_time == 0.031
    assert first.classes == [("unlabelled", 0.0), ("clean", 0.914),
                             ("noise", 0.545)], first.classes
    assert first.class_map()["noise"] == 0.545
    second = validations[1]
    assert second.loss == 0.65 and second.iou == 0.76
    assert second.class_map()["clean"] == 0.930
    print("  ok: validation blocks parsed (Loss/Jaccard/WCE/Acc/IoU + 3 classes)")


def check_end_of_epoch_running_averages():
    epochs, _validations = compare_runs.parse_log_text(log_text())
    assert sorted(epochs) == [0, 1], sorted(epochs)
    epoch0 = epochs[0]
    # 0.8000 is the value on the LAST line of epoch 0, not 2.0000 or 1.0000.
    assert epoch0.loss == 0.8 and epoch0.acc == 0.85 and epoch0.iou == 0.65
    assert epoch0.iters == ITERS and epoch0.last_iter == 19
    # A validation block follows epoch 0, so it counts as completed.
    assert epoch0.complete and epochs[1].complete
    # (Time.avg + Data.avg) * iters, from the epoch's last line.
    assert abs(epoch0.seconds - (1.000 + 0.040) * ITERS) < 1e-9, epoch0.seconds
    assert abs(epochs[1].seconds - (0.800 + 0.020) * ITERS) < 1e-9
    print("  ok: end-of-epoch averages and estimated epoch time (%.1fs / %.1fs)"
          % (epoch0.seconds, epochs[1].seconds))


def check_block_terminator_does_not_swallow_a_train_line():
    """The first batch of epoch 1 sits on the line right after the block."""
    epochs, _validations = compare_runs.parse_log_text(log_text())
    assert 1 in epochs, "epoch 1 lost: the validation scanner ate its first line"
    assert epochs[1].iters == ITERS
    text = log_text().splitlines()
    header = [i for i, line in enumerate(text) if line.startswith("Validation set:")][0]
    block, next_index = compare_runs.parse_validation(text, header, "<t>")
    # A block is 6 aggregate lines + one per class; the line after it is the
    # next epoch's first batch and must be handed back, not consumed.
    assert next_index == header + 1 + 6 + len(CLASSES), (next_index, text[next_index])
    assert compare_runs.TRAIN_RE.search(text[next_index]), \
        "parse_validation returned a line that is not the epoch line: %r" \
        % text[next_index]
    print("  ok: the line after a validation block is handed back, not eaten")


def check_partial_log_is_in_progress_not_failed():
    with tempfile.TemporaryDirectory(prefix="compare_runs_") as tmp:
        a = make_run(tmp, "baseline", log_text(two_epochs=False),
                     {"epochs": 10, "keyframes": ITERS, "use_radar": False})
        b = make_run(tmp, "radar", None, {"epochs": 10, "use_radar": True})
        code, out = run_tool(a, b)
        assert code == 0, out
        assert "trainer log: none yet" in out, out
        assert "no validation block yet in run B" in out, out
        assert "still training" in out, out
        assert "mode: radar" in out and "mode: lidar-only" in out, out
        # A is complete, so its numbers still print; B's cells are dashes.
        assert row_tail(out, "Loss") == ["0.7000", "-", "-"], out
        assert row_tail(out, "noise") == ["0.545", "-", "-"], out
        assert row_tail(out, "mean epoch time") == ["20.8s", "-", "-"], out
        print("  ok: a run with no log.txt is reported as in progress (exit 0)")


def check_partial_epoch_and_missing_validation_column():
    """Training lines but no validation block: nothing to compare yet."""
    with tempfile.TemporaryDirectory(prefix="compare_runs_") as tmp:
        a = make_run(tmp, "a", train_line(0, 0, 1.0, 0.05, 0.9, 0.8, 0.6) + "\n")
        b = make_run(tmp, "b", log_text())
        code, out = run_tool(a, b)
        assert code == 0, out
        assert "still training" in out, out
        # A logged an epoch that never reached validation, so it is not counted
        # as completed and contributes no mean epoch time.
        assert row_tail(out, "epochs logged") == ["1", "2", "+1.000"], out
        assert row_tail(out, "validation passes") == ["0", "2", "+2.000"], out
        assert row_tail(out, "mean epoch time") == ["-", "18.6s", "-"], out
        assert "0.900" in out, out          # the interrupted epoch still shows
        print("  ok: an interrupted epoch yields no mean epoch time")


def check_side_by_side_deltas():
    """Deltas are B - A, including the negative direction."""
    with tempfile.TemporaryDirectory(prefix="compare_runs_") as tmp:
        a = make_run(tmp, "a", log_text(two_epochs=False))
        b = make_run(tmp, "b", log_text())
        code, out = run_tool(a, b)
        assert code == 0, out
        loss = table_row(out, "Loss")
        assert abs(loss[0] - 0.7000) < 1e-4 and abs(loss[1] - 0.6500) < 1e-4, loss
        assert abs(loss[2] - (0.6500 - 0.7000)) < 1e-4, loss
        assert loss[2] < 0, "Loss went down, so the delta must be negative"
        iou = table_row(out, "IoU avg")
        assert abs(iou[2] - (0.760 - 0.700)) < 1e-3, iou
        acc = table_row(out, "Acc")
        assert abs(acc[2] - (0.930 - 0.900)) < 1e-3, acc
        noise = table_row(out, "noise")
        assert abs(noise[2] - (0.600 - 0.545)) < 1e-3, noise
        assert compare_runs.delta_cell(0.5, 0.4, 12, 3).strip() == "-0.100"
        assert compare_runs.delta_cell(None, 0.4, 12, 3).strip() == "-"
        assert compare_runs.delta_cell(0.5, None, 12, 3).strip() == "-"
        assert compare_runs.cell(None, 10, 3).strip() == "-"
        print("  ok: deltas are B - A on totals and per-class IoU "
              "(Loss %+.4f, IoU %+.3f)" % (loss[2], iou[2]))


def check_progression_and_mean_epoch_time_rows():
    with tempfile.TemporaryDirectory(prefix="compare_runs_") as tmp:
        a = make_run(tmp, "a", log_text())
        b = make_run(tmp, "b", log_text())
        code, out = run_tool(a, b)
        assert code == 0, out
        assert "TRAINING PROGRESSION" in out and "SUMMARY" in out, out
        assert row_tail(out, "validation passes") == ["2", "2", "+0.000"], out
        expected = ((1.000 + 0.040) * ITERS + (0.800 + 0.020) * ITERS) / 2
        got = compare_runs.mean_epoch_seconds(compare_runs.read_run(a, "A"))
        assert abs(got - expected) < 1e-6, (got, expected)
        assert "%.1fs" % expected in out, out
        assert row_tail(out, "mean epoch time") == ["18.6s", "18.6s", "+0.0s"], out
        print("  ok: progression table and mean epoch time (%.1fs)" % got)


def check_log_discovery():
    """A non-snowfall log dir is still found, and a stray dir is refused."""
    with tempfile.TemporaryDirectory(prefix="compare_runs_") as tmp:
        run = make_run(tmp, "weird", log_text(), log_dir="2026-01-01-00:00other")
        path, note = compare_runs.find_log(run)
        assert path and path.endswith("log.txt"), path
        assert note and "no *snowfall log dir" in note, note
        code, out = run_tool(run, run)
        assert code == 0, out
        assert "matched" in out, out

        bare = os.path.join(tmp, "not-a-run")
        os.makedirs(bare)
        code, out = run_tool(bare, run)
        assert code == 2, (code, out)
        assert "not a pipeline run dir" in out, out
        code, out = run_tool(os.path.join(tmp, "missing"), run)
        assert code == 2, (code, out)
        assert "no such directory" in out, out
        print("  ok: log discovery falls back to log/logs/* and rejects junk dirs")


def check_malformed_validation_block_is_an_error():
    with tempfile.TemporaryDirectory(prefix="compare_runs_") as tmp:
        bad = ("Epoch: [0][0/5] | Time 1.000 (1.000) | Data 0.100 (0.100) | "
               "Loss 1.0000 (1.0000) | acc 0.500 (0.500) | IoU 0.300 (0.300)\n"
               "Validation set:\n"
               "this is not a metric line\n")
        run = make_run(tmp, "bad", bad)
        good = make_run(tmp, "good", log_text())
        code, out = run_tool(run, good)
        assert code == 1, (code, out)
        assert "no metric lines" in out, out
        assert "log.txt:2" in out, out
        assert "this is not a metric line" in out, out
        try:
            compare_runs.parse_log_text(bad, source="x.log")
        except compare_runs.LogFormatError as exc:
            assert "x.log:2" in str(exc), str(exc)
        else:
            raise AssertionError("an empty validation block was accepted")
        print("  ok: an empty validation block is refused with file:line")


def check_run_metadata_is_reported():
    with tempfile.TemporaryDirectory(prefix="compare_runs_") as tmp:
        a = make_run(tmp, "a", log_text(), {"dataset_root": "/mnt/nuScenes",
                                            "epochs": 10, "keyframes": 34149,
                                            "n_scenes": 850, "version": "v1.0-trainval"})
        b = make_run(tmp, "b", log_text(), {"epochs": "not-a-number"})
        with open(os.path.join(b, "run.json"), "w") as handle:
            handle.write("{ this is not json")
        code, out = run_tool(a, b)
        assert code == 0, out
        assert "dataset_root=/mnt/nuScenes" in out, out
        assert "keyframes=34149" in out, out
        assert "run.json unreadable" in out, out
        print("  ok: run.json metadata is echoed and a broken run.json is noted")


def main():
    print("run comparison (tools/compare_runs.py)")
    if not os.path.isfile(TOOL):
        print("    SKIP: tools/compare_runs.py not found")
        return
    check_parses_a_validation_block()
    check_end_of_epoch_running_averages()
    check_block_terminator_does_not_swallow_a_train_line()
    check_partial_log_is_in_progress_not_failed()
    check_partial_epoch_and_missing_validation_column()
    check_side_by_side_deltas()
    check_progression_and_mean_epoch_time_rows()
    check_log_discovery()
    check_malformed_validation_block_is_an_error()
    check_run_metadata_is_reported()
    print("\nCOMPARE RUNS OK")


if __name__ == "__main__":
    main()
