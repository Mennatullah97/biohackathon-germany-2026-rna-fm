"""Checks for the follow-up fixes after PR #94: separate result folders for run
options, the dataset's own test split_hash, held-out group splits, compare's
default metric, the report's repeated rows and the QC-feature baseline alone."""

from argparse import Namespace
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from diagnostics.common import identity, labelled, resolve_run, run_folder_name, save
from diagnostics.compare import prediction_column, read_runs
from diagnostics.groups import holdout
from shared.probe import COLUMNS
from shared.report import join_results, run_results
from shared.split_hash import split_hash
from tests.test_diagnostics import bundle


def native_args(**kwargs):
    base = dict(model="m", variant="default", collection="c", dataset="d", demo_root=None,
                out=None, max_rows=None, max_iter=1000)
    return Namespace(**{**base, **kwargs})


def unique_sequences(b):
    for split, table in b["tables"].items():
        table["sequence"] = [f"ACG{split}{i}" for i in range(len(table))]
    return b


def classification(b, classes=2):
    for table in b["tables"].values():
        table["label"] = np.arange(len(table)) % classes
    b["info"] = {**b["info"], "task_type": "Binary classification" if classes == 2
                 else "Multi-class classification"}
    return b


class RunFolderTests(unittest.TestCase):
    def test_plain_runs_keep_the_dataset_folder(self):
        self.assertEqual(run_folder_name(native_args()), "d")

    def test_options_give_distinct_folders(self):
        a = run_folder_name(native_args(group="exon", held_out="x1"))
        b = run_folder_name(native_args(group="exon", held_out="x2"))
        self.assertEqual(a, "d+group=exon,held_out=x1")
        self.assertNotEqual(a, b)
        self.assertEqual(run_folder_name(native_args(categorical_property=["library"])),
                         "d+categorical_property=library")

    def test_unsafe_or_long_options_become_a_hash(self):
        name = run_folder_name(native_args(leaked_ids="/some/where/leaked.tsv"))
        self.assertRegex(name, r"^d\+[0-9a-f]{12}$")


class SplitHashTests(unittest.TestCase):
    def test_hash_is_the_datasets_before_labels_are_dropped(self):
        b = bundle()
        b["tables"]["test"].loc[0, "label"] = np.nan
        full = split_hash(b["tables"]["test"], ["sequence"])
        b["provenance"] = {"original_split_hashes": {"test": full}, "sampled": False}
        columns = identity(native_args(), labelled(b), "residual")
        self.assertEqual(columns["split_hash"], full)

    def test_sampled_runs_keep_the_hash_of_their_sample(self):
        b = bundle()
        b["provenance"] = {"original_split_hashes": {"test": "full"}, "sampled": True}
        columns = identity(native_args(), b, "residual")
        self.assertEqual(columns["split_hash"], split_hash(b["tables"]["test"], ["sequence"]))


class HoldoutTests(unittest.TestCase):
    def test_repeats_within_one_group_are_allowed(self):
        b = unique_sequences(bundle())
        test = b["tables"]["test"]
        test.loc[1, "sequence"] = test.loc[0, "sequence"]
        test.loc[1, "library"] = test.loc[0, "library"]
        h = holdout(b, "library", "0")
        self.assertEqual(set(h["tables"]["test"].library), {"0"})

    def test_a_sequence_in_two_groups_is_refused(self):
        b = unique_sequences(bundle())
        test = b["tables"]["test"]
        test.loc[1, "sequence"] = test.loc[0, "sequence"]
        test.loc[0, "library"], test.loc[1, "library"] = "0", "1"
        with self.assertRaisesRegex(ValueError, "more than one library group"):
            holdout(b, "library", "0")

    def test_validation_groups_hold_every_class(self):
        # Ten libraries of five rows, libraries 0-2 class 0, the rest class 1.
        # With library 0 held out, the first draw (seed 0) puts libraries 3 and 8
        # into validation: class 1 only. The split must draw again.
        rows = pd.DataFrame({"id": [str(i) for i in range(50)],
                             "sequence": [f"ACG{i}" for i in range(50)],
                             "library": [str(i // 5) for i in range(50)],
                             "label": [int(i // 5 >= 3) for i in range(50)]})
        b = {"tables": {"train": rows.iloc[:30], "test": rows.iloc[30:]},
             "vectors": {"train": np.zeros((30, 2)), "test": np.zeros((20, 2))},
             "info": {"seq_col": ["sequence"], "label_col": "label",
                      "task_type": "Binary classification"}, "provenance": {}}
        h = holdout(b, "library", "0")
        for split in ("train", "val"):
            self.assertEqual(set(h["tables"][split].label), {0, 1}, split)
        self.assertEqual(set(h["tables"]["test"].library), {"0"})

    def test_impossible_class_coverage_is_refused(self):
        b = classification(unique_sequences(bundle()))
        for table in b["tables"].values():
            table["library"] = [str(i % 4) for i in range(len(table))]
            table["label"] = [int(i % 4 == 0) for i in range(len(table))]
        # Library 0 is the only class-1 library, so train and validation can't
        # both hold class 1.
        with self.assertRaisesRegex(ValueError, "every class on both sides"):
            holdout(b, "library", "2")

    def test_single_row_group_message(self):
        b = unique_sequences(bundle())
        b["tables"]["test"].loc[0, "library"] = "lonely"
        with self.assertRaisesRegex(ValueError, "at least two rows"):
            holdout(b, "library", "lonely")


class ReportTests(unittest.TestCase):
    def test_repeated_rows_are_written_once(self):
        row = dict(zip(COLUMNS, ["residual", "c", "d", "h", "qc_features", "default", "label",
                                 "score", "auroc", "0.8", "0.7", "0.9", "1.0", "10", "5"]))
        with tempfile.TemporaryDirectory() as work:
            paths = []
            for name, model in (("a", "m1"), ("b", "m2")):
                path = Path(work) / f"{name}.tsv"
                own = {**row, "model": model}
                with open(path, "w", newline="") as handle:
                    writer = csv.DictWriter(handle, COLUMNS, delimiter="\t")
                    writer.writeheader()
                    writer.writerows([row, own])
                paths.append(path)
            out = Path(work) / "report.tsv"
            self.assertEqual(join_results(paths, out), 1)
            self.assertEqual(len(pd.read_csv(out, sep="\t")), 3)


class CompareTests(unittest.TestCase):
    def write_run(self, folder, run, rows):
        folder.mkdir(parents=True)
        (folder / "run.json").write_text(json.dumps(run))
        pd.DataFrame(rows, columns=COLUMNS).to_csv(folder / "results.tsv", sep="\t", index=False)

    def test_debiasing_runs_with_two_datasets_are_accepted(self):
        run = {"diagnostic": "debiasing", "model": "m", "variant": "v", "collection": "c",
               "dataset": "orig"}
        rows = [["debiasing", "c", dataset, h, "m", "v", "label", "score", "auroc", .8, .7, .9,
                 1, 10, 5] for dataset, h in (("orig", "h1"), ("clean", "h2"))]
        with tempfile.TemporaryDirectory() as work:
            self.write_run(Path(work) / "run", run, rows)
            frame, _ = read_runs([Path(work) / "run"])
            self.assertEqual(len(frame), 2)

    def test_baseline_alone_predictions_are_read(self):
        model = pd.DataFrame(columns=["id", "label", "embedding", "qc_features", "joint"])
        alone = pd.DataFrame(columns=["id", "label", "qc_features:class_0", "qc_features:class_1"])
        self.assertEqual(prediction_column(model), "embedding")
        self.assertEqual(prediction_column(alone), "qc_features")

    def test_different_test_splits_of_one_dataset_are_refused(self):
        run = {"diagnostic": "residual", "model": "m", "variant": "v", "collection": "c",
               "dataset": "d"}
        with tempfile.TemporaryDirectory() as work:
            for name, h in (("a", "h1"), ("b", "h2")):
                self.write_run(Path(work) / name, {**run, "model": name},
                               [["residual", "c", "d", h, name, "v", "label", "score", "auroc",
                                 .8, .7, .9, 1, 10, 5]])
            with self.assertRaisesRegex(ValueError, "hashes differ"):
                read_runs([Path(work) / "a", Path(work) / "b"])


class RunHistoryTests(unittest.TestCase):
    """No run replaces an earlier one; readers take the newest by default."""

    def run_twice(self, out):
        b = bundle()
        b["provenance"] = {}
        for value in ("first", "second"):
            save(native_args(out=out), b, "residual", [], extra={"marker": value})
        return sorted(p for p in out.iterdir() if p.is_dir() and not p.is_symlink())

    def test_a_second_run_keeps_the_first(self):
        with tempfile.TemporaryDirectory() as work:
            runs = self.run_twice(Path(work) / "exp")
            self.assertEqual(len(runs), 2)
            markers = [json.loads((r / "run.json").read_text())["marker"] for r in runs]
            self.assertEqual(markers, ["first", "second"])

    def test_readers_take_the_newest_run_or_the_one_named(self):
        with tempfile.TemporaryDirectory() as work:
            exp = Path(work) / "exp"
            first, second = self.run_twice(exp)
            self.assertEqual(resolve_run(exp), second)
            self.assertEqual(resolve_run(first), first)
            self.assertEqual(resolve_run(exp / "run.json"), second / "run.json")

    def test_latest_points_at_the_newest_run(self):
        with tempfile.TemporaryDirectory() as work:
            exp = Path(work) / "exp"
            second = self.run_twice(exp)[-1]
            latest = exp / "latest"
            if latest.is_symlink():  # not where symbolic links aren't allowed
                self.assertEqual(latest.resolve(), second.resolve())
                self.assertEqual(resolve_run(latest), latest)
            self.assertEqual(resolve_run(exp), second)

    def test_a_folder_from_before_run_folders_still_reads(self):
        with tempfile.TemporaryDirectory() as work:
            exp = Path(work) / "exp"
            exp.mkdir()
            (exp / "run.json").write_text(json.dumps({"diagnostic": "residual"}))
            self.assertEqual(resolve_run(exp), exp)
            new = self.run_twice(exp)[-1]
            self.assertEqual(resolve_run(exp), new)
            self.assertTrue((exp / "run.json").is_file())

    def test_report_takes_the_newest_run_unless_all_runs(self):
        with tempfile.TemporaryDirectory() as work:
            results = Path(work) / "results"
            exp = results / "residual" / "m" / "default" / "c" / "d"
            first, second = self.run_twice(exp)
            self.assertEqual(run_results(results), [second / "results.tsv"])
            self.assertEqual(run_results(results, all_runs=True),
                             [first / "results.tsv", second / "results.tsv"])


if __name__ == "__main__":
    unittest.main()
