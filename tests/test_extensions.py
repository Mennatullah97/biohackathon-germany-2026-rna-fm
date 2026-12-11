"""Checks for split diagnostics, geometry comparisons and family isolation."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings

import numpy as np
import pandas as pd

from diagnostics.archive import family_partition
from diagnostics.common import process_peak_memory
from diagnostics.compare import paired_results, read_runs
from diagnostics.maps import select_head
from diagnostics.leakage_ids import alignment_matches, map_hits
from diagnostics.splits import compare_distributions
from diagnostics.stability import geometry
from diagnostics.visualize import project
from shared.probe import probe
from shared.split_hash import split_hash
from tests.test_diagnostics import bundle


class ExtensionTests(unittest.TestCase):
    def test_identical_distributions_have_zero_distance(self):
        t = pd.DataFrame({"gc": [.2, .4, .6]*2, "split": ["train"]*3+["test"]*3})
        summary, differences = compare_distributions(t)
        self.assertEqual(len(summary), 2)
        self.assertEqual(differences.ks_statistic.iloc[0], 0)
        self.assertEqual(differences.wasserstein.iloc[0], 0)

    def test_shifted_distributions_are_detected(self):
        t = pd.DataFrame({"value": [0., 1., 2., 10., 11., 12.], "split": ["train"]*3+["test"]*3})
        _, d = compare_distributions(t)
        self.assertEqual(d.mean_second_minus_first.iloc[0], 10.)
        self.assertEqual(d.ks_statistic.iloc[0], 1.)
        self.assertEqual(d.wasserstein.iloc[0], 10.)

    def test_layout_seed_does_not_change_sample_or_pca(self):
        a, _ = project(bundle(), 30, seed=0, with_umap=False)
        b, _ = project(bundle(), 30, seed=4, with_umap=False)
        pd.testing.assert_frame_equal(a, b)

    def test_geometry_is_rotation_invariant(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(30, 2))
        a = pd.DataFrame({"id": [str(i) for i in range(30)], "split": "test",
                          "umap_1": x[:, 0], "umap_2": x[:, 1]})
        b = a.copy()
        b["umap_1"], b["umap_2"] = -x[:, 1]+30, x[:, 0]-20
        result = geometry(a, b, "umap", k=4)
        self.assertAlmostEqual(result["mean_neighbour_overlap_fraction"], 1.)
        self.assertAlmostEqual(result["sampled_distance_spearman"], 1.)
        with self.assertRaises(ValueError):
            geometry(a, b.iloc[:-1], "umap")

    def test_families_never_cross_partition(self):
        families = np.repeat(["a", "b", "c", "d"], 10)
        split = family_partition(families, "a")
        sets = {s: set(families[i]) for s, i in split.items()}
        self.assertEqual(sets["test"], {"a"})
        self.assertFalse(sets["train"] & sets["val"])
        self.assertFalse(sets["train"] & sets["test"])

    def test_head_selection_uses_only_validation_files(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            np.savez(folder/"index.npz", id=np.array(["a", "b"]), length=np.array([6, 6]),
                     offset=np.array([0, 36, 72]), attn_layer=np.array(["layer"]))
            matrix = np.zeros((2, 6, 6, 1, 2), dtype=np.float32)
            matrix[:, 0, 5, 0, 0] = matrix[:, 5, 0, 0, 0] = 1
            matrix[:, 0, 4, 0, 1] = matrix[:, 4, 0, 0, 1] = 1
            np.save(folder/"attention.npy", matrix.reshape(72, 1, 2))
            table = pd.DataFrame({"id": ["a", "b"], "sequence": ["ACGTAC"]*2})
            gold = {s: (np.array([[0, 5]]), np.ones(6, dtype=bool)) for s in ("a", "b")}
            layer, unit, result = select_head(folder, table, gold, "attention", None, None, 4)
            self.assertEqual((layer, unit), ("layer", 0))
            self.assertEqual(result.chosen.sum(), 1)

    @patch("shared.probe.RESAMPLES", 20)
    def test_paired_model_comparison_checks_ids_and_targets(self):
        with tempfile.TemporaryDirectory() as work:
            first, second = Path(work)/"a", Path(work)/"b"
            first.mkdir(); second.mkdir()
            a = pd.DataFrame({"id": [str(i) for i in range(10)], "label": np.arange(10),
                              "embedding": np.arange(10)})
            b = a.assign(embedding=-np.arange(10))
            for folder, t in ((first, a), (second, b)):
                t.to_csv(folder/"predictions.tsv", sep="\t", index=False)
            record = {"diagnostic": "residual", "model": "rnafm", "variant": "x",
                      "settings": {"task": "Regression"}, "provenance": {}}
            result = paired_results([(first, record), (second, record)], "spearman")
            self.assertAlmostEqual(result.difference_first_minus_second.iloc[0], 2.)
            b = b.iloc[::-1]
            b.to_csv(second/"predictions.tsv", sep="\t", index=False)
            with self.assertRaises(ValueError):
                paired_results([(first, record), (second, record)], "spearman")

    def test_compare_refuses_different_test_splits(self):
        with tempfile.TemporaryDirectory() as work:
            folders = []
            for name in ("a", "b"):
                folder = Path(work)/name; folder.mkdir(); folders.append(folder)
                (folder/"run.json").write_text(json.dumps({"collection": "x", "dataset": "y",
                                                           "model": "m", "variant": "v"}))
                pd.DataFrame({"split_hash": [name]}).to_csv(folder/"results.tsv", sep="\t", index=False)
            with self.assertRaises(ValueError):
                read_runs(folders)

    @patch("shared.probe.RESAMPLES", 10)
    def test_selected_fit_convergence_is_recorded(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(80, 3))
        y = np.tile([0, 1], 40)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = probe("binary", (x[:40], y[:40]), (x[40:60], y[40:60]),
                           (x[60:], y[60:]), max_iter=1)
        self.assertFalse(result["selected_fit_converged"])
        self.assertEqual(result["max_iter"], 1)

    def test_os_memory_measurement(self):
        value = process_peak_memory()
        self.assertTrue(value is None or value > 0)

    def test_alignment_mapping_requires_both_hashes_and_sequences(self):
        train = pd.DataFrame({"id": ["train0"], "sequence": ["ACGTAC"]})
        test = pd.DataFrame({"id": ["test0"], "sequence": ["ACGTAC"]})
        manifest = {"split_hashes": {"train": split_hash(train, "sequence"),
                                     "test": split_hash(test, "sequence")}}
        hits = pd.DataFrame([{"query": "seq_0_test", "target": "seq_0_train", "qcov": 1.,
                              "tcov": 1., "pident": 100., "qstart": 1, "qend": 6,
                              "tstart": 1, "tend": 6, "qaln": "ACGUAC", "taln": "ACGUAC"}])
        _, flagged, _ = map_hits(hits, train, test, "sequence", manifest, 90., "query")
        self.assertEqual(flagged.id.tolist(), ["test0"])
        with self.assertRaises(ValueError):
            map_hits(hits, train, test, "sequence", {"split_hashes": {}}, 90., "query")
        wrong = hits.copy(); wrong.loc[0, "taln"] = "CCCCCC"
        with self.assertRaises(ValueError):
            map_hits(wrong, train, test, "sequence", manifest, 90., "query")
        with self.assertRaises(ValueError):
            map_hits(hits, train, test, "sequence", manifest, 90., "target")

    def test_zero_hit_mapping_is_explicit(self):
        table = pd.DataFrame({"id": ["x"], "sequence": ["ACGT"]})
        manifest = {"split_hashes": {s: split_hash(table, "sequence") for s in ("train", "test")}}
        hits = pd.DataFrame(columns=["query", "target", "qcov", "tcov", "pident", "qstart", "qend",
                                     "tstart", "tend", "qaln", "taln"])
        _, flagged, _ = map_hits(hits, table, table, "sequence", manifest, 90, "query")
        self.assertTrue(flagged.empty)
        self.assertEqual(list(flagged), ["id", "split_hash"])
        self.assertTrue(alignment_matches("AAGC", "GCUU", 4, 1))


if __name__ == "__main__":
    unittest.main()
