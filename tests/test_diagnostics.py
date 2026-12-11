"""Focused correctness checks; run: python -m unittest discover -s tests -v."""

from argparse import Namespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from diagnostics.common import labelled, read_layer, representation_variant, save
from diagnostics.decodability import evaluate as decodability
from diagnostics.features import properties
from diagnostics.groups import group_scores, holdout
from diagnostics.residual import evaluate, rows_for
from diagnostics.visualize import project
from diagnostics.debiasing import independent_gap
from diagnostics.leakage import leakage_cost
from diagnostics.maps import contact_counts, correct_map, f1
from diagnostics.structure import sequence_interval, window_features
from shared.probe import resamples


def bundle():
    rng = np.random.default_rng(42)
    tables, vectors = {}, {}
    for split, n in (("train", 100), ("val", 40), ("test", 40)):
        x = rng.normal(size=(n, 4))
        y = x[:, 0] + rng.normal(scale=.02, size=n)
        tables[split] = pd.DataFrame({"id": [f"{split}:{i}" for i in range(n)],
                                     "sequence": ["ACGT" * (i % 7 + 1) for i in range(n)],
                                     "label": y, "library": [str(i % 4) for i in range(n)]})
        vectors[split] = x
    return {"tables": tables, "vectors": vectors,
            "info": {"seq_col": ["sequence"], "label_col": "label", "task_type": "Regression"},
            "provenance": {"source": "test"}}


def args(**kwargs):
    return Namespace(model="test", variant="default", collection="test", dataset="test",
                     demo_root=None, **kwargs)


class DiagnosticsTests(unittest.TestCase):
    def test_properties_treat_u_as_t_and_skip_ambiguous_bases(self):
        table = pd.DataFrame({"sequence": ["AUGCN", "atgcn", "AAAA"]})
        p = properties(table, "sequence")
        np.testing.assert_array_equal(p.iloc[0], p.iloc[1])
        self.assertEqual(p.gc.iloc[0], .5)
        self.assertEqual(p.gc.iloc[2], 0)
        self.assertAlmostEqual(p.length.iloc[0], np.log10(5))
        two = properties(table.assign(other=["GG", "CC", "AT"]), ["sequence", "other"])
        self.assertEqual(list(two.columns), ["sequence:gc", "sequence:length", "other:gc", "other:length"])
        with self.assertRaises(ValueError):
            properties(pd.DataFrame({"sequence": ["NNN"]}), "sequence")

    def test_layer_reader_streams_correct_layer(self):
        with tempfile.TemporaryDirectory() as work:
            p = Path(work) / "embedding.npz"
            x = np.arange(120, dtype=np.float16).reshape(10, 3, 4)
            np.savez_compressed(p, id=np.array([str(i) for i in range(10)]),
                                layer=np.array(["a", "b", "c"]), embedding=x)
            ids, selected = read_layer(p, "b")
            np.testing.assert_array_equal(selected, x[:, 1])
            self.assertEqual(selected.dtype, np.float32)
            self.assertEqual(ids.tolist(), [str(i) for i in range(10)])
            with self.assertRaises(ValueError):
                read_layer(p, "unknown")

    def test_missing_labels_share_one_mask(self):
        b = bundle()
        b["tables"]["test"].loc[0, "label"] = np.nan
        selected = labelled(b)
        self.assertEqual(len(selected["tables"]["test"]), 39)
        np.testing.assert_array_equal(selected["vectors"]["test"], b["vectors"]["test"][1:])

    @patch("shared.probe.RESAMPLES", 20)
    def test_residual_detects_extra_signal_and_uses_same_rows(self):
        b, results, names = evaluate(bundle())
        self.assertGreater(results["embedding"]["scores"]["r2"][0], .9)
        self.assertEqual(len(names), 21)
        for result in results.values():
            np.testing.assert_array_equal(result["target"], results["embedding"]["target"])
        rows = rows_for(args(), b, results)
        gains = [r for r in rows if r["quantity"] == "gain_joint" and r["metric"] == "r2"]
        self.assertGreater(gains[0]["value"], .5)

    @patch("shared.probe.RESAMPLES", 10)
    def test_constant_property_skipped(self):
        b = bundle()
        rows, skipped = decodability(args(), b)
        self.assertIn("gc", skipped)
        self.assertTrue(any(r["target"] == "length" for r in rows))

    @patch("shared.probe.RESAMPLES", 10)
    def test_small_groups_explicitly_skipped(self):
        b, results, _ = evaluate(bundle())
        scores = group_scores(b, results, "library", min_size=20)
        self.assertTrue((scores.status == "too_few_rows").all())

    def test_holdout_disjoins_groups(self):
        b = bundle()
        for split, table in b["tables"].items():
            table["source_split"] = split
            table["sequence"] = [f"ACG{split}{i}" for i in range(len(table))]
        h = holdout(b, "library", "0")
        groups = {s: set(t.library) for s, t in h["tables"].items()}
        self.assertEqual(groups["test"], {"0"})
        self.assertFalse(groups["train"] & groups["val"])
        self.assertFalse(groups["test"] & groups["train"])
        self.assertIn("source_id", h["tables"]["test"])

    def test_projection_is_repeatable_and_keeps_identity(self):
        b = bundle()
        a, _ = project(b, 30, with_umap=False)
        c, _ = project(b, 30, with_umap=False)
        pd.testing.assert_frame_equal(a, c)
        self.assertEqual(len(a), 30)
        self.assertIn("id", a)
        self.assertIn("split", a)
        # A change in test values cannot change training-fitted PCA coordinates for train rows.
        b["vectors"]["test"] = b["vectors"]["test"] + 1000
        changed, _ = project(b, 180, with_umap=False)
        original, _ = project(bundle(), 180, with_umap=False)
        np.testing.assert_allclose(changed.loc[changed.split == "train", ["pca_1", "pca_2"]],
                                   original.loc[original.split == "train", ["pca_1", "pca_2"]])

    def test_refuse_to_replace_input_folder(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            (folder / "precious.txt").write_text("input")
            with self.assertRaises(ValueError):
                save(args(out=folder), bundle(), "residual", [])
            self.assertTrue((folder / "precious.txt").exists())

    def test_invalid_bootstrap_target_fails_instead_of_hanging(self):
        with self.assertRaises(ValueError):
            next(resamples("continuous", np.ones(5)))

    def test_teaching_variants_distinguish_controls(self):
        a = args(checkpoint="trained", layer="body_12")
        a.demo_root = Path("demo")
        trained = representation_variant(a)
        a.checkpoint = "random-seed0"
        self.assertNotEqual(trained, representation_variant(a))

    def test_map_correction_and_contact_counts(self):
        matrix = np.array([[1., 2.], [3., 4.]])
        corrected = correct_map(matrix)
        np.testing.assert_allclose(corrected, corrected.T)
        counts = contact_counts(np.array([True, False, True]), np.array([.9, .8, .1]), .5)
        np.testing.assert_array_equal(counts, [1, 1, 1])
        self.assertEqual(f1(counts), .5)

    def test_local_window_preserves_sequence_boundaries(self):
        features = window_features("AU", radius=1)
        self.assertEqual(features.shape, (2, 18))
        np.testing.assert_array_equal(features.sum(axis=1), [3, 3])
        np.testing.assert_array_equal(features, window_features("AT", radius=1))

    def test_whole_rna_intervals(self):
        y = np.array([0, 1, 0, 1])
        p = np.array([[.9, .1], [.1, .9], [.8, .2], [.2, .8]])
        value, lo, hi = sequence_interval(y, p, np.array(["a", "a", "b", "b"]), "auroc", samples=20)
        self.assertEqual((value, lo, hi), (1., 1., 1.))

    @patch("shared.probe.RESAMPLES", 200)
    def test_leakage_subset_is_scored_without_refitting(self):
        b, results, _ = evaluate(bundle())
        keep = np.arange(40) % 2 == 0
        clean, cost, n = leakage_cost(results["embedding"], keep, "r2")
        self.assertGreater(n, 100)
        self.assertGreater(clean[0], .9)
        self.assertLess(abs(cost[0]), .02)

    @patch("shared.probe.RESAMPLES", 20)
    def test_independent_gap_has_correct_point_estimate(self):
        _, results, _ = evaluate(bundle())
        value, _, _ = independent_gap(results["embedding"], results["qc_features"], "r2")
        self.assertAlmostEqual(value, results["embedding"]["scores"]["r2"][0] -
                               results["qc_features"]["scores"]["r2"][0])


if __name__ == "__main__":
    unittest.main()
