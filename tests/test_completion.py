"""Checks for paired group gains, validation-only sensitivity and native NT reads."""

import json
import hashlib
from argparse import Namespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd

from diagnostics.group_gains import paired_group_gains
from diagnostics.structure_compare import map_difference, nucleotide_difference
from diagnostics.inventory import array_headers
from diagnostics.common import _demo, load
from diagnostics.structure import gold_records
from diagnostics import structure
from diagnostics.tuning import validation_curves
from shared import cache
from shared.probe import ALPHAS
from shared.split_hash import split_hash
from tests.test_diagnostics import bundle


class CompletionTests(unittest.TestCase):
    def test_structural_command_records_solver_warnings(self):
        args = Namespace(model='rnafm', max_iter=10, collection='wang2026', dataset='pdb_ss')
        split = {'groups': np.array(['a', 'b']), 'position': np.array([0, 0]),
                 'y': np.array([0, 1]), 'x': np.ones((2, 2)), 'local': np.ones((2, 2))}
        rows = pd.DataFrame({'id': ['a', 'b'], 'sequence': ['AC', 'GU']})
        b = {'tables': {'test': rows}, 'provenance': {}}
        estimator = SimpleNamespace(named_steps={'logisticregression': SimpleNamespace(n_iter_=np.array([10]))},
                                    predict_proba=lambda x: np.array([[.8, .2], [.2, .8]]))
        def fit(*args):
            warnings.warn('solver needs review', RuntimeWarning)
            return estimator, 1.
        with patch.object(structure, 'arguments') as parser, patch.object(structure, 'load_structure',
                return_value=({'vl1': split, 'ts': split}, b)), patch.object(structure, 'select_probe', side_effect=fit), \
                patch.object(structure, 'sequence_interval', return_value=(.8, .7, .9)), \
                patch.object(structure, 'save'), patch.object(structure, 'representation_variant', return_value='test'), \
                warnings.catch_warnings():
            warnings.simplefilter('ignore')
            parser.return_value.parse_args.return_value = args
            structure.main()
        self.assertIn('RuntimeWarning: solver needs review', b['provenance']['probe_warnings']['rnafm'])
        self.assertFalse(b['provenance']['probe_fit_status']['rnafm']['selected_fit_converged'])

    @patch("shared.probe.RESAMPLES", 20)
    def test_group_gain_uses_paired_rows(self):
        y = np.arange(20, dtype=float)
        t = pd.DataFrame({"id": [str(i) for i in range(20)], "label": y,
                          "embedding": y, "qc_features": -y, "joint": y, "library": "a"})
        rows = paired_group_gains(t, "library", "continuous")
        selected = rows[(rows.metric == "spearman") & (rows.quantity == "gain")].iloc[0]
        self.assertAlmostEqual(selected.value, 2.)
        self.assertAlmostEqual(selected.ci_low, 2.)
        t.loc[1, "id"] = t.loc[0, "id"]
        with self.assertRaises(ValueError):
            paired_group_gains(t, "library", "continuous")

    def test_validation_curve_does_not_read_test_values_or_change_grid(self):
        b = bundle()
        b["tables"]["test"]["label"] = "not a numeric target"
        b["vectors"]["test"][:] = np.nan
        original = ALPHAS.copy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = validation_curves(b, [1., 10.])
        self.assertEqual(len(result), 6)
        self.assertEqual(result.chosen_on_validation.sum(), 3)
        np.testing.assert_array_equal(ALPHAS, original)
        with self.assertRaises(ValueError):
            validation_curves(b, [0.])

    def test_validation_loader_succeeds_without_test_files(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            (root/"config.toml").write_text('[data]\nsubsets="subsets"\ninputs="inputs"\ncovariates="covariates"\n'
                                          '[precomputed_results]\nprecomputed="precomputed"\n')
            index = []
            for split in ("train", "val"):
                ids = [f"{split}{i}" for i in range(4)]
                rows = pd.DataFrame({"id": ids, "sequence": ["ACG", "ACGC", "ACGT", "AAAA"]})
                for base in ("inputs", "covariates", "subsets"):
                    folder = root/base/"test/demo/v1"; folder.mkdir(parents=True, exist_ok=True)
                rows.to_csv(root/"inputs/test/demo/v1"/f"{split}.tsv.gz", sep="\t", index=False)
                pd.DataFrame({"id": ids, "label": [0., 1., 2., 3.]}).to_csv(
                    root/"covariates/test/demo/v1"/f"{split}.tsv.gz", sep="\t", index=False)
                file = root/"subsets/test/demo/v1"/f"{split}.ids.txt"
                file.write_bytes(("\n".join(ids)+"\n").encode())
                digest = hashlib.sha256(file.read_bytes()).hexdigest()
                index.append({"collection": "test", "dataset": "demo", "major_version": "v1",
                              "split": split, "seq_col": "sequence", "sha256": digest})
                folder = root/"precomputed/rnafm/checkpoint/test/demo/v1"/split/"sequence"
                folder.mkdir(parents=True)
                (folder/"run.json").write_text(json.dumps({"model": "rnafm", "collection": "test",
                                                         "dataset": "demo", "split": split,
                                                         "subset_sha256": digest}))
                np.savez(folder/"embeddings.npz", id=np.array(ids), layer=np.array(["body_12"]),
                         embedding=np.ones((4, 1, 2), dtype=np.float16))
            pd.DataFrame(index).to_csv(root/"subsets/index.tsv", sep="\t", index=False)
            args = Namespace(model="rnafm", checkpoint="checkpoint", collection="test", dataset="demo",
                             layer="body_12", task="Regression", variant="default", demo_root=root,
                             out=root/"out", max_rows=None, max_iter=1000)
            result = load(args, splits=("train", "val"), require_test=False)
            self.assertEqual(set(result["tables"]), {"train", "val"})

    def test_orthrus_alias_rejects_documented_suspect_layer(self):
        args = Namespace(model="orthrus_4track", checkpoint="orthrus-4-track@1326c689", layer="body_3", task="Regression")
        with self.assertRaisesRegex(ValueError, "suspect Orthrus"):
            _demo(args)

    def test_structural_pairing_uses_positions_and_rnas(self):
        first = pd.DataFrame({"id": ["a", "a", "b", "b"], "position": [0, 1, 0, 1],
                              "paired": [0, 1, 0, 1], "rnafm": [.1, .9, .2, .8]})
        second = first.assign(rnafm=[.9, .1, .8, .2])
        value, lo, hi = nucleotide_difference(first, second, "rnafm", "rnafm", "auroc", samples=20)
        self.assertEqual((value, lo, hi), (1., 1., 1.))
        second.loc[0, "position"] = 5
        with self.assertRaises(ValueError):
            nucleotide_difference(first, second, "rnafm", "rnafm", "auroc", samples=20)

    def test_map_pairing_aggregates_whole_rnas(self):
        first = pd.DataFrame({"id": ["a", "b"], "candidate_pairs": [5, 5], "positive_pairs": [2, 2],
                              "tp": [2, 2], "fp": [0, 0], "fn": [0, 0], "auprc": [1., 1.]})
        second = first.assign(tp=0, fp=2, fn=2, auprc=.2)
        self.assertEqual(map_difference(first, second, "f1_micro", samples=20), (1., 1., 1.))
        second.loc[0, "candidate_pairs"] = 6
        with self.assertRaises(ValueError):
            map_difference(first, second, "f1_micro", samples=20)

    def test_inventory_reads_headers_without_float_conversion(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)/"embedding.npz"
            np.savez_compressed(path, id=np.array(["a"]), embedding=np.ones((1, 2, 4), dtype=np.float16))
            result = array_headers(path)
            self.assertEqual(result["embedding"], {"shape": [1, 2, 4], "dtype": "float16"})

    def test_gold_reader_rejects_malformed_offsets(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)/"gold.npz"
            np.savez(path, id=np.array(["a"]), pairs=np.array([[0, 1]]), pair_offset=np.array([0, 5]),
                     nt_offset=np.array([0, 2]), resolved=np.array([True, True]))
            with self.assertRaises(ValueError):
                gold_records(path)

    def native_fixture(self, directory, **changes):
        rows = pd.DataFrame({"id": ["a", "b"], "sequence": ["ACG", "UU"]})
        data = {"id": np.array(["a", "b"]), "embedding": np.ones((5, 4), dtype=np.float16),
                "offset": np.array([0, 3, 5], dtype=np.int64)}
        data.update(changes)
        np.savez(directory/"embeddings.npz", **data)
        (directory/"run.json").write_text(json.dumps({"split_hash": split_hash(rows, ["sequence"]),
                                                       "adapter_hash": "fixture"}))
        return rows

    def native_read(self, directory, rows, **kwargs):
        with patch.object(cache, "get_dataset_info", return_value={"seq_col": ["sequence"], "major_version": "v1"}), \
             patch.object(cache, "load_dataset", return_value=rows), \
             patch.object(cache, "adapter_hash", return_value="fixture"), \
             patch.object(cache, "resolve_layer", return_value=12), \
             patch.object(cache, "entry_path", return_value=directory):
            return cache.load_nucleotide_embeddings("m", "v", "c", "d", "train", **kwargs)

    def test_native_nt_preserves_dtype_and_offsets(self):
        with tempfile.TemporaryDirectory() as work:
            directory = Path(work)
            rows = self.native_fixture(directory)
            actual_rows, x, offsets = self.native_read(directory, rows)
            pd.testing.assert_frame_equal(actual_rows, rows)
            self.assertEqual(x.dtype, np.float16)
            np.testing.assert_array_equal(offsets, [0, 3, 5])
            with self.assertRaises(MemoryError):
                self.native_read(directory, rows, max_bytes=1)
            rows = self.native_fixture(directory, embedding=np.asfortranarray(np.ones((5, 4), dtype=np.float16)))
            _, fortran, _ = self.native_read(directory, rows)
            self.assertTrue(fortran.flags.f_contiguous)

    def test_native_nt_refuses_ids_offsets_dtype_and_nonfinite(self):
        with tempfile.TemporaryDirectory() as work:
            directory = Path(work)
            cases = [dict(id=np.array(["b", "a"])), dict(offset=np.array([0, 2, 5])),
                     dict(embedding=np.ones((5, 4), dtype=np.float32)),
                     dict(embedding=np.full((5, 4), np.nan, dtype=np.float16))]
            for change in cases:
                with self.subTest(change=list(change)):
                    rows = self.native_fixture(directory, **change)
                    with self.assertRaises(ValueError):
                        self.native_read(directory, rows)

    def test_native_nt_refuses_stale_provenance(self):
        with tempfile.TemporaryDirectory() as work:
            directory = Path(work)
            rows = self.native_fixture(directory)
            (directory/"run.json").write_text(json.dumps({"split_hash": "old", "adapter_hash": "fixture"}))
            with self.assertRaises(ValueError):
                self.native_read(directory, rows)


if __name__ == "__main__":
    unittest.main()
