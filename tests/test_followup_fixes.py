"""Map layer names, memory guard, ArchiveII families, baseline column names,
native structural comparison, adapter output dtypes and structRFM letters."""

import importlib.util
from argparse import Namespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from diagnostics import archive, structure
from diagnostics.maps import read_index, select_head
from diagnostics.structure import BASELINE_COLUMN, sequence_interval
from diagnostics.structure_compare import baseline_column, native_mismatch, native_pairs, native_predictions
from shared.embed import check_output
from shared.grouped_probe import grouped_probe, working_bytes


class MapLayers(unittest.TestCase):
    def test_integer_layer_names_match_text(self):
        length = 6
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            maps = np.random.default_rng(0).normal(size=(2*length**2, 2, 1)).astype(np.float32)
            np.save(folder/'attention.npy', maps)
            np.savez(folder/'index.npz', id=np.array(['a', 'b']), length=np.array([length, length]),
                     offset=np.array([0, length**2, 2*length**2]), attn_layer=np.array([1, 2]))
            self.assertEqual(read_index(folder, 'attention')[3], ['1', '2'])
            table = pd.DataFrame({'id': ['a', 'b'], 'sequence': ['ACGUAC', 'GGCCAA']})
            gold = {i: (np.array([[0, 5]]), np.ones(length, dtype=bool)) for i in ('a', 'b')}
            layer, unit, result = select_head(folder, table, gold, 'attention', ['2'], [0], 1)
        self.assertEqual((layer, unit), ('2', 0))
        self.assertEqual(result.layer.tolist(), ['2'])


class MemoryGuard(unittest.TestCase):
    def test_guard_counts_float64_copies(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(40, 8)).astype(np.float16)
        y = np.tile([0, 1], 20)
        groups = np.repeat(np.arange(10).astype(str), 4)
        train, test = (x, y, groups), (x, y, np.char.add(groups, 't'))
        needed = working_bytes(train, None, test)
        self.assertGreater(needed, 4*(x.nbytes*2))
        with self.assertRaises(MemoryError):
            grouped_probe('binary', train, None, test, max_bytes=needed-1)


class ArchiveFamilies(unittest.TestCase):
    def test_single_rna_family_refused(self):
        families = ['a', 'b', 'b', 'c', 'c']
        with self.assertRaisesRegex(ValueError, 'single RNA'):
            archive.family_partition(families, 'a')
        with self.assertRaisesRegex(ValueError, 'two test RNAs'):
            sequence_interval(np.array([0, 1]), np.array([[.6, .4], [.4, .6]]), np.array(['a', 'a']), 'auroc')

    def test_all_families_records_failures_and_continues(self):
        def evaluate(args, bundle, data, family):
            if family == 'bad':
                raise ValueError('lacks a class')
            return [{'model': 'm', 'target': family}], pd.DataFrame({'held_out': [family]}), \
                {'held_out': family, 'status': 'ok'}
        with patch.object(archive, 'evaluate_family', side_effect=evaluate):
            rows, predictions, experiments = archive.run_families(
                Namespace(all_families=True), {}, {}, ['bad', 'good'])
            self.assertEqual([r['target'] for r in rows], ['good'])
            self.assertEqual(experiments[0], {'held_out': 'bad', 'status': 'failed', 'reason': 'lacks a class'})
            with self.assertRaises(ValueError):
                archive.run_families(Namespace(all_families=False), {}, {}, ['bad'])
            with self.assertRaisesRegex(ValueError, 'no held-out family'):
                archive.run_families(Namespace(all_families=True), {}, {}, ['bad'])


class BaselineColumn(unittest.TestCase):
    def test_model_named_local_window_keeps_both_columns(self):
        args = Namespace(model='local_window', max_iter=10, collection='wang2026', dataset='pdb_ss')
        split = {'groups': np.array(['a', 'b']), 'position': np.array([0, 0]),
                 'y': np.array([0, 1]), 'x': np.ones((2, 2)), 'local': np.ones((2, 2))*2}
        b = {'tables': {'test': pd.DataFrame({'id': ['a', 'b'], 'sequence': ['AC', 'GU']})}, 'provenance': {}}

        class Fitted:
            def __init__(self, p):
                self.p = p
                self.named_steps = {'logisticregression': Namespace(n_iter_=np.array([1]))}

            def predict_proba(self, x):
                return np.column_stack([1-x[:, 0]*self.p, x[:, 0]*self.p])

        with patch.object(structure, 'arguments') as parser, patch.object(structure, 'load_structure',
                return_value=({'vl1': split, 'ts': split}, b)), \
                patch.object(structure, 'select_probe', side_effect=[(Fitted(.3), 1.), (Fitted(.2), 1.)]), \
                patch.object(structure, 'sequence_interval', return_value=(.8, .7, .9)), \
                patch.object(structure, 'save') as save, \
                patch.object(structure, 'representation_variant', return_value='test'):
            parser.return_value.parse_args.return_value = args
            structure.main()
        table = save.call_args.kwargs['artifacts']['nucleotide_predictions.tsv']
        rows = save.call_args.args[3]
        self.assertEqual({(r['model'], r['variant']) for r in rows},
                         {('local_window', 'test'), (BASELINE_COLUMN, 'radius2')})
        np.testing.assert_allclose(table['local_window'], [.3, .3])
        np.testing.assert_allclose(table[BASELINE_COLUMN], [.4, .4])
        self.assertEqual(baseline_column({'model': 'local_window'}, table), BASELINE_COLUMN)

    def test_older_runs(self):
        old = pd.DataFrame({'rnafm': [.1], 'local_window': [.2]})
        self.assertEqual(baseline_column({'model': 'rnafm'}, old), 'local_window')
        with self.assertRaises(ValueError):
            baseline_column({'model': 'local_window'}, old)


class NativeComparison(unittest.TestCase):
    def run_folder(self, directory, name, probabilities, targets=None):
        ids = np.repeat(['a', 'b', 'c', 'd'], 3)
        targets = np.tile([0., 1., 1.], 4) if targets is None else targets
        folder = Path(directory)/name
        folder.mkdir()
        pd.DataFrame({'id': ids, 'position': np.tile([0, 1, 2], 4), 'target': targets,
                      'class_0': 1-probabilities, 'class_1': probabilities}).to_csv(
            folder/'nucleotide_predictions.tsv', sep='\t', index=False)
        run = {'diagnostic': 'nucleotide', 'model': name, 'variant': 'default',
               'grouped_probe': {'kind': 'binary', 'classes': [0., 1.]},
               'label_hashes': {'train': 'x', 'test': 'y'},
               'provenance': {'task_type': 'Token classification', 'label_column': 'label',
                              'sequence_column': 'sequence', 'label_format': 'array',
                              'ignore_label': None, 'split_hashes': {'train': 'p', 'test': 'q'}}}
        return run, native_predictions(run, folder)

    def test_paired_difference_and_refusals(self):
        good = np.tile([.1, .9, .8], 4)
        with tempfile.TemporaryDirectory() as directory:
            first = self.run_folder(directory, 'model', good)
            second = self.run_folder(directory, 'control', 1-good)
            rows = native_pairs([first, second], samples=20)
            auroc = [r for r in rows if r['metric'] == 'auroc'][0]
            self.assertEqual((auroc['first'], auroc['second']), ('model / default', 'control / default'))
            self.assertEqual((auroc['value_first_minus_second'], auroc['ci_low'], auroc['ci_high']), (1., 1., 1.))
            other = self.run_folder(directory, 'relabelled', good, np.tile([1., 0., 1.], 4))
            with self.assertRaisesRegex(ValueError, 'targets differ'):
                native_pairs([first, other], samples=20)
        changed = {**second[0], 'label_hashes': {'train': 'x', 'test': 'z'}}
        self.assertIsNotNone(native_mismatch(first[0], changed))
        with self.assertRaises(ValueError):
            native_predictions({'grouped_probe': {'kind': 'continuous'}}, Path('.'))


class AdapterDtypes(unittest.TestCase):
    def check(self, level, **arrays):
        sequences = pd.DataFrame({'id': ['a', 'b'], 'sequence': ['AC', 'G']})
        with tempfile.TemporaryDirectory() as directory:
            np.savez(Path(directory)/'embeddings.npz', **arrays)
            check_output(Path(directory), sequences, level)

    def test_contract_dtypes(self):
        ids = np.array(['a', 'b'])
        self.check('sequence', id=ids, embedding=np.zeros((2, 3), dtype=np.float32))
        offset = np.array([0, 2, 3], dtype=np.int64)
        self.check('nucleotide', id=ids, embedding=np.zeros((3, 3), dtype=np.float16), offset=offset)
        for level, arrays in (
                ('sequence', {'id': ids, 'embedding': np.zeros((2, 3))}),
                ('sequence', {'id': ids.astype(object), 'embedding': np.zeros((2, 3), dtype=np.float32)}),
                ('nucleotide', {'id': ids, 'embedding': np.zeros((3, 3), dtype=np.float32), 'offset': offset}),
                ('nucleotide', {'id': ids, 'embedding': np.zeros((3, 3), dtype=np.float16),
                                'offset': offset.astype(np.int32)})):
            with self.assertRaises(SystemExit):
                self.check(level, **arrays)


class StructRFMLetters(unittest.TestCase):
    def test_unknown_letters_become_n(self):
        # The adapter imports torch and adapter_base, which live in its own
        # environment, so take only clean_sequence from its source.
        import ast
        import re
        path = Path(__file__).resolve().parents[1]/'models/structrfm/adapter.py'
        tree = ast.parse(path.read_text())
        function = next(node for node in tree.body
                        if isinstance(node, ast.FunctionDef) and node.name == 'clean_sequence')
        namespace = {'re': re}
        exec(compile(ast.Module([function], []), str(path), 'exec'), namespace)
        self.assertEqual(namespace['clean_sequence']('acgtXn-U'), 'ACGUNNNU')


if __name__ == '__main__':
    unittest.main()
