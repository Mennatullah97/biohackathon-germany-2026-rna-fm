"""Regressions for PR #118 experiment identity and input handling."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from diagnostics.common import _demo, identity, run_folder_name, sample_splits, save
from diagnostics.groups import holdout
from diagnostics.residual import baseline_only
from shared.report import join_results, run_results
from shared.split_hash import split_hash
from tests.test_diagnostics import bundle
from tests.test_followups import native_args, unique_sequences


class ExperimentIdentityTests(unittest.TestCase):
    def test_holdouts_refresh_hashes_and_preserve_source(self):
        original = unique_sequences(bundle())
        hashes = {s: split_hash(t, ['sequence']) for s, t in original['tables'].items()}
        original['provenance'].update(original_split_hashes=hashes, used_split_hashes=hashes,
                                      sampled=False)
        outputs = [holdout(original, 'library', group) for group in ('0', '1')]
        for result in outputs:
            expected = {s: split_hash(t, ['sequence']) for s, t in result['tables'].items()}
            self.assertEqual(result['provenance']['source_split_hashes'], hashes)
            self.assertEqual(result['provenance']['used_split_hashes'], expected)
            self.assertEqual(identity(native_args(), result, 'groups')['split_hash'], expected['test'])
        self.assertNotEqual(identity(native_args(), outputs[0], 'groups')['split_hash'],
                            identity(native_args(), outputs[1], 'groups')['split_hash'])
        self.assertEqual(original['provenance']['original_split_hashes'], hashes)

    def test_nucleotide_options_distinguish_experiments(self):
        default = run_folder_name(native_args())
        for options in ({'label_col': 'DMS'}, {'seq_col': 'other'},
                        {'label_format': 'json'}, {'ignore_label': -100}, {'min_size': 30}):
            with self.subTest(options=options):
                self.assertNotEqual(run_folder_name(native_args(**options)), default)
        self.assertNotEqual(run_folder_name(native_args(label_col='DMS')),
                            run_folder_name(native_args(label_col='SHAPE')))

    def test_default_report_keeps_both_nucleotide_targets(self):
        with tempfile.TemporaryDirectory() as work, patch.dict(os.environ, {'HACKATHON_DATA': work}):
            for label in ('DMS', 'SHAPE'):
                args = native_args(label_col=label)
                row = {**identity(args, bundle(), 'nucleotide', label), 'quantity': 'score',
                       'metric': 'spearman', 'value': .5}
                save(args, bundle(), 'nucleotide', [row])
            paths = run_results(Path(work) / 'results')
            self.assertEqual(len(paths), 2)
            destination = Path(work) / 'report.tsv'
            join_results(paths, destination)
            self.assertEqual(set(pd.read_csv(destination, sep='\t').target), {'DMS', 'SHAPE'})


@patch('shared.probe.RESAMPLES', 20)
class BaselineSamplingTests(unittest.TestCase):
    def run_baseline(self, max_rows):
        data = bundle()
        data['info']['splits'] = list(data['tables'])
        args = native_args(max_rows=max_rows)
        args.model = 'qc_features'
        with patch('shared.data.get_dataset_info', return_value=data['info']), \
             patch('shared.data.load_dataset', side_effect=lambda c, d, s: data['tables'][s]):
            return data, baseline_only(args)

    def test_baseline_samples_the_same_rows_as_normal_loading(self):
        source, (used, _, rows, _) = self.run_baseline(12)
        for split, table in source['tables'].items():
            selected = np.sort(np.random.default_rng(0).choice(len(table), 12, replace=False))
            self.assertEqual(used['tables'][split].id.tolist(), table.iloc[selected].id.tolist())
            self.assertEqual(used['provenance']['original_split_hashes'][split],
                             split_hash(table, ['sequence']))
            self.assertEqual(used['provenance']['used_split_hashes'][split],
                             split_hash(table.iloc[selected], ['sequence']))
        expected, _ = sample_splits(source['tables'], source['vectors'], 12)
        self.assertEqual(used['tables']['test'].id.tolist(), expected['test'].id.tolist())
        self.assertTrue(used['provenance']['sampled'])
        self.assertEqual(used['provenance']['max_rows_per_split'], 12)
        self.assertEqual({r['split_hash'] for r in rows},
                         {split_hash(expected['test'], ['sequence'])})

    def test_full_baseline_and_invalid_sampling(self):
        source, (used, _, _, _) = self.run_baseline(None)
        self.assertEqual({s: len(t) for s, t in used['tables'].items()},
                         {s: len(t) for s, t in source['tables'].items()})
        self.assertFalse(used['provenance']['sampled'])
        with self.assertRaisesRegex(ValueError, 'at least 2'):
            self.run_baseline(1)


class OrthrusSafeguardTests(unittest.TestCase):
    def test_only_documented_checkpoint_layers_are_refused(self):
        for model in ('orthrus', 'orthrus_4track'):
            args = native_args()
            args.model, args.task = model, 'Regression'
            args.checkpoint, args.layer = 'orthrus-4-track@1326c689', 'body_3'
            with self.assertRaisesRegex(ValueError, 'suspect Orthrus'):
                _demo(args)
            for checkpoint, layer in (('random-seed0', 'body_3'),
                                      ('orthrus-4-track@new-revision', 'body_3'),
                                      ('orthrus-4-track@1326c689', 'body_6')):
                args.checkpoint, args.layer = checkpoint, layer
                args.demo_root = Mock()
                args.demo_root.resolve.side_effect = RuntimeError('source reader reached')
                with self.assertRaisesRegex(RuntimeError, 'source reader reached'):
                    _demo(args)


if __name__ == '__main__':
    unittest.main()
