"""Checks for the runner's --layers option and where it finds each layer's output."""

import tempfile
import unittest
from pathlib import Path

from shared.embed import embed, layer_output, parse_layers


class ParseLayersTests(unittest.TestCase):

    def test_list_is_resolved(self):
        self.assertEqual(parse_layers("rna_fm", "default", "6,12"), [6, 12])
        self.assertEqual(parse_layers("rna_fm", "default", "-1"), [12])

    def test_duplicates_are_dropped(self):
        # -1 and 12 are the same layer
        self.assertEqual(parse_layers("rna_fm", "default", "12,-1,6"), [12, 6])

    def test_all(self):
        self.assertEqual(parse_layers("rna_fm", "default", "all"), list(range(13)))

    def test_all_means_the_available_layers(self):
        self.assertEqual(parse_layers("birna_bert", "default", "all"), [12])

    def test_model_without_layers(self):
        self.assertEqual(parse_layers("kmer", "default", "-1"), [None])
        self.assertEqual(parse_layers("kmer", "default", "all"), [None])

    def test_refuses_impossible_layers(self):
        with self.assertRaises(ValueError):
            parse_layers("rna_fm", "default", "6,13")
        with self.assertRaises(ValueError):
            parse_layers("rna_fm", "default", "abc")


class LayerOutputTests(unittest.TestCase):

    def test_layer_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / "layer_6").mkdir()
            self.assertEqual(layer_output(out, 6, [6, 12]), out / "layer_6")

    def test_plain_file_for_one_layer(self):
        # an adapter that writes one embeddings.npz without a layer folder
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / "embeddings.npz").touch()
            self.assertEqual(layer_output(out, None, [None]), out)

    def test_plain_file_is_not_guessed_for_several_layers(self):
        # with two layers asked for, one plain file can't be told apart
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / "embeddings.npz").touch()
            self.assertEqual(layer_output(out, 6, [6, 12]), out / "layer_6")


class LevelCheckTests(unittest.TestCase):

    def test_stops_for_a_level_the_variant_lacks(self):
        # stops before loading any data or starting the adapter
        with self.assertRaises(SystemExit):
            embed("kmer", "denbi-rna-fm", "planted_gc", "default", "nucleotide", "-1", "cpu")
        with self.assertRaises(SystemExit):
            embed("structrfm", "denbi-rna-fm", "planted_gc", "mean", "nucleotide", "-1", "cpu")


if __name__ == "__main__":
    unittest.main()