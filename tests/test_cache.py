"""Checks for the layer in the embedding cache path."""

import unittest

from shared.cache import available_layers, entry_path, resolve_layer, variant_card

class ResolveLayerTests(unittest.TestCase):

    def test_negative_counts_from_the_end(self):
        self.assertEqual(resolve_layer("rna_fm", "default", -1), 12)
        self.assertEqual(resolve_layer("rna_fm", "default", -13), 0)

    def test_positive_stays(self):
        self.assertEqual(resolve_layer("rna_fm", "default", 0), 0)
        self.assertEqual(resolve_layer("rna_fm", "default", 6), 6)
        self.assertEqual(resolve_layer("rna_fm", "default", 12), 12)

    def test_model_without_layers(self):
        self.assertIsNone(resolve_layer("kmer", "default", -1))

    def test_refuses_impossible_layers(self):
        with self.assertRaises(ValueError):
            resolve_layer("rna_fm", "default", 13)
        with self.assertRaises(ValueError):
            resolve_layer("rna_fm", "default", -14)
        with self.assertRaises(ValueError):
            resolve_layer("kmer", "default", 3)
        with self.assertRaises(ValueError):
            resolve_layer("rna_fm", "nope", -1)


class EntryPathTests(unittest.TestCase):

    def test_layer_folder_comes_after_level(self):
        parts = entry_path("rna_fm", "default", "sequence", 12,
                           "c", "d", "1", "train", "seq").parts
        self.assertEqual(parts[parts.index("sequence") + 1], "layer_12")

    def test_model_without_layers(self):
        parts = entry_path("kmer", "default", "sequence", None,
                           "c", "d", "1", "train", "seq").parts
        self.assertEqual(parts[parts.index("sequence") + 1], "layer_none")


class CapabilitiesTests(unittest.TestCase):

    def test_levels(self):
        self.assertEqual(variant_card("rna_fm", "default")["levels"], ["sequence", "nucleotide"])
        self.assertEqual(variant_card("structrfm", "mean")["levels"], ["sequence"])

    def test_available_layers(self):
        self.assertEqual(available_layers("rna_fm", "default"), list(range(13)))
        self.assertEqual(available_layers("birna_bert", "default"), [12])
        self.assertEqual(available_layers("kmer", "default"), [None])

    def test_refuses_layer_the_model_cannot_return(self):
        # birna_bert has 12 layers, but returns only the last one
        self.assertEqual(resolve_layer("birna_bert", "default", -1), 12)
        with self.assertRaises(ValueError):
            resolve_layer("birna_bert", "default", 6)

    def test_unknown_variant(self):
        with self.assertRaises(ValueError):
            variant_card("rna_fm", "nope")

    def test_available_layers_resolve_to_themselves(self):
        # so that a sweep can pass each of them to load_embeddings(..., layer=...)
        for model in ("rna_fm", "birna_bert", "kmer"):
            for layer in available_layers(model, "default"):
                self.assertEqual(resolve_layer(model, "default", layer), layer)


if __name__ == "__main__":
    unittest.main()