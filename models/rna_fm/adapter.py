"""Adapter for rna_fm

Everything specific to this model happens here and nowhere else: converting U/T
to the model's alphabet, handling sequences longer than its context window
(truncation or chunking), tokenization, and mapping tokens back to nucleotides.

The adapter runs in this folder's environment. It subclasses BaseAdapter from
adapter_base, which reads the sequences in ADAPTER_INPUT and writes one
layer_<n>/embeddings.npz per layer to ADAPTER_OUT, as the contract in
models/README.md says.
"""
import argparse
import sys

import fm
import numpy as np
import torch
from huggingface_hub import hf_hub_download

from adapter_base import BaseAdapter


class RnaFm(BaseAdapter):
    def __init__(self):
        super().__init__()  # reads the ADAPTER_* settings into self.variant, self.level, self.device, self.layers and self.batch_size

        if self.level not in ["sequence", "nucleotide"]:
            sys.exit(f"Level {self.level} is not supported: Only sequence and nucleotide")

        if self.variant != "default":
            sys.exit(f"Unknown variant {self.variant}: only default")

        # RNA-FM's layers: 0 = the input embeddings, 1 to 12 = the transformer blocks.
        # Negative numbers count from the end, so -1 is the last layer (12).
        resolved = []
        for layer in self.layers:
            if not -13 <= layer <= 12:
                sys.exit(f"Layer {layer} doesn't exist: RNA-FM has layers 0 to 12 (or -13 to -1)")
            resolved.append(layer + 13 if layer < 0 else layer)
        self.resolved_layers = list(dict.fromkeys(resolved))  # e.g. [6, 12]; no duplicates

    def process_data(self):
        # Convert nucleotides to upper case letters
        self.df["sequence"] = self.df["sequence"].str.upper()
        # RNA-FM has no T token (T would become <unk>), so convert T to U
        self.df["sequence"] = self.df["sequence"].str.replace("T", "U")
        sequences = self.df["sequence"].tolist()

        # Check if the correct alphabet was used for the sequences
        # RNA-FM's vocabulary: A, C, G, U, IUPAC ambiguity codes and "-".
        # Any other letter would silently become <unk>, so we stop instead.
        allowed = set("ACGURYKMSWBDHVN-")
        letters = set("".join(sequences))
        if not letters <= allowed:
            sys.exit(f"Unknown letters {letters - allowed}: RNA-FM accepts only {''.join(sorted(allowed))}")

        sequence_lengths = self.df["sequence"].str.len().to_numpy()
        if sequence_lengths.min() == 0:
            sys.exit("Empty sequences can't be embedded.")
        if sequence_lengths.max() > 1022:
            sys.exit("RNA-FM accepts sequences up to 1022 nt (1024 positions incl. <cls> and <eos>).")

    def embed_data(self):
        sequences = self.df["sequence"].tolist()

        # 1. Download the pinned weights and load the model with the authors' code
        path = hf_hub_download(repo_id="cuhkaih/rnafm",
                               filename="RNA-FM_pretrained.pth",
                               revision="91d4a46d28d8054a7b429955e8fc0c253ba0afd6")

        # The checkpoint stores its training args as an argparse.Namespace;
        # allow only that type when loading (torch.load uses weights_only=True).
        with torch.serialization.safe_globals([argparse.Namespace]):
            model, alphabet = fm.pretrained.rna_fm_t12(model_location=path)

        model.eval()
        model.to(self.device)

        batch_converter = alphabet.get_batch_converter()

        # 2. Embed the sequences in small batches (ADAPTER_BATCH_SIZE, default 8)
        adapter_batch_size = self.adapter_batch_size or 8
        # per layer: one entry per sequence, its mean (640,) or its nucleotide rows (L, 640)
        per_layer = {layer: [] for layer in self.resolved_layers}

        for start in range(0, len(sequences), adapter_batch_size):
            batch = sequences[start : start + adapter_batch_size]
            data = [(str(i), seq) for i, seq in enumerate(batch)]
            _, _, tokens = batch_converter(data)
            tokens = tokens.to(self.device)

            with torch.no_grad():
                results = model(tokens, repr_layers=self.resolved_layers)

            for layer in self.resolved_layers:
                emb = results["representations"][layer].cpu().numpy()
                for i, seq in enumerate(batch):
                    rows = emb[i, 1 : len(seq) + 1]          # nucleotide rows of sequence i
                    if self.level == "sequence":
                        per_layer[layer].append(rows.mean(axis=0))            # (640,)
                    else:
                        per_layer[layer].append(rows.astype(np.float16))      # (L, 640)
        self.embeddings = per_layer


if __name__ == "__main__":
    RnaFm().run()