"""Adapter for structRFM.

Everything specific to this model happens here and nowhere else: converting U/T
to the model's alphabet, handling sequences longer than its context window
(truncation or chunking), tokenization, and mapping tokens back to nucleotides.

It reads the sequences in ADAPTER_INPUT and writes one layer_<n>/embeddings.npz
per layer to ADAPTER_OUT, as the contract in models/README.md says.
"""

import os
import re
import sys
import torch
import numpy as np

from torch.utils.data import DataLoader, StackDataset
from transformers import AutoModelForMaskedLM, AutoTokenizer

from adapter_base import BaseAdapter


def clean_sequence(sequence: str) -> str:
    """The sequence in the model's alphabet: upper case, T as U, and every other
    letter or symbol (X in PDB sequences, say) as N, which the model knows. The
    length is unchanged, so every nucleotide keeps its position."""
    return re.sub("[^ACGUN]", "N", sequence.upper().replace("T", "U"))


class StructRFMAdapter(BaseAdapter):
    def __init__(self):
        super().__init__()

        # Default batch size is 96
        self.adapter_batch_size = self.adapter_batch_size or 96

        if self.level not in ["sequence", "nucleotide"]:
            sys.exit(f"Level {self.level} is not supported: Only sequence and nucleotide")

        if self.level == "sequence" and self.variant not in ["default", "mean"]:
            sys.exit(f"Unknown variant {self.variant} for sequence level: Only default and mean")
        elif self.level == "nucleotide" and self.variant != "default":
            sys.exit(f"Unknown variant {self.variant} for nucleotide level: Only default")

        # structRFM layers: 0 = input embedding; 1 to 12 = embeddings of Transformer blocks
        # Negative numbers count from the end, so -1 is the last layer (12).
        resolved = []
        for layer in self.layers:
            if not -13 <= layer <= 12:
                sys.exit(f"Layer {layer} doesn't exist: structRFM has layers 0 to 12 (or -13 to -1)")
            resolved.append(layer + 13 if layer < 0 else layer)
        self.resolved_layers = list(dict.fromkeys(resolved))  # e.g. [6, 12]; no duplicates

    def process_data(self):
        # Upper case, T as U, and any other letter or symbol as N (the tokenizer
        # would map it to [UNK]); the lengths, and so the offsets, stay the same.
        # models/README.md: converting the input's symbols is the adapter's job.
        self.df["sequence"] = self.df["sequence"].map(clean_sequence)

        sequence_lengths = self.df["sequence"].str.len().to_numpy()

        if sequence_lengths.min() == 0:
            sys.exit("Empty sequences can't be embedded.")
        if sequence_lengths.max() > 512:
            sys.exit("Please provide sequences of length <= 512 nt.")

    def embed_data(self):
        sequences = self.df["sequence"].tolist()

        # Load the tokenizer and model

        model_path = "heqin-zhu/structRFM"
        revision = "5fca714bd82815c65a83d12d008a7b217ae57224"

        model = AutoModelForMaskedLM.from_pretrained(model_path, revision=revision, output_hidden_states=True)
        tokenizer = AutoTokenizer.from_pretrained(model_path, revision=revision)

        model.eval()
        model.to(self.device)

        # Compute the model embeddings

        embeddings = {layer: [] for layer in self.resolved_layers}

        with torch.no_grad():
            for start in range(0, len(sequences), self.adapter_batch_size):
                batch = sequences[start:start + self.adapter_batch_size]

                # Add [CLS] and [SEP] tokens to the sequences
                batch_sequences = [f'[CLS]{sequence}[SEP]' for sequence in batch]

                # Tokenize the batch of sequences
                inputs = tokenizer(batch_sequences, add_special_tokens=True, max_length=514,
                                   padding="max_length", truncation=True, return_tensors="pt")

                # Move inputs to self.device
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

                # Obtain model outputs
                outputs = model(**inputs)

                for layer in self.resolved_layers:
                    # Shape: (batch_size, 514, 768)
                    emb = outputs["hidden_states"][layer].cpu().numpy()

                    for i, sequence in enumerate(batch):
                        if self.level == "sequence":
                            if self.variant == "default":
                                # CLS token, shape: (768,)
                                embeddings[layer].append(emb[i, 0])
                            elif self.variant == "mean":
                                # Mean of nucleotide tokens, shape: (768,)
                                embeddings[layer].append(emb[i, 1:len(sequence) + 1].mean(axis=0))
                        elif self.level == "nucleotide":
                            # Nucleotide tokens, shape: (sequence_length, 768)
                            embeddings[layer].append(emb[i, 1:len(sequence) + 1].astype(np.float16))
        
        self.embeddings = embeddings


if __name__ == "__main__":
    StructRFMAdapter().run()
