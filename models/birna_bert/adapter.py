"""Adapter for BiRNA-BERT.

Everything specific to this model happens here and nowhere else: converting U/T
to the model's alphabet, handling sequences longer than its context window
(truncation or chunking), tokenization, and mapping tokens back to nucleotides.

It reads the sequences in ADAPTER_INPUT and writes one layer_<n>/embeddings.npz
per layer to ADAPTER_OUT, as the contract in models/README.md says.
"""

import os
import sys

#The tokenizer is used before the model loads; this silences the 
# tokenizer's warning about it when the process forks later.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import transformers
from transformers import AutoModelForMaskedLM, AutoTokenizer

from adapter_base import BaseAdapter

MODEL = "buetnlpbio/birna-bert"
MODEL_REVISION = "35bceaf6bae841d407d27e74e1ce2afe11f0bda6"
TOKENIZER = "buetnlpbio/birna-tokenizer"
TOKENIZER_REVISION = "ece995c534e2ac7c1cc9e74da3285502593d246a"

NUM_LAYERS = 12
ALPHABET = set("ACGTN")


class BiRNABERTAdapter(BaseAdapter):
    def __init__(self):
        super().__init__()

        # Default batch size is 32 sequences
        self.adapter_batch_size = self.adapter_batch_size or 32

        if self.level not in ["sequence", "nucleotide"]:
            sys.exit(f"Level {self.level} is not supported: only sequence and nucleotide")

        if self.variant not in ["default", "nuc"]:
            sys.exit(f"Unknown variant {self.variant}: only default and nuc")

        # Look at output layer embeddings only
        if len(self.layers) != 1 or self.layers[0] not in (-1, NUM_LAYERS):
            sys.exit(f"Layers {self.layers}: only the last layer ({NUM_LAYERS}, or -1) is supported")

    def process_data(self):
        # Upper case, U -> T
        sequences = self.df["sequence"].str.upper().str.replace("U", "T")

        letters = set("".join(sequences))
        if not letters <= ALPHABET:
            sys.exit(f"Unknown letters {sorted(letters - ALPHABET)}: supported only A, C, G, T, U, N")

        if sequences.str.len().min() == 0:
            sys.exit("Empty sequences can't be embedded.")

        self.df["sequence"] = sequences

    def tokenizer_input(self, sequences):
        # default: byte-pair encoding of the plain string.
        # nuc: one token per nucleotide, written as space-separated letters.
        if self.variant == "nuc":
            return [" ".join(sequence) for sequence in sequences]
        return list(sequences)

    def embed_data(self):
        sequences = self.df["sequence"].tolist()

        # Load the tokenizer. Its model_max_length (128) is only a warning
        # threshold; raise it, since the adapter does not truncate.
        tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION)
        tokenizer.model_max_length = 10**9

        # Token count of each sequence, including [CLS] and [SEP]
        token_counts = np.array([len(ids) for ids in tokenizer(self.tokenizer_input(sequences))["input_ids"]])

        # Build the ALiBi tensor for the longest input up front
        # Its values for the positions in use don't depend on its size.
        config = transformers.BertConfig.from_pretrained(MODEL, revision=MODEL_REVISION)
        config.alibi_starting_size = max(int(config.alibi_starting_size), int(token_counts.max()))

        # float16 on CUDA, float32 elsewhere
        on_cuda = str(self.device).startswith("cuda")
        dtype = torch.float16 if on_cuda else torch.float32

        model = AutoModelForMaskedLM.from_pretrained(
            MODEL, config=config, revision=MODEL_REVISION, code_revision=MODEL_REVISION,
            trust_remote_code=True, torch_dtype=dtype)
        model.to(self.device)
        model.eval()

        # Embed the longest sequences first: less padding per batch, and a batch
        # that doesn't fit in memory fails at once. Results go back in input order.
        order = np.argsort(-token_counts, kind="stable")
        embeddings = [None] * len(sequences)

        with torch.inference_mode():
            for start in range(0, len(order), self.adapter_batch_size):
                indices = order[start:start + self.adapter_batch_size]
                batch = [sequences[i] for i in indices]

                inputs = tokenizer(self.tokenizer_input(batch), padding=True, return_tensors="pt",
                                   return_offsets_mapping=True, return_special_tokens_mask=True)
                offsets = inputs.pop("offset_mapping").numpy()
                keep = (inputs["attention_mask"].bool() & ~inputs.pop("special_tokens_mask").bool()).numpy()
                inputs = {key: value.to(self.device) for key, value in inputs.items()}

                # Last transformer block, padded back to (batch, tokens, 768)
                hidden, _ = model.bert(**inputs, output_all_encoded_layers=False)
                hidden = hidden.float().cpu().numpy()

                for row, i in enumerate(indices):
                    tokens = hidden[row][keep[row]]  # without [CLS], [SEP] and padding

                    if self.level == "sequence":
                        # Mean over the tokens, shape (768,)
                        embeddings[i] = tokens.mean(axis=0)
                    elif self.variant == "nuc":
                        # One token per nucleotide, shape (sequence length, 768)
                        if len(tokens) != len(batch[row]):
                            sys.exit(f"Sequence {self.df['id'].iloc[i]}: {len(tokens)} tokens "
                                     f"for {len(batch[row])} nucleotides")
                        embeddings[i] = tokens.astype(np.float16)
                    else:
                        # Each nucleotide gets the vector of the BPE token that covers it
                        embeddings[i] = self.tokens_to_nucleotides(
                            tokens, offsets[row][keep[row]], len(batch[row]), self.df["id"].iloc[i])

        self.embeddings = {NUM_LAYERS: embeddings}  # only the last layer, saved as layer_12/

    @staticmethod
    def tokens_to_nucleotides(tokens, offsets, length, sequence_id):
        starts, ends = offsets[:, 0], offsets[:, 1]
        # The tokens must cover the sequence once, in order, without gaps
        if starts[0] != 0 or ends[-1] != length or not np.array_equal(starts[1:], ends[:-1]):
            sys.exit(f"Sequence {sequence_id}: BPE tokens don't cover its {length} nucleotides exactly")
        token_of_nucleotide = np.repeat(np.arange(len(tokens)), ends - starts)
        return tokens[token_of_nucleotide].astype(np.float16)


if __name__ == "__main__":
    BiRNABERTAdapter().run()
