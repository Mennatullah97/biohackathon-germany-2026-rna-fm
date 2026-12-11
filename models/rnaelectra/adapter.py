"""Adapter for rnaelectra

Everything specific to this model happens here and nowhere else: converting U/T
to the model's alphabet, handling sequences longer than its 1024-nt context window
via non-overlapping chunking, tokenization, and mapping tokens back to nucleotides.

The adapter runs in this folder's environment. It subclasses BaseAdapter from
adapter_base, which reads the sequences in ADAPTER_INPUT and writes one
layer_<n>/embeddings.npz per layer to ADAPTER_OUT, as the contract in
models/README.md says.
"""
import sys

import numpy as np
import torch
from transformers import AutoModel

from adapter_base import BaseAdapter

MODEL_ID = "FreakingPotato/RNAElectra"
REVISION = "c3eb14b572e7"
MAX_SEQ_TOKENS = 1023  # 1024 context window minus 1 leading [CLS] token

# Character-level vocabulary matching FreakingPotato/RNAElectra tokenizer
TOKEN_MAP = {
    "A": 11,
    "C": 12,
    "G": 13,
    "T": 14,
    "N": 1,  # [UNK]
}
CLS_ID = 2
PAD_ID = 3


class RnaElectra(BaseAdapter):
    def __init__(self):
        super().__init__()

        if self.level not in ["sequence", "nucleotide"]:
            sys.exit(f"Level {self.level} is not supported: Only sequence and nucleotide")

        if self.variant != "default":
            sys.exit(f"Unknown variant {self.variant}: only default")

        # RNAElectra has 22 ModernBERT transformer blocks:
        # 0 = input embeddings, 1..22 = transformer layers (-1 resolves to 22).
        resolved = []
        for layer in self.layers:
            if not -23 <= layer <= 22:
                sys.exit(f"Layer {layer} doesn't exist: RNAElectra has layers 0 to 22 (or -23 to -1)")
            resolved.append(layer + 23 if layer < 0 else layer)
        self.resolved_layers = list(dict.fromkeys(resolved))  # e.g. [6, 22]; no duplicates

    def process_data(self):
        self.df["sequence"] = self.df["sequence"].str.upper().str.replace("T", "U")
        sequences = self.df["sequence"].tolist()

        allowed = set("ACGUN")
        letters = set("".join(sequences))
        if not letters <= allowed:
            sys.exit(f"Unknown letters {letters - allowed}: RNAElectra accepts only {''.join(sorted(allowed))}")

        sequence_lengths = self.df["sequence"].str.len().to_numpy()
        if sequence_lengths.min() == 0:
            sys.exit("Empty sequences can't be embedded.")

    def _tokenize_chunk(self, seq_u: str) -> list[int]:
        seq_t = seq_u.replace("U", "T")
        return [CLS_ID] + [TOKEN_MAP[ch] for ch in seq_t]

    def embed_data(self):
        sequences = self.df["sequence"].tolist()
        model = AutoModel.from_pretrained(MODEL_ID, revision=REVISION)
        model.eval()
        model.to(self.device)

        # Build non-overlapping chunks of <= 1023 nt so long transcripts are never truncated
        chunks: list[str] = []
        seq_chunk_spans: list[tuple[int, int]] = []
        for seq in sequences:
            start_idx = len(chunks)
            for pos in range(0, len(seq), MAX_SEQ_TOKENS):
                chunks.append(seq[pos : pos + MAX_SEQ_TOKENS])
            seq_chunk_spans.append((start_idx, len(chunks)))

        batch_size = self.adapter_batch_size or 8
        chunk_nt_rows = {layer: [] for layer in self.resolved_layers}  # per layer: one array per chunk

        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            token_lists = [self._tokenize_chunk(c) for c in batch]
            max_len = max(len(t) for t in token_lists)

            input_ids = torch.full((len(batch), max_len), PAD_ID, dtype=torch.long, device=self.device)
            attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long, device=self.device)
            for i, ids in enumerate(token_lists):
                input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=self.device)
                attention_mask[i, : len(ids)] = 1

            with torch.no_grad():
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)

            for layer in self.resolved_layers:
                hidden = outputs.hidden_states[layer].cpu().numpy()
                for i, c in enumerate(batch):
                    # Drop leading [CLS] token at index 0; no trailing [EOS] token in RNAElectra
                    chunk_nt_rows[layer].append(hidden[i, 1 : len(c) + 1])

        per_layer = {}
        for layer in self.resolved_layers:
            per_sequence = []
            for c_start, c_end in seq_chunk_spans:
                full_nt = np.concatenate(chunk_nt_rows[layer][c_start:c_end], axis=0)
                if self.level == "sequence":
                    per_sequence.append(full_nt.mean(axis=0).astype(np.float32))
                else:
                    per_sequence.append(full_nt.astype(np.float16))
            per_layer[layer] = per_sequence

        self.embeddings = per_layer


if __name__ == "__main__":
    RnaElectra().run()
