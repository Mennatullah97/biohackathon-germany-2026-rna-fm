"""PlantRNA-FM embeddings through the existing BaseAdapter contract.

The encoder, config and tokenizer are pinned. Model-specific processing converts
U to T, preserves nucleotide positions and chunks long sequences. Shared
BaseAdapter.run() controls the pipeline and its writer handles normal outputs.
"""
import argparse
import csv
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import EsmConfig, EsmModel, EsmTokenizer

from adapter_base import BaseAdapter

MODEL_ID = "yangheng/PlantRNA-FM"
REVISION = "5e7baf4e9d884f7a3ff7385b6a90dd2f63c7b1e5"
MAX_NUCLEOTIDES = 1024
NUM_LAYERS = 12
DIMENSIONS = 480


def resolve_layer(layer):
    """0 is the embedding module output; -1 is transformer block 12."""
    resolved = NUM_LAYERS + 1 + layer if layer < 0 else layer
    if not 0 <= resolved <= NUM_LAYERS:
        raise ValueError(f"Invalid layer {layer}: expected 0 to 12 (or -13 to -1)")
    return resolved


def normalize_sequence(sequence):
    """Preserve length even for Unicode characters whose uppercase expands."""
    return "".join(base.upper() if base in "ACGTUNacgtun" else "N" for base in sequence).replace("U", "T")


def load_model(device):
    raw, _ = EsmConfig.get_config_dict(MODEL_ID, revision=REVISION)
    # The checkpoint's integer zero is rejected by Transformers 5 float fields.
    for field in ("hidden_dropout_prob", "attention_probs_dropout_prob"):
        if type(raw.get(field)) is int:
            raw[field] = float(raw[field])
    config = EsmConfig.from_dict(raw)
    tokenizer = EsmTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    model, loading = EsmModel.from_pretrained(
        MODEL_ID, revision=REVISION, config=config, add_pooling_layer=False,
        output_loading_info=True,
    )
    failures = {key: value for key, value in loading.items()
                if key in {"missing_keys", "mismatched_keys", "error_msgs"} and value}
    if failures:
        raise ValueError(f"Checkpoint did not fully load the encoder: {failures}")
    return model.to(device=device, dtype=torch.float32).eval(), tokenizer


class PlantRnaFm(BaseAdapter):
    def __init__(self):
        super().__init__()
        if self.variant != "default":
            raise ValueError(f"Unknown variant {self.variant!r}: only default")
        if self.level not in {"sequence", "nucleotide"}:
            raise ValueError(f"Unsupported embedding level: {self.level!r}")
        # resolved and without duplicates, e.g. [6, 12]
        self.resolved_layers = list(dict.fromkeys(resolve_layer(layer) for layer in self.layers))
        if self.adapter_batch_size is not None and self.adapter_batch_size < 1:
            raise ValueError("ADAPTER_BATCH_SIZE must be positive")
        self.adapter_batch_size = self.adapter_batch_size or 1
        self.device = self.device or "cpu"
        # Do not silently run pretrained embeddings for an unsupported request.
        if os.environ.get("ADAPTER_RANDOM", "0") != "0":
            raise ValueError("Random-weight controls are not implemented in this adapter")
        if os.environ.get("ADAPTER_ATTENTION_LAYERS", "").strip():
            raise ValueError("Attention output is not implemented in this adapter")

    def load_data(self):
        """Keep the base table interface while preserving literal NA/001 IDs.

        This model-local loader avoids the stock loader's missing-value
        inference. No changes are made to the shared BaseAdapter.
        """
        with open(os.environ["ADAPTER_INPUT"], encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t", strict=True)
            fields = reader.fieldnames
            if fields is None or len(fields) != 2 or set(fields) != {"id", "sequence"}:
                raise ValueError("ADAPTER_INPUT requires exactly the columns id and sequence")
            rows = []
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f"Malformed TSV record ending at line {reader.line_num}")
                if not row["id"] or not row["sequence"]:
                    raise ValueError(f"Empty id or sequence at line {reader.line_num}: {row['id']!r}")
                rows.append(row)
        self.df = pd.DataFrame(rows, columns=["id", "sequence"], dtype=str)

    def process_data(self):
        self.df["sequence"] = self.df["sequence"].map(normalize_sequence)

    def embed_data(self):
        sequences = self.df["sequence"].tolist()
        self.embeddings = {layer: [] for layer in self.resolved_layers}
        if not sequences:
            return
        if torch.device(self.device).type == "cpu":
            torch.set_num_threads(1)
        model, tokenizer = load_model(self.device)
        if model.config.num_hidden_layers != NUM_LAYERS or model.config.hidden_size != DIMENSIONS:
            raise ValueError("Checkpoint architecture differs from the declared model")
        totals = None
        if self.level == "sequence":
            totals = {layer: [np.zeros(DIMENSIONS, dtype=np.float64) for _ in sequences] for layer in self.resolved_layers}
        else:
            self.embeddings = {layer: [np.empty((len(s), DIMENSIONS), dtype=np.float16) for s in sequences] for layer in self.resolved_layers}

        def jobs():
            for i, sequence in enumerate(sequences):
                for start in range(0, len(sequence), MAX_NUCLEOTIDES):
                    yield i, start, sequence[start:start + MAX_NUCLEOTIDES]

        batch = []
        for job in jobs():
            batch.append(job)
            if len(batch) == self.adapter_batch_size:
                self._embed_batch(batch, model, tokenizer, totals)
                batch = []
        if batch:
            self._embed_batch(batch, model, tokenizer, totals)
        if self.level == "sequence":
            self.embeddings = {layer: [(total / len(s)).astype(np.float32) for total, s in zip(totals[layer], sequences)] for layer in self.resolved_layers}

    def _embed_batch(self, jobs, model, tokenizer, totals):
        encoded = tokenizer([job[2] for job in jobs], padding=True, truncation=False,
                            return_special_tokens_mask=True, return_tensors="pt")
        positions = [torch.where(special.eq(0) & mask.bool())[0]
                     for special, mask in zip(encoded.pop("special_tokens_mask"), encoded["attention_mask"])]
        if encoded["input_ids"].shape[1] > model.config.max_position_embeddings:
            raise ValueError("Tokenized chunk exceeds the checkpoint's declared context")
        if any(len(index) != len(text) for (_, _, text), index in zip(jobs, positions)):
            raise ValueError("Tokenizer must produce exactly one token per nucleotide")
        inputs = {key: value.to(self.device) for key, value in encoded.items()}
        with torch.inference_mode():
            # The last layer is available directly; other layers require the tuple.
            need_tuple = any(layer != NUM_LAYERS for layer in self.resolved_layers)
            output = model(**inputs, output_hidden_states=need_tuple)
            for layer in self.resolved_layers:
                hidden = output.last_hidden_state if layer == NUM_LAYERS else output.hidden_states[layer]
                for row, ((i, start, text), index) in enumerate(zip(jobs, positions)):
                    vectors = hidden[row, index.to(self.device)].float().cpu().numpy()
                    if not np.isfinite(vectors).all():
                        raise ValueError("Non-finite hidden states")
                    if self.level == "sequence":
                        totals[layer][i] += vectors.sum(axis=0, dtype=np.float64)
                    else:
                        self.embeddings[layer][i][start:start + len(text)] = vectors

    def save_outputs(self):
        out = Path(os.environ["ADAPTER_OUT"])
        out.mkdir(parents=True, exist_ok=True)
        if len(self.df):
            super().save_outputs()
            return
        # The stock writer stacks arrays and cannot handle an empty input table.
        dtype = np.float32 if self.level == "sequence" else np.float16
        arrays = {"id": self.df["id"].to_numpy(dtype=str),
                  "embedding": np.empty((0, DIMENSIONS), dtype=dtype)}
        if self.level == "nucleotide":
            arrays["offset"] = np.zeros(1, dtype=np.int64)
        for layer in self.resolved_layers:
            folder = out / f"layer_{layer}"
            folder.mkdir(exist_ok=True)
            np.savez(folder / "embeddings.npz", **arrays)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    PlantRnaFm().run()
