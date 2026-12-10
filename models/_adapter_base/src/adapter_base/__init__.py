"""Shared code for all model adapters.

An adapter subclasses BaseAdapter and implements embed_data(), and process_data()
if its model needs the sequences converted or checked. BaseAdapter reads the
input and writes one layer_<n>/embeddings.npz per layer, as the contract in
models/README.md says.
"""
import os
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd


class BaseAdapter(ABC):
    def __init__(self):
        # The settings the runner passes; see models/README.md.
        self.variant = os.environ["ADAPTER_VARIANT"]
        self.level = os.environ["ADAPTER_LEVEL"]
        self.device = os.environ.get("ADAPTER_DEVICE")  # optional, e.g. not needed for k-mers
        # The layers to return, e.g. "12" or "6,12"; -1 means the last layer. 
        self.layers = [int(x) for x in os.environ.get("ADAPTER_LAYERS", "-1").split(",")] 
        # How many sequences to embed at once; None means the model's own default.
        adapter_batch_size = os.environ.get("ADAPTER_BATCH_SIZE")
        self.adapter_batch_size = int(adapter_batch_size) if adapter_batch_size else None

        self.df = None          # the input table (columns id and sequence), set by load_data()
        self.embeddings = None  # a dict: layer number -> one array per sequence, set by embed_data()

    def run(self):
        """Runs the steps in order. Each step reads and writes attributes on self."""
        self.load_data()      # reads ADAPTER_INPUT into self.df (a pandas DataFrame)
        self.process_data()   # model-specific: e.g. T -> U, checks; changes self.df
        self.embed_data()     # model-specific: runs the model, stores self.embeddings
        self.save_outputs()   # writes self.embeddings to ADAPTER_OUT/layer_<n>/embeddings.npz

    def load_data(self):
        """Reads the input table, keeping every value as a string."""
        self.df = pd.read_csv(os.environ["ADAPTER_INPUT"], sep="\t", header=0,
                              dtype={"id": "string", "sequence": "string"})

    def process_data(self):
        """Converts and checks the sequences in self.df. Does nothing by default."""

    @abstractmethod
    def embed_data(self):
        """Sets self.embeddings to a dict with one entry per layer in self.layers.
        The key is the layer number with negative numbers resolved (-1 -> the
        last layer, e.g. 12), or None for a model without layers. The value is
        one array per sequence, in the order of self.df: shape (dimensions,) at
        sequence level, (sequence length, dimensions) at nucleotide level."""

    def save_outputs(self):
        """Writes self.embeddings to layer_<n>/embeddings.npz, one folder per layer,
        each in the format of the contract."""
        out_dir = Path(os.environ["ADAPTER_OUT"])
        ids = self.df["id"].to_numpy(dtype=str)

        for layer, arrays in self.embeddings.items():
            folder = out_dir / ("layer_none" if layer is None else f"layer_{layer}")
            folder.mkdir(exist_ok=True)
            out_file = folder / "embeddings.npz"

            if self.level == "sequence":
                # one row per sequence: (sequences, dimensions), float32
                embedding = np.stack(arrays).astype(np.float32)
                np.savez(out_file, id=ids, embedding=embedding)
            else:
                # all nucleotide rows, the sequences one after the other: float16
                embedding = np.concatenate(arrays).astype(np.float16)
                lengths = self.df["sequence"].str.len().to_numpy()
                offset = np.zeros(len(ids) + 1, dtype=np.int64)
                offset[1:] = np.cumsum(lengths)
                np.savez(out_file, id=ids, embedding=embedding, offset=offset)
