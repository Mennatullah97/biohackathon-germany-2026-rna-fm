"""Sequence properties that diagnostics predict or colour by: GC content and
length. They are targets, not the baseline: the baseline is
shared/qc_features.py.

U is treated as T. GC is the fraction of G and C among the canonical bases
A, C, G, T; other symbols (N, ...) are left out. Length counts all input
characters, as log10. MFE is intentionally absent until the QC pipeline
supplies it.
"""

import numpy as np
import pandas as pd


def properties(rows, columns):
    """GC among canonical bases and log10 input length, per sequence column.
    One column gives the names gc and length; several give <column>:gc and
    <column>:length."""
    columns = [columns] if isinstance(columns, str) else list(columns)
    out = {}
    for column in columns:
        if rows[column].isna().any():
            raise ValueError(f"missing sequence in {column}")
        sequences = rows[column].astype(str).str.upper().tolist()
        length = np.fromiter(map(len, sequences), dtype=np.int64, count=len(sequences))
        if (length == 0).any():
            raise ValueError(f"empty sequence in {column}")
        # One byte per character ("?" for a non-ASCII one), then counts per
        # sequence by summing over each sequence's run of bytes.
        text = np.frombuffer("".join(sequences).encode("ascii", "replace"), dtype=np.uint8)
        starts = np.concatenate([[0], np.cumsum(length)[:-1]])
        gc_mask = (text == ord("G")) | (text == ord("C"))
        canonical_mask = gc_mask | (text == ord("A")) | (text == ord("T")) | (text == ord("U"))
        gc = np.add.reduceat(gc_mask.astype(np.int64), starts).astype(float)
        canonical = np.add.reduceat(canonical_mask.astype(np.int64), starts).astype(float)
        if (canonical == 0).any():
            raise ValueError(f"sequence in {column} has no canonical nucleotide")
        name = "" if len(columns) == 1 else column + ":"
        out[name + "gc"] = gc / canonical
        out[name + "length"] = np.log10(length.astype(float))
    return pd.DataFrame(out, index=rows.index)
