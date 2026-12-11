"""Adapter for pythia_bp_encoder: a training-free base-pairing baseline.

Not a foundation model and no weights: the FixedDilatedConv layer of Pythia
(Goodarzi lab), used alone. Its kernels are filled at construction from fixed
Watson-Crick and wobble pair scores, so the output at position i scores the
pairing potential between two nucleotides one stem span apart around i, for
each pair type, span and bulge offset. A model that barely beats it on a
structure task mostly encodes base-pairing potential.

Input: uppercased, T read as U, one-hot over A, C, G, U; any other letter
(N, -) is an all-zero column. No length limit. The layer has no padding, so the
one-hot is padded with half the kernel width on each side and the output
cropped back to the sequence length, as Pythia's `_run_fd` does.

Output: `nucleotide` level, one float16 vector per nucleotide (the layer's
channels); `sequence` level, the float32 mean over the sequence's positions.
Sequences are run one at a time, so no output depends on the batch.

The adapter runs in this folder's environment. It subclasses BaseAdapter from
adapter_base, which reads the sequences in ADAPTER_INPUT and writes one
layer_<n>/embeddings.npz per layer to ADAPTER_OUT, as the contract in
models/README.md says. It stops on an unknown variant or level, on a layer
(there are none) and on an empty sequence.
"""

import sys

import numpy as np
import torch
import torch.nn.functional as F
from adapter_base import BaseAdapter

# The layer's parameters per variant. With the pinned code below they fix the
# output exactly. binarize_fd stays False: its forward takes a max over the
# batch dimension, so a sequence's output would depend on its batch.
VARIANTS = {
    "default": {"dil_start": 5, "dil_end": 24, "bulge_size": 2},
    "long": {"dil_start": 2, "dil_end": 48, "bulge_size": 2},
}
ONE_HOT = {"A": 0, "C": 1, "G": 2, "U": 3, "T": 3}


# ---------------------------------------------------------------------------
# FixedDilatedConv, copied from Pythia without changes to its logic:
# https://github.com/goodarzilab/pythia, commit
# f0d80550185bc93761214c63ed6e77e654197d6a,
# src/pythia/models/fixed_dilated_conv.py (SHA-256 da7fbd9a7e6a...de7d).
# Code unchanged; the Parameters section of the docstring and the inline
# comments are shortened. The original file has no header, so the notice is
# that of the repository's LICENSE.
#
# MIT License
#
# Copyright (c) 2026 Mehran Karimzadeh
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# ---------------------------------------------------------------------------

from typing import List, Tuple  # noqa: E402

import torch.nn as nn  # noqa: E402


class FixedDilatedConv(nn.Module):
    """RNA base-pairing detector with pre-filled, frozen weights.

    For each dilation radius in [dil_start, dil_end] and each bulge variant
    the layer creates a dedicated 1-D convolution kernel that scores the
    likelihood of a Watson-Crick or wobble base pair at that distance.

    Pair weights (raw / binarized):
        A-U : 1.00 / 1   U-A : 1.25 / 1
        C-G : 1.50 / 1   G-C : 1.75 / 1
        G-U : 0.50 / 1   U-G : 0.75 / 1
    """

    def __init__(
        self,
        in_channel: int = 4,
        dil_start: int = 5,
        dil_end: int = 24,
        bulge_size: int = 2,
        trainable: bool = False,
        binarize_fd: bool = False,
    ) -> None:
        super().__init__()
        self.binarize_fd = binarize_fd
        self.in_channel = in_channel
        self.dil_start = dil_start
        self.dil_end = dil_end
        self.bulge_size = bulge_size
        self.kernel_size: int = int(dil_end - dil_start + 1) * 2
        self.mid: int = self.kernel_size // 2

        self.out_channel: int = 0
        self.weight_names: List[str] = []

        weights = self._build_weights()
        self.weights = nn.Parameter(weights)
        if not trainable:
            self.weights.requires_grad_(False)

    def _build_weights(self) -> torch.Tensor:
        """Construct and return the weight tensor with pair-specific kernels."""
        A, C, G, U = 0, 1, 2, 3

        if self.binarize_fd:
            weight_codes: List[Tuple[int, int, float]] = [
                (A, U, 1.0),
                (U, A, 1.0),
                (C, G, 1.0),
                (G, C, 1.0),
                (G, U, 1.0),
                (U, G, 1.0),
            ]
        else:
            weight_codes = [
                (A, U, 1.00),
                (U, A, 1.25),
                (C, G, 1.50),
                (G, C, 1.75),
                (G, U, 0.50),
                (U, G, 0.75),
            ]

        max_kernels = len(weight_codes) * (self.dil_end - self.dil_start + 1) * (
            self.bulge_size * 2 + 1
        )
        buf = torch.zeros(max_kernels, self.in_channel, self.kernel_size)
        kernel_idx = 0
        names: List[str] = []

        for nuc1, nuc2, adweight in weight_codes:
            for dil in range(self.dil_start, self.dil_end + 1):
                part_1 = round(dil / 2)
                part_2 = dil - part_1 + 1
                for each_bulge in range(1, self.bulge_size + 1):
                    if each_bulge == 1:
                        bulge_offsets = [-1, 0, 1]
                    else:
                        bulge_offsets = [-each_bulge, each_bulge]

                    for bulge in bulge_offsets:
                        idx_pair = np.array(
                            [
                                int(self.kernel_size / 2) - part_1,
                                int(self.kernel_size / 2) + part_2,
                            ]
                        )
                        if bulge > 0:
                            idx_pair[idx_pair > self.mid] += bulge
                        elif bulge < 0:
                            idx_pair[idx_pair < self.mid] -= bulge

                        idx_pair = idx_pair[idx_pair < self.kernel_size]
                        idx_pair = idx_pair[idx_pair > 0]

                        idx_zero = np.setdiff1d(
                            np.arange(self.kernel_size), idx_pair
                        )
                        buf[kernel_idx, :, idx_zero] = 0.0
                        if len(idx_pair) >= 1:
                            buf[kernel_idx, nuc1, idx_pair[0]] = adweight
                        if len(idx_pair) >= 2:
                            buf[kernel_idx, nuc2, idx_pair[-1]] = adweight

                        names.append(f"{nuc1}_{nuc2} dil {dil} bulge {bulge}")
                        kernel_idx += 1

        self.out_channel = kernel_idx
        self.weight_names = names
        return buf[:kernel_idx].clone()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = nn.functional.conv1d(x, self.weights)
        if self.binarize_fd:
            out_max = out.amax(dim=0, keepdim=True)
            out = (out >= out_max).float() * (out > 0).float()
        return out


# ---------------------------------------------------------------------------
# End of the copied code.
# ---------------------------------------------------------------------------


def one_hot(sequence):
    """(1, 4, L): A, C, G, U channels; T is U, case is ignored, others are zero."""
    x = np.zeros((4, len(sequence)), dtype=np.float32)
    for i, letter in enumerate(sequence.upper()):
        code = ONE_HOT.get(letter)
        if code is not None:
            x[code, i] = 1.0
    return torch.from_numpy(x)[None]


def run_layer(layer, x):
    """The layer on x, padded by half the kernel each side and cropped to L,
    as Pythia's _run_fd does: (L, channels)."""
    length = x.shape[2]
    pad = layer.kernel_size // 2
    out = layer(F.pad(x, (pad, pad)))
    if out.shape[2] > length:
        start = (out.shape[2] - length) // 2
        out = out[:, :, start:start + length]
    elif out.shape[2] < length:
        out = F.pad(out, (0, length - out.shape[2]))
    return out[0].T


class PythiaBPEncoder(BaseAdapter):
    def __init__(self):
        super().__init__()  # reads the ADAPTER_* settings; ADAPTER_DEVICE is ignored

        if self.level not in ["sequence", "nucleotide"]:
            sys.exit(f"Level {self.level} is not supported: only sequence and nucleotide")
        if self.variant not in VARIANTS:
            sys.exit(f"Unknown variant {self.variant}: only {', '.join(VARIANTS)}")
        # One fixed convolution: there is no layer to choose. The runner passes
        # -1 for a model without layers.
        if self.layers != [-1]:
            sys.exit(f"Layers {self.layers}: pythia_bp_encoder has no layers")

    def process_data(self):
        # The sequences stay as they are: one_hot() ignores case and reads T as
        # U, and the base class needs their lengths unchanged.
        empty = self.df["sequence"].isna() | (self.df["sequence"] == "")
        if empty.any():
            sys.exit(f"{int(empty.sum())} empty sequences "
                     f"(first: id {self.df.loc[empty, 'id'].iloc[0]})")

    def embed_data(self):
        torch.set_grad_enabled(False)
        layer = FixedDilatedConv(**VARIANTS[self.variant]).eval()
        # One sequence at a time, so ADAPTER_BATCH_SIZE has nothing to set.
        per_sequence = []
        for sequence in self.df["sequence"]:
            vectors = run_layer(layer, one_hot(sequence)).numpy()  # (L, channels)
            per_sequence.append(vectors.mean(axis=0) if self.level == "sequence" else vectors)
        self.embeddings = {None: per_sequence}  # no layers: one entry, saved as layer_none/
        
if __name__ == "__main__":
    PythiaBPEncoder().run()
