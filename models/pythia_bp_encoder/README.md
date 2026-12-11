# pythia_bp_encoder

A training-free base-pairing baseline, not a foundation model: the
`FixedDilatedConv` layer of Pythia used alone. Its kernels are built from fixed
Watson-Crick and wobble pairing scores, so it gives a structure-only reference
next to the models. If a foundation model barely beats it on a structure task,
that model mostly encodes base-pairing potential. It runs next to the models
like the [k-mer control](../kmer/).

## Source

- Paper: Karimzadeh et al., bioRxiv preprint,
  https://doi.org/10.64898/2026.10.12.758580 (v2, 2026-10-29, CC BY). Pythia
  is one part of its protein-RNA binding atlas.
- Code: https://github.com/goodarzilab/pythia, commit
  `f0d80550185bc93761214c63ed6e77e654197d6a`,
  `src/pythia/models/fixed_dilated_conv.py`. The class is copied into
  `adapter.py` with its logic unchanged. The `pythia` package is not
  installed: it pins `torch==2.5.1` and pulls in jupyter, captum and CUDA
  libraries. The copied weights were checked against the upstream file: they
  are identical for both variants.
- Weights: none. The kernels are filled when the layer is built. As the
  issue notes, Pythia publishes no trained checkpoints, and its full models (RBP classifiers,
  structure heads) would need training, so they are out of scope.

## Weight license

None: there are no weights. The copied code is MIT, copyright 2026 Mehran
Karimzadeh, from the repository's `LICENSE`. The notice is kept in
`adapter.py`, and the copy is listed in [`NOTICE`](../../NOTICE). MIT allows
commercial use.

## Input requirements

- Alphabet: one-hot over A, C, G, U. Case is ignored and T is read as U, as in
  Pythia's `_RNA_MAP`. Any other letter, such as N, becomes an all-zero
  column. An empty sequence is an error.
- Maximum length: none. The layer has no padding, so the adapter pads half the
  kernel width (20 nt at `default`, 47 at `long`) on each side and crops the
  output to the sequence length, as Pythia's `_run_fd` does.
- Tokenization: none; the output is per nucleotide.
- Per-nucleotide output: yes.

## Environment

`uv run --project models/pythia_bp_encoder` creates it from `uv.lock`: the
shared `adapter_base`, numpy and CPU-only torch, with no GPU. `ADAPTER_DEVICE`
and `ADAPTER_BATCH_SIZE` are ignored, and there are no layers, so
`model.yaml` gives no `num_layers` and any `ADAPTER_LAYERS` other than `-1`
stops the adapter. Sequences run one at a time, so no output depends on the batch. `binarize_fd` stays off: its
forward takes a maximum over the batch dimension, so batch-mates would change
each other's output. Embedding `planted_gc` (3,000 sequences of 100 to 300 nt,
all three splits) takes 10 to 20 seconds per level on a CPU.

## Embeddings

Channel `k` at position `i` is `w·(x[nuc1, i+a] + x[nuc2, i+b])` for two
positions one stem span apart around `i`, with `w` the pair score (A-U 1.00,
U-A 1.25, C-G 1.50, G-C 1.75, G-U 0.50, U-G 0.75). Channels are ordered by pair
type, then stem span, then bulge offset (-1, 0, 1, -2, 2), as the layer's
`weight_names` list them. The output scores pairing potential at each distance;
it is not a predicted structure. The README of Pythia gives a different channel
formula, `2 × (dil_end − dil_start + 1)`. The code builds 6 × spans × 5
channels, and this adapter follows the code.

- **`default`**: `dil_start` 5, `dil_end` 24, `bulge_size` 2, Pythia's setting
  for its structure models. 600 channels (6 pair types × 20 stem spans of 5 to
  24 nt × 5 bulge offsets), kernel width 40. At `nucleotide` level the adapter
  returns one 600-dim float16 vector per nucleotide. At `sequence` level it
  returns their float32 mean over the sequence's positions.
- **`long`**: `dil_start` 2, `dil_end` 48, `bulge_size` 2, Pythia's RBP setting.
  1,410 channels (6 × 47 stem spans of 2 to 48 nt × 5), kernel width 94. Use it
  where pairing over longer distances may matter. Pooling is the same as at
  `default`.
