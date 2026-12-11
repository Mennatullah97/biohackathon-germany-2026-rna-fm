# PlantRNA-FM

## Source

- Paper: https://doi.org/10.1038/s42256-024-00946-z
- Code: https://github.com/yangheng95/PlantRNA-FM
- Weights: https://huggingface.co/yangheng/PlantRNA-FM/tree/5e7baf4e9d884f7a3ff7385b6a90dd2f63c7b1e5
  (the tokenizer, config and weights are pinned to this revision in `adapter.py`).

## Weight license

MIT License (https://opensource.org/licenses/MIT, declared by the Hugging Face
weights repository at https://huggingface.co/yangheng/PlantRNA-FM in `cardData`
and in the `Copyright` section of the model card `README.md`; there is no
standalone `LICENSE` file in the pinned repository). It allows commercial use.
The accompanying paper is licensed under CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/).

## Input requirements

- Alphabet: inputs are converted to uppercase, with U mapped to T. In the pinned
  checkpoint, `mask_token_id` is the ID of uppercase U, so U would be treated as
  a mask during token dropout. N is preserved; every character outside
  A/C/G/T/U/N (case-insensitive ASCII) is mapped to one N, preserving sequence
  length. Empty IDs/sequences and malformed rows are rejected.
- Maximum length: 1024 nucleotides per chunk, plus CLS and EOS (1026 tokens).
  Longer sequences are split into consecutive non-overlapping chunks without
  truncation, at both output levels.
- Tokenization: single nucleotide, using `EsmTokenizer`.
- Per-nucleotide output: yes, one vector per input character, in input order;
  CLS, EOS and padding are excluded.

## Environment

Python 3.12 or later is required by this adapter's environment. CPU execution
has been tested on Python 3.12. The adapter subclasses the shared BaseAdapter
and installs `adapter-base` in its own environment. Run from the repository root
with uv; it installs the locked environment and downloads the pinned weights
if needed. Prepare an input TSV with the header columns `id` and `sequence`.

```bash
ADAPTER_INPUT=/tmp/input.tsv ADAPTER_OUT=/tmp/plantrna-out \
ADAPTER_VARIANT=default ADAPTER_LEVEL=sequence ADAPTER_DEVICE=cpu \
  uv run --locked --project models/plantrna_fm python models/plantrna_fm/adapter.py
```

Set `ADAPTER_LEVEL=nucleotide` for per-nucleotide output. `ADAPTER_BATCH_SIZE`
sets the number of chunks per forward pass (positive integer, default 1).
Inference uses float32, and CPU execution uses one PyTorch thread.
Per-nucleotide output requires host memory proportional to the total number
of input nucleotides.

Set `ADAPTER_DEVICE=cuda` to request a CUDA GPU; this requires a compatible
GPU, driver and CUDA-enabled PyTorch installation. CUDA execution has not been
tested, and GPU memory requirements have not been measured.

For compatibility with Transformers 5, integer dropout fields in the original
config are converted to floats before config validation (0 becomes 0.0).
Their numeric values, `mask_token_id` and `token_dropout` are preserved.

## Embeddings

`default` uses the last encoder layer (480 dimensions), unless
`ADAPTER_LAYERS` selects another. Layer 0 is the output of the embedding module
(including mask-dropout scaling), layers 1–12 are transformer outputs, and
negative numbers count from the end (-1 = 12, -13 = 0). One layer is supported
per run; multiple or out-of-range layers are rejected. The `num_layers: 12`
declaration integrates with the existing layer-aware embedding cache.

The upstream model card exposes token hidden states without specifying a
sequence pooling method, so the adapter follows the repository's mean-pooling
fallback:

- At `sequence` level, average all nucleotide vectors, excluding special tokens,
  and write float32 embeddings of shape (sequences, 480).
- At `nucleotide` level, retain every nucleotide vector and write a concatenated
  float16 array of shape (total nucleotides, 480), with int64 offsets and string
  IDs. No input nucleotide is dropped.

Chunks are embedded independently and concatenated in sequence order. For
sequence output, the mean is taken over all nucleotide vectors, so chunks are
weighted by their lengths. Pooling occurs before float16 conversion. Chunking
loses context across chunk boundaries; it is an adapter policy, not a claim
that the model natively supports arbitrarily long sequences. No downstream
task-specific fine-tuning is performed.

The adapter writes only the embedding arrays defined by the shared contract.
