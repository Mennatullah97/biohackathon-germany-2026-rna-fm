# structRFM

## Source

- Paper: https://doi.org/10.1038/s41586-026-11210-2
- Code: https://github.com/heqin-zhu/structRFM
- Weights: https://huggingface.co/heqin-zhu/structRFM/tree/main
(commit hash: 5fca714bd82815c65a83d12d008a7b217ae57224)

## Weight license

[MIT license](https://github.com/heqin-zhu/structRFM/tree/master?tab=MIT-1-ov-file),
which allows for commercial use.

## Input requirements

- Alphabet: A, C, G, U and N. The adapter converts the input to upper case and
  T to U, and any other letter or symbol (such as `X` in PDB sequences) to N.
- Maximum length: 512 nt. The program will terminate if sequences are longer than 512 nt.
- Tokenization: Single nucleotides (special tokens, e.g. `[CLS]` and `[SEP]`, will be automatically added by the adapter).
- Per-nucleotide output: Yes.

## Environment

Create the environment with `uv run --project models/structrfm`.
It takes around 700 MB of GPU memory.

## Embeddings

- **`default`**: Available for `sequence` and `nucleotide` levels.
  Returns the CLS embedding per sequence at `sequence` level.
  Returns the per nucleotide embeddings at `nucleotide` level.
- **`mean`**: Available for `sequence` level only, where it returns the mean of the nucleotide
  tokens (without `[CLS]`, `[SEP]` and `[PAD]`).
