# BiRNA-BERT

## Source

- Paper: https://doi.org/10.1038/s42003-025-08982-0
- Code: https://zenodo.org/records/16878234
- Weights: https://huggingface.co/buetnlpbio/birna-bert (commit hash: 35bceaf6bae841d407d27e74e1ce2afe11f0bda6). The model's code (`bert_layers.py`, MosaicBERT with ALiBi) is in the same repository and pinned to the same commit.
- Tokenizer: https://huggingface.co/buetnlpbio/birna-tokenizer (commit hash: ece995c534e2ac7c1cc9e74da3285502593d246a)

These are the weights of the authors' Hugging Face collection (July 2024),
which SPIRAL also uses. The authors' GitHub README
(https://github.com/buetnlpbio/BiRNA-BERT) now points to a later checkpoint,
`Lancelot53/birnabert-2ep` (March 2025, different weights), and suggests
re-analysing results from earlier versions. The adapter doesn't use it.

## Weight license

None stated for the weights: neither Hugging Face repository (weights or
tokenizer) declares a license, nor does the GitHub repository. Without one, no
permission to reuse the weights is granted, for commercial or any other use,
until the authors state a license. The authors' code archive on Zenodo
(https://zenodo.org/records/16878234, which holds no weights) is
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), which allows
commercial use with attribution.

## Input requirements

- Alphabet: A, C, G, T and N. The tokenizer's vocabulary has no U. The adapter
  uppercases sequences and converts U to T. It stops with an error for any
  other letter, including the IUPAC ambiguity codes other than N (R, Y, K, …),
  which the tokenizer would map to `[UNK]`, and for empty sequences.
- Maximum length: none. The model uses ALiBi instead of position embeddings, so
  it has no fixed context; the adapter builds the ALiBi tensor for the longest
  input and neither truncates nor chunks. Memory grows with the square of the
  longest sequence in a batch (in tokens), so very long sequences need a smaller
  `ADAPTER_BATCH_SIZE`.
- Tokenization: two modes of the same tokenizer and weights. `default`:
  byte-pair encoding (BPE, 4,096 tokens), one token for several nucleotides.
  `nuc`: single nucleotides, written to the tokenizer as space-separated letters.
  The tokenizer adds `[CLS]` and `[SEP]`; the adapter drops both and the padding
  from the output.
- Per-nucleotide output: yes, for both variants. `nuc`: token i is nucleotide i.
  `default`: a BPE token's vector maps back to every nucleotide it covers, found
  from the tokenizer's character offsets, so the nucleotides of one token share
  one vector.

## Environment

Create the environment with `uv run --project models/birna_bert`. It pins
`torch==2.5.1`, `transformers==4.40.2` and `tokenizers==0.19.1`: 
the model's code builds its ALiBi tensor while the
model is constructed, which fails under transformers 5. Python 3.12.

The weights are about 470 MB (117M parameters). On CUDA the adapter runs in
float16, so the weights take about 240 MB of GPU memory; the
activations depend on the batch size and the longest sequence. The default
`ADAPTER_BATCH_SIZE` is 32. On CPU it runs in float32.

## Embeddings

- **default**: available at `sequence` and `nucleotide` level.
  - Layer: the last transformer layer (12 of 12), 768 dimensions. Layer 0 is
    the input embeddings and layers 1 to 12 are the transformer blocks, so
    `ADAPTER_LAYERS` may be `-1` (the default) or `12`; the adapter stops for
    any other layer.
  - Tokenization: BPE
  - Precision: float16 on CUDA, float32 elsewhere. The output is float32 at sequence level and float16
    at nucleotide level, as the contract says.
  - Special tokens: `[CLS]`, `[SEP]` and padding are dropped.
  - Sequence level: the mean of the BPE token vectors. The tokens are averaged
    as they are, so a token covering six nucleotides counts as much as one
    covering one.
  - Nucleotide level: a BPE token's vector maps back to every nucleotide it
    covers. The tokenizer's character offsets give each token's span: a token
    covering nucleotides i to j gives its vector to each of them, so they share
    one vector. For example, a token `GAAG` at positions 5 to 8 gives the same
    vector to rows 5, 6, 7 and 8. The tokens cover every nucleotide exactly once,
    in order; the adapter stops with an error if they don't.
  - Long sequences: not truncated.
  - Alphabet: the adapter converts U to T.
- **nuc**: available at `sequence` and `nucleotide` level. The same weights,
  layer, precision, special tokens and length handling as `default`, but
  single-nucleotide tokenization: one token per
  nucleotide, which the authors offer for nucleotide-resolution embeddings.
  It gives every nucleotide its own vector instead of sharing one across a BPE
  token, at the cost of several times more tokens, and so more memory and time.
  - Sequence level: the mean of the nucleotide vectors.
  - Nucleotide level: one vector per nucleotide. Each token covers exactly one
    nucleotide, so token i's vector is nucleotide i's. The adapter stops with an
    error if a sequence's token count differs from its length.
