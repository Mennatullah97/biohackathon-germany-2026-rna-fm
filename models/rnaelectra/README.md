# RNAElectra

ELECTRA-style replaced-token detection encoder (discriminator only, 92,311,552 parameters) trained on 44.6M non-coding RNAs from RNAcentral releases 24.0 and 25.0.

## Source

- **Weights:** `FreakingPotato/RNAElectra` on Hugging Face, pinned commit `c3eb14b572e7` (`pytorch_model.bin`, SHA-256 `1a969702e2fa804ade947ab3c221030653a0accbf7a9d1bec72585a9a0bf44e4`), loaded natively with `transformers.AutoModel` (`trust_remote_code=False`).
- **Upstream Code:** https://github.com (commit `073f66ca5d2d`)
- **Paper:** https://doi.org
- **Pretraining Corpus:** https://doi.org

## Weight license

Apache-2.0 (commercial and academic use permitted per the Hugging Face model card metadata and text).

## Input requirements

- **Alphabet:** DNA (`A, C, G, T`). Input sequences are uppercased, `U` is mapped to `T`, and any other character (such as `N`) maps to `[UNK]` (id `1`).
- **Tokenization:** Single-nucleotide (`k = 1`). Manual tokenization prepends `[CLS]` (id `2`) with no trailing `[EOS]` token (`A = 11`, `C = 12`, `G = 13`, `T = 14`), matching `vocab.json` without executing remote code.
- **Context length:** Pretrained on `1024 nt` crops (`1025` tokens including `[CLS]`).

## Embeddings

- **`default`:** Final ModernBERT encoder layer (layer 22 of 22, `512` dimensions), dropping `[CLS]`. At sequence level, inputs longer than `1024 nt` are truncated to `1024 nt` and mean-pooled across nucleotide tokens (`float32`). At nucleotide level, sequences longer than `1024 nt` are split into non-overlapping `1024-nt` chunks so every nucleotide receives a `512`-dimensional vector (`float16`).
- **`layer_11`:** Middle encoder layer (layer 11 of 22, `512` dimensions) extracted with the same pooling and chunking rules for WP3 validation layer sweeps.
- **Interpretability note (discriminator only):** Upstream released only the ELECTRA discriminator (the 12-layer generator was not released), so masked token reconstruction probabilities are not available for this model.

## Environment

Isolated `uv` environment defined in `models/rnaelectra/pyproject.toml` and locked in `models/rnaelectra/uv.lock` (`torch >= 2.2.0`, `transformers >= 4.48.0`, `numpy >= 1.26.0`). Supports `cpu` and `cuda` via `ADAPTER_DEVICE`.
