# Variant Perturbation Sensitivity, Per-Base ISM & SAE Motif Attribution

Evaluates whether WP2 foundation model representations capture causal sequence perturbations and propagate mutational effects to surrounding regulatory motifs (`3' AG` splice acceptors, `5' GT` splice donors, and premature stop codons) without requiring a masked-LM head.

## Modules
- **`variant_ism.py`**: Computes zero-shot wild-type vs. mutant shifts (`L2` and `cosine` distance) with exon-grouped 95% block bootstrap confidence intervals across `sequence` and `nucleotide` caches, plus exhaustive `3 × L` per-base ISM profiles via the `ADAPTER_*` contract.
- **`benchmark_suite.py`**: Runs multi-model caching, `variant_ism`, TopK Sparse Autoencoder (SAE) training/motif enrichment, and generates cross-model comparison plots.

## Required Dataset & Metadata Checks
1. **Registered Metadata:** Dataset is built via `shared.build` with valid `seq_col`, `label_col`, and `major_version` in `shared.data.get_dataset_info()`.
2. **Grouping Column:** Test split contains an exon/assay grouping column (`exon`, `exon_id`, `group`, `gene_exon`, `assay`, or `dms_id`) for pairing and exon-grouped block bootstrapping.
3. **Wild-Type Reference Link:** Test split identifies wild-type rows via `construct_type == "reference"` or `"ref"`/`"wt"` in `id`.
4. **Equal-Length SNVs (`--level nucleotide`):** Position-aligned comparisons automatically filter to equal-length substitutions (`len(wt) == len(mut)`).

## Usage

```bash
# 1. Single-model variant perturbation diagnostic (sequence & nucleotide levels)
uv run python -m diagnostics.variant_ism.variant_ism rnaelectra denbi-rna-fm vexseq_psi --level sequence
uv run python -m diagnostics.variant_ism.variant_ism rnaelectra denbi-rna-fm vexseq_psi --level nucleotide

# 2. Multi-model benchmark + TopK SAE motif enrichment + comparison plots
# (Omit --acceptor-pos and --donor-offset on non-splicing datasets like RNAGym)
uv run --with torch --with matplotlib python -m diagnostics.variant_ism.benchmark_suite \
    --models rnaelectra rna_fm structrfm kmer \
    --datasets vexseq_psi vexseq_nmd \
    --acceptor-pos 48 --donor-offset -20 \
    --out-dir benchmark_exports
```

## Outputs
- `data/results/variant_ism_<level>/<model>/<variant>/<collection>/<dataset>/results.tsv`, `results.csv`, `paired_wt_vs_mut.csv`, `wt_mut_ism.npz`, and `run.json` (automatically aggregated by `python -m shared.report`).
