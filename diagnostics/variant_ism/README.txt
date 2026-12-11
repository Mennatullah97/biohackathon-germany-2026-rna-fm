# variant_ism

> Variant perturbation sensitivity, per-base in silico mutagenesis (ISM), and sparse-autoencoder (SAE) motif attribution for RNA foundation-model embeddings, with no masked-LM head required.

`variant_ism` tests whether embeddings from WP2 foundation models capture causal sequence perturbations. It also tests whether a mutation's effect propagates to surrounding regulatory motifs: `3' AG` splice acceptors, `5' GT` splice donors, and premature stop codons.

## Table of Contents

- [Features](#features)
- [Requirements](#requirements)
- [Quick Start](#quick-start)
- [Command-Line Reference](#command-line-reference)
  - [`benchmark_suite`](#benchmark_suite)
  - [`variant_ism`](#variant_ism-1)
- [Usage Examples](#usage-examples)
- [How It Works](#how-it-works)
- [Dataset Requirements](#dataset-requirements)
- [Outputs](#outputs)
- [Benchmark Results](#benchmark-results)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)

## Features

- **Zero-shot WT-vs-mutant shifts**: L2 and cosine distance between wild-type and mutant embeddings, correlated (Spearman and Pearson) with the absolute experimental effect `|Δ label|`.
- **Two embedding levels**:
  - `sequence`: one vector per sequence.
  - `nucleotide`: per-position embeddings, decomposed into the mutated base, flanking context, and all positions.
- **Exon-grouped block bootstrap**: 95% confidence intervals (1000 resamples) that resample whole exons or assays, so correlated variants are not treated as independent (Issue #103).
- **Automatic WT reference construction**: if a dataset has no reference rows, `augment_with_wt_column` embeds the unique WT sequences itself.
- **Exhaustive per-base ISM**: `3 × L` single-nucleotide substitutions per reference, run through the `ADAPTER_*` contract.
- **TopK SAE motif attribution**: trains a sparse autoencoder on nucleotide embeddings and reports splice-site and stop-codon enrichment plus metagene tracks.
- **Multi-model benchmark CLI**: caching, diagnostics, SAE, and publication-ready figures in one command.
- **Cache-aware**: embeddings are located through `shared.cache` (`BaseAdapter` #106, `layer_<n>` layout #116) and are only recomputed when missing.

## Requirements

- Run from the repository root, with [`uv`](https://docs.astral.sh/uv/) installed.
- Model adapters under `models/<name>/adapter.py` that follow the `BaseAdapter` contract (#106). `variant_ism` calls them through the `ADAPTER_INPUT`, `ADAPTER_OUT`, `ADAPTER_VARIANT`, `ADAPTER_LEVEL`, and `ADAPTER_DEVICE` environment variables.
- A dataset built with `shared.build` and registered in `shared.data.get_dataset_info()`.
- Python packages: `numpy`, `pandas`, `scipy`, plus `torch` and `matplotlib` for `benchmark_suite`. If they are not in the project environment, add `--with torch --with matplotlib` to `uv run`.

## Quick Start

```bash
# Single model, single dataset: sequence-level shifts
uv run python -m diagnostics.variant_ism.variant_ism rna-fm denbi-rna-fm vexseq_psi --level sequence

# Full multi-model benchmark with SAE splice-site tracks and figures
uv run python -m diagnostics.variant_ism.benchmark_suite \
    --models rna-fm rinalmo \
    --datasets vexseq_psi vexseq_nmd \
    --acceptor-pos 60 --donor-offset -40 \
    --device cuda:0
```

> `python -m diagnostics.variant_ism` (no submodule) is an alias for `variant_ism.py`.

## Command-Line Reference

### `benchmark_suite`

```text
usage: benchmark_suite.py [-h] --models MODELS [MODELS ...] --datasets DATASETS [DATASETS ...]
                          [--collection COLLECTION] [--device DEVICE] [--ism-refs ISM_REFS]
                          [--acceptor-pos ACCEPTOR_POS] [--donor-offset DONOR_OFFSET]
                          [--skip-sae] [--out-dir OUT_DIR]

End-to-end multi-model WP3 benchmark, TopK SAE motif attribution, and plotting CLI
The suite is compatible with datasets like: Vex-seq (splicing/NMD) and RNAGym (DMS fitness) datasets.

options:
  -h, --help            show this help message and exit
  --models MODELS [MODELS ...]
                        Model adapter names inside models/ to evaluate (e.g., rna-fm, rinalmo, evo2, kmer).
  --datasets DATASETS [DATASETS ...]
                        Dataset names within --collection to benchmark (e.g., vexseq_psi, vexseq_nmd, rnagym).
  --collection COLLECTION
                        Dataset collection name in shared.data (default: denbi-rna-fm).
  --device DEVICE       Compute device passed to embedding extraction, e.g., 'cuda:0' or 'cpu' (default: cpu).
  --ism-refs ISM_REFS   Number of reference sequences to run full 3*L per-base ISM on; 0 skips ISM (default: 0).
  --acceptor-pos ACCEPTOR_POS
                        0-based index of the 3' AG splice acceptor site for SAE enrichment & metagene plots (default: None).
  --donor-offset DONOR_OFFSET
                        Negative offset from sequence end for the 5' GT splice donor site in SAE plots (default: None).
  --skip-sae            Skip TopK Sparse Autoencoder (SAE) training, motif enrichment, and Fig 4 splice track plotting.
  --out-dir OUT_DIR     Output directory for summary CSV tables, SAE weights, and figures (default: benchmark_exports).

Usage Examples:
  1. Run Vex-seq splicing & NMD benchmarks with splice-site SAE motif tracks:
     uv run python -m diagnostics.variant_ism.benchmark_suite --models rna-fm rinalmo --datasets vexseq_psi vexseq_nmd --acceptor-pos 60 --donor-offset -40 --device cuda:0

  2. Run RNAGym DMS fitness benchmark across multiple models (skipping SAE):
     uv run python -m diagnostics.variant_ism.benchmark_suite --models rna-fm evo2 kmer --datasets rnagym --collection rnagym --skip-sae --device cuda:0

  3. Run with per-base In Silico Mutagenesis (3*L ISM) on 5 reference sequences:
     uv run python -m diagnostics.variant_ism.benchmark_suite --models rna-fm --datasets vexseq_psi --ism-refs 5 --out-dir results/vexseq_ism
```

| Option | Required | Default | Description |
|---|---|---|---|
| `--models` | yes | | One or more adapter names (directories under `models/`). Names that don't exist are skipped; if none exist the run aborts. |
| `--datasets` | yes | | One or more dataset names within `--collection`. |
| `--collection` | no | `denbi-rna-fm` | Dataset collection in `shared.data`. |
| `--device` | no | `cpu` | Device passed to embedding extraction (e.g. `cuda:0`). |
| `--ism-refs` | no | `0` | Number of reference sequences for full `3 × L` ISM; `0` skips it. |
| `--acceptor-pos` | no | `None` | 0-based index of the `AG` acceptor dinucleotide. Enables acceptor enrichment and metagene tracks. |
| `--donor-offset` | no | `None` | Negative offset (from sequence end) of the `GT` donor dinucleotide. Enables donor enrichment and metagene tracks. |
| `--skip-sae` | no | off | Skip SAE training, motif enrichment, and Fig. 4. |
| `--out-dir` | no | `benchmark_exports` | Output directory for tables, SAE weights, and figures. |

### `variant_ism`

```text
python -m diagnostics.variant_ism.variant_ism MODEL COLLECTION DATASET
       [--variant VARIANT] [--level {sequence,nucleotide}] [--device DEVICE]
       [--ism-refs N] [--export-csv PATH]
```

| Argument | Default | Description |
|---|---|---|
| `MODEL` | | Adapter name in `models/`. |
| `COLLECTION` | | Dataset collection (e.g. `denbi-rna-fm`). |
| `DATASET` | | Dataset name (e.g. `vexseq_psi`, `vexseq_nmd`). |
| `--variant` | `default` | Model variant. |
| `--level` | `sequence` | `sequence` or `nucleotide` embeddings. |
| `--device` | `cpu` | Device used if WT references must be embedded. |
| `--ism-refs` | `0` | Reference sequences for `3 × L` ISM (`0` skips). |
| `--export-csv` | `None` | Also write the results table to this path. |

## Usage Examples

**1. Vex-seq splicing and NMD, with splice-site SAE tracks**

```bash
uv run python -m diagnostics.variant_ism.benchmark_suite \
    --models rna-fm rinalmo \
    --datasets vexseq_psi vexseq_nmd \
    --acceptor-pos 60 --donor-offset -40 \
    --device cuda:0
```

**2. RNAGym DMS fitness across models (no SAE)**

```bash
uv run python -m diagnostics.variant_ism.benchmark_suite \
    --models rna-fm evo2 kmer \
    --datasets rnagym --collection rnagym \
    --skip-sae --device cuda:0
```

**3. Per-base ISM (`3 × L`) on 5 reference sequences**

```bash
uv run python -m diagnostics.variant_ism.benchmark_suite \
    --models rna-fm \
    --datasets vexseq_psi \
    --ism-refs 5 \
    --out-dir results/vexseq_ism
```

**4. RNAGym splicing fitness** (adjust `--collection` to match your registry)

```bash
uv run python -m diagnostics.variant_ism.benchmark_suite \
    --models rna-fm rinalmo kmer \
    --datasets rnagym_splicing_fitness --collection rnagym \
    --skip-sae --device cuda:0
```

**5. Single model, one level at a time**

```bash
uv run python -m diagnostics.variant_ism.variant_ism rna-fm denbi-rna-fm vexseq_psi --level sequence
uv run python -m diagnostics.variant_ism.variant_ism rna-fm denbi-rna-fm vexseq_psi --level nucleotide
```

**6. Regenerate the cross-model report only**

```bash
uv run python -m shared.report
```

> Omit `--acceptor-pos` and `--donor-offset` for datasets without fixed splice-site coordinates. Those SAE tracks are then skipped.

## How It Works

1. **Embedding cache.** For each `model × dataset × level`, `benchmark_suite` looks for cached test embeddings via `shared.cache.entry_path`, using the layer from `resolve_layer(model, "default", -1)` (the `layer_<n>` layout, #116). Missing caches are built with `python -m shared.embed`. The `kmer` model only runs at `sequence` level.
2. **WT reference resolution.** `variant_ism` pairs every variant with the WT reference of its group (`exon`, `exon_id`, `group`, `gene_exon`, `assay`, or `dms_id`).
   - If the test split already contains references (`construct_type == "reference"`, or `ref`/`wt` in `id`), they are used directly.
   - Otherwise, if a WT column exists (`wt_sequence`, `wt_seq`, or `reference_sequence`), `augment_with_wt_column` embeds one WT per group through the adapter and appends it as `__wt_ref__<group>` with `construct_type = "reference"`. Existing rows are tagged `variant`.
   - If there is no WT column or no grouping column, no references are added and pairing will fail with a clear error.
3. **Shift metrics.** For each (WT, mutant) pair:

   | Level | Quantity | Meaning |
   |---|---|---|
   | `sequence` | `zero_shot_l2_shift` | `‖h(mut) − h(wt)‖₂` |
   | `sequence` | `zero_shot_cosine_shift` | `1 − cos(h(mut), h(wt))` |
   | `nucleotide` | `nt_mutated_pos_{l2,cosine}` | Mean shift at mutated positions |
   | `nucleotide` | `nt_flanking_context_{l2,cosine}` | Mean shift at all other positions |
   | `nucleotide` | `nt_all_positions_{l2,cosine}` | Mean shift across the whole sequence |

   Each is correlated with `|Δ label|` (variant label minus WT label) using Spearman and Pearson. Nucleotide-level pairing keeps only equal-length substitutions.
4. **Exon-grouped bootstrap.** Confidence intervals come from 1000 resamples of whole groups (seed 42), reporting the 2.5th and 97.5th percentiles.
5. **Per-base ISM** (`--ism-refs N`). For each of the first `N` references, every position is mutated to the 3 alternative bases. The profile is the mean `L2` shift per position, stored as `ism_<group>` arrays in `wt_mut_ism.npz`.
6. **SAE motif attribution** (unless `--skip-sae`; nucleotide caches only, `kmer` excluded):
   - Trains a TopK SAE per model: `k = 32`, hidden size = 4 × embedding dim, 8 epochs, Adam (lr 1e-3), batch 2048, z-scored inputs, unit-norm decoder columns, seed 42.
   - Enrichment is the mean activation at motif positions divided by the mean elsewhere, taking the best feature. Motifs are the `AG` acceptor, the `GT` donor, and `TAA`/`TAG`/`TGA` in any frame.
   - Metagene tracks (±15 nt, reference rows only) are max-normalized and plotted in Fig. 4.

## Dataset Requirements

1. **Registered metadata.** The dataset was built with `shared.build` and has valid `seq_col`, `label_col`, and `major_version` in `shared.data.get_dataset_info()`.
2. **Grouping column.** The test split has one of `exon`, `exon_id`, `group`, `gene_exon`, `assay`, or `dms_id`, used for pairing and block bootstrapping.
3. **WT reference link.** One of:
   - `construct_type == "reference"` rows;
   - `ref`/`wt` in `id`;
   - a WT column (`wt_sequence`, `wt_seq`, `reference_sequence`) so references can be generated.
4. **Label semantics.** `|Δ label|` is `label(variant) − label(WT)`. For auto-generated references the WT label is set to `0.0`, so labels must already be effects relative to WT (as in DMS fitness). For absolute readouts such as PSI, supply real reference rows.
5. **Equal-length SNVs** (`--level nucleotide`). Variants with `len(wt) ≠ len(mut)` are dropped.
6. **SAE metagene tracks.** Need `construct_type == "reference"` in the dataset's test split and nucleotide-level caches.

## Outputs

Per model, level, and dataset (`python -m shared.report` aggregates these automatically):

```text
data/results/variant_ism_<level>/<model>/<variant>/<collection>/<dataset>/
├── results.tsv            # metrics with exon-grouped 95% CIs
├── results.csv
├── paired_wt_vs_mut.csv   # per-variant shifts and experimental Δ label
├── wt_mut_ism.npz         # embeddings, shifts, and per-base ISM profiles
└── run.json               # provenance: git commit, dirty flag, counts, timestamps
```

From `benchmark_suite` (`--out-dir`, default `benchmark_exports/`):

```text
benchmark_exports/
├── multimodel_variant_ism_comparison.csv   # all models × datasets × levels
├── multimodel_sae_enrichment.csv           # SAE motif enrichment (if SAE enabled)
├── <model>_sae.pt                          # trained SAE weights + normalization stats
├── fig1_multimodel_sequence_shifts.png     # L2 vs. cosine Spearman ρ with CIs
├── fig2_multimodel_nucleotide_regions.png  # mutated base vs. flanking vs. all
├── fig3_wt_vs_mut_scatter_grid.png         # shift vs. |Δ label| with decile medians
└── fig4_sae_splice_tracks_<dataset>.png    # acceptor/donor SAE metagene tracks
```

## Benchmark Results

All correlations are Spearman ρ between the zero-shot embedding shift and the absolute experimental effect `|Δ label|`. Confidence intervals are exon-grouped block-bootstrap 95% CIs (1000 resamples). Full numbers (CIs, Pearson r, `n`) are in each run's `results.tsv`.

### Using Vex-seq-PSI, benchmarking 7 different models

Spearman ρ between zero-shot shift and `|Δ label|` (exon-grouped 95% CI).

Sequence-level L2 shift on `vexseq_psi` (n = 1,098 variant–WT pairs):

| Model | Spearman ρ (L2 shift) |
|---|---|
| `rnaelectra` | 0.1304 |
| `rna_fm` | 0.0079 |
| `plantrna_fm` | 0.0065 |
| `pythia_bp_encoder` | −0.0242 |
| `kmer` | −0.0357 |
| `birna_bert` | −0.0475 |
| `structrfm` | −0.0819 |

![Zero-shot L2 shift vs. experimental |Δ label| on vexseq_psi for 7 models](figures/fig3_vexseq_psi_wt_vs_mut_scatter_grid.png)

*`fig3_wt_vs_mut_scatter_grid.png`: each point is one variant; the black line shows decile medians of `|Δ label|` across L2-shift bins. Panel titles give the point-estimate ρ (identical to `value` in `results.tsv`); CIs are in `results.tsv`.*

- Zero-shot shift magnitude is a weak predictor of effect size on `vexseq_psi`. The best model, `rnaelectra`, reaches ρ = 0.130, and the others are near zero or slightly negative.
- The decile-median curves are essentially flat for every model.
- `pythia_bp_encoder` and `kmer` give quantized shifts (vertical stripes), so they separate variants into only a few shift levels.

#### SAE motif enrichment (Vex-seq-PSI)

![SAE metagene tracks around the 3' AG acceptor and 5' GT donor on vexseq_psi](figures/fig4_vexseq_psi_sae_splice_tracks.png)

*`fig4_sae_splice_tracks_vexseq_psi.png`: mean activation of the top motif-enriched SAE feature in a ±15 nt window around the acceptor (left) and donor (right), averaged over reference sequences and max-normalized. `kmer` is excluded because it has no nucleotide-level embeddings.*

- Most models show a sharp, single-position peak at or next to the motif.
- `birna_bert` shows a broad, plateaued profile.
- A flat track means the selected feature never fires within the ±15 nt window of the reference sequences.

### Using both Vex-seq-PSI and Vex-seq-NMD, benchmarking RNAelectra, RNA-FM, StructRFM

Spearman ρ between zero-shot shift and `|Δ label|` (exon-grouped 95% CI).

Nucleotide-level L2 shift, decomposed by region:

| Dataset | Model | Mutated base | Flanking context | All positions |
|---|---|---|---|---|
| `vexseq_psi` | `rnaelectra` | 0.033 | 0.156 | 0.143 |
| `vexseq_psi` | `rna_fm` | −0.101 | 0.053 | 0.051 |
| `vexseq_psi` | `structrfm` | −0.004 | 0.024 | 0.024 |
| `vexseq_nmd` | `rnaelectra` | 0.098 | 0.102 | 0.115 |
| `vexseq_nmd` | `rna_fm` | −0.100 | −0.028 | −0.031 |
| `vexseq_nmd` | `structrfm` | −0.137 | −0.037 | −0.041 |

- `rnaelectra` is the only model with positive correlations on both datasets. On PSI the flanking-context and all-positions intervals exclude zero, and the flanking effect (0.156) is much larger than the mutated-base effect (0.033). This is consistent with mutational effects propagating to neighboring positions.
- `rna_fm` and `structrfm` are near zero, and their mutated-base correlations are negative on both datasets.

#### SAE motif enrichment

Maximum enrichment of a single SAE feature at each motif (mean activation at motif positions ÷ mean activation elsewhere):

| Model | Embedding dim | SAE hidden dim | Dataset | 3′ AG | 5′ GT | Stop codon |
|---|---|---|---|---|---|---|
| `rnaelectra` | 512 | 2048 | `vexseq_psi` | 325.28 | 207.05 | 232.31 |
| `rnaelectra` | 512 | 2048 | `vexseq_nmd` | 404.25 | 999.32 | 255.91 |
| `rna_fm` | 640 | 2560 | `vexseq_psi` | 1528.80 | 10.49 | 90.40 |
| `rna_fm` | 640 | 2560 | `vexseq_nmd` | 1685.13 | 10.41 | 65.65 |
| `structrfm` | 768 | 3072 | `vexseq_psi` | 3055.29 | 1539.60 | 1516.31 |
| `structrfm` | 768 | 3072 | `vexseq_nmd` | 3367.70 | 1697.03 | 1670.35 |

> **Note:** The denominator includes a `1e-6` stabilizer, and the maximum is taken over all SAE features. Values in the hundreds or thousands therefore indicate near-zero background activation and should not be read as calibrated fold-changes. Compare them within a model across motifs, not across models.

### Using RNAGym splicing fitness, benchmarking RNAelectra, RNA-FM, StructRFM

Spearman ρ between zero-shot shift and `|Δ label|` (exon-grouped 95% CI).

| Model | Spearman ρ (L2 shift) | Spearman ρ (cosine shift) |
|---|---|---|
| `rna_fm` | 0.241 | 0.247 |
| `structrfm` | 0.029 | 0.029 |
| `kmer` (baseline) | 0.006 | 0.027 |
| `rnaelectra` | −0.093 | −0.094 |

- `rna_fm` has the highest point estimates, but its CI spans zero.
- `rnaelectra` is slightly negative, and `structrfm` and `kmer` are indistinguishable from zero.
- Model rankings do not transfer between datasets. `rnaelectra` is the best model on Vex-seq and the worst on RNAGym, and `rna_fm` shows the reverse.




## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `None of [...] exist in models/` | Model names must match directory names under `models/` (e.g. `rna-fm` vs. `rna_fm`). |
| `no cached <level> test embeddings found` | Run `python -m shared.embed <model> <collection> <dataset> --level <level>` (done automatically by `benchmark_suite`). |
| `Dataset test split lacks a grouping column` | Add `exon`, `exon_id`, `group`, `gene_exon`, `assay`, or `dms_id` to the dataset. |
| `Adapter <model> failed ...` | Check that the adapter's own `uv` project environment resolves and that the device is available. |
| No Fig. 4 for a model | The SAE needs nucleotide caches. Check that `--acceptor-pos`/`--donor-offset` are set and the split has `construct_type` reference rows. |
| Slow `--ism-refs` | ISM issues `3 × L + 1` adapter embeddings per reference. Start with a small `N`. |

## Limitations

- Metrics are correlational: they show that embedding shifts track experimental effect sizes, not that the model has learned a mechanism.
- SAE enrichment is a descriptive statistic on a single fixed 2-nt site (`--acceptor-pos`, `--donor-offset`), so all sequences in a dataset must share that coordinate.
- Results are for the last layer of the `default` variant when run through `benchmark_suite`. Use `variant_ism` directly for other variants.
