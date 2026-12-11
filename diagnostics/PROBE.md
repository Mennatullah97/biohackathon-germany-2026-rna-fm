# Probe protocol

Every diagnostic answers its question with the same kind of probe, fitted and
scored the same way. That is what makes results comparable across models,
datasets and participants. Change this file first, then the code, never the
other way round. What each diagnostic probes, and which of its numbers is the
primary one, is in [README.md](README.md).

## The probe

A probe is a linear model fitted on frozen embeddings to predict a target: the
dataset's label, or a sequence property such as GC content. It measures what an
embedding makes readily available. A more flexible probe can learn the task
from almost any input, and then says little about the model.

- **Features**: the cached `sequence`-level embedding of each row, from one
  variant of one model (see [`models/README.md`](../models/README.md)). For a
  dataset with several sequence columns, the embeddings of the columns are put
  side by side, in `seq_col` order. Each feature is standardised with the mean
  and standard deviation of the train split.
- **Rows**: every row of the split that has a label. A row without a label is
  not a valid row: the probe leaves it out, in every split, and the diagnostic
  says how many rows it left out. `n_train` and `n_test` in the output count
  the rows used.
- **Classification**: logistic regression with an L2 penalty (scikit-learn
  `LogisticRegression`, `C = 1 / alpha`), multinomial for more than two
  classes. Multi-label support would require one binary probe per label; it is
  not implemented by these commands.
- **Regression**: ridge regression (scikit-learn `Ridge`).

## Fitting

1. For each `alpha` in 10⁻³, 10⁻², …, 10⁶, fit on the train split and score on
   the validation split, with the target's primary metric. A dataset without a
   validation split uses 5-fold cross-validation on train instead, stratified
   for classification, and scores each `alpha` by its mean over the folds.
2. Keep the `alpha` that scores best, and the probe fitted on train with it.
3. Score that probe once on the test split.

Nothing is chosen on the test split. A chosen `alpha` at either end of the
grid flags a possible boundary optimum: report it and inspect validation
sensitivity. It does not by itself prove a wider grid improves the fit.

## Metrics

| Target | Primary | Also reported |
|---|---|---|
| Binary label | AUROC | AUPRC |
| Multi-class label | Macro AUROC, one class against the rest | Accuracy |
| Multi-label (planned, unsupported) | Macro AUROC over the labels | |
| Continuous label | Spearman | Pearson, R² |
| Sequence property | R² | Spearman |

For a binary label, AUPRC takes the larger of the two labels as the positive
class: 1 of 0 and 1.

## Uncertainty

- **Intervals**: 95% percentile bootstrap over the test rows, 1,000 resamples.
  A resample on which the metric is undefined (one class only) is drawn again.
- **Seed**: everything that draws random numbers (folds, resamples) uses seed
  0. Every model and baseline scored on the same test rows therefore sees the
  same resamples.
- **Differences** between two scores on the same test rows (a model against
  the baseline, the whole test split against its unleaked rows) are
  bootstrapped paired: the difference is computed on each resample.
- **Repeats**: none. With fixed folds, the fits are deterministic.

## Controls

A score means little on its own. GC content, for example, can be read from
almost any embedding, including that of an untrained model. So every
diagnostic also runs on two control embeddings, which come through the adapter
contract like any model:

- **k-mer frequencies**: an adapter with no model, [`models/kmer`](../models/kmer/).
- **Random weights**: a variant of the model's own adapter, with the
  architecture of the trained model and untrained weights.

A model's result is always reported next to its controls.

## Nucleotide-level tasks

- One probe row per nucleotide that has a label. Nucleotides without a label
  (NaN) are skipped.
- Folds and bootstrap resamples take whole sequences, because the nucleotides
  of one sequence are not independent.
- A metric is computed over all scored nucleotides of the test split together.

## Output

Each diagnostic writes one tab-separated file, `results.tsv`, with one row per
number:

| Column | What it holds |
|---|---|
| `diagnostic` | `decodability`, `residual`, `debiasing` or `leakage` |
| `collection`, `dataset`, `split_hash` | The test split the number comes from. For a difference between two datasets, the first one |
| `model`, `variant` | The adapter and its variant, or `qc_features` for the QC-feature baseline |
| `target` | `label`, or the sequence property (`gc`, `length`, …) |
| `quantity` | What the number is. [README.md](README.md) lists each diagnostic's |
| `metric` | `auroc`, `spearman`, `r2`, … |
| `value`, `ci_low`, `ci_high` | The estimate and its 95% interval |
| `alpha` | The chosen regularisation strength. Empty for a difference |
| `n_train`, `n_test` | The rows used (nucleotides, at nucleotide level) |

## Additional demonstration outputs

The commands in DEMO.md retain the scalar schema above. `groups` writes
per-group metrics separately in groups.tsv; its scalar file contains overall
scores. `describe` and `visualize` write header-only scalar files and separate
tables/plots. `structure` uses grouped training-RNA CV and whole-test-RNA
bootstrap for paired-state labels. `maps` uses a fixed, declared layer/unit,
VL1 threshold selection, and whole-RNA intervals; its metrics are micro F1 and
macro per-RNA AUPRC. For maps, n_train/n_test count RNAs.

Property decodability uses all valid sequences, independently of missing
biological labels. Constant train/test properties are skipped. The residual
comparison uses a shared finite-label mask for all predictors. Differences use
the same ordered test rows. A constant bootstrap target is rejected rather
than endlessly resampled.

Teaching model checkpoint and layer are preserved in run.json provenance.
Keep this file with results.tsv. Development subsampling is recorded and must
not be presented as a full benchmark. No diagnostic automatically searches
models/layers on the test split. Controls are separate explicit runs: absence
of control files does not create a surrogate control result.

## Extended experiment records

The default logistic iteration cap remains 1000. An explicit --max-iter raises
the numerical solver cap, is recorded, and does not change the alpha grid,
folds, metrics or test selection. Selected-fit convergence and candidate warnings
are distinct. Regression continues to use ridge.

Control comparisons pair identical ordered test IDs/targets and matching input
split records. Split-distribution distances and layout-stability statistics are
descriptive artifacts, not significance tests or biological pass/fail labels.

All-group scalar targets use label|held_out:GROUP; ArchiveII targets use
paired|held_out:FAMILY. ArchiveII excludes the outer family from both training
and validation, and discloses any training-nucleotide cap. It retains all test
nucleotides and bootstraps whole RNAs. Map head/layer selection uses VL1 macro
per-RNA AUPRC before validation threshold selection; TS is untouched.

Run records now include elapsed time and OS process peak RSS. The peak covers
the entire process, including earlier sequential work; it is not incremental
model memory. These additions do not change the shared scalar TSV columns.

## Exploratory sensitivity and paired group reports

The default alpha grid is unchanged. tuning writes train/validation curves,
never a new test score. Its explicit candidate list is exploratory; agreement
and provenance are needed before adopting a changed final protocol. Ordinary
tuning does not open test inputs. Group-held-out tuning reconstructs the
previously declared partition and excludes that group from fitting/scoring.

group_gains uses the same saved rows for paired differences within a library.
Its intervals are pointwise, not simultaneous across all groups/metrics.
Structural paired differences resample whole RNAs and verify matching
nucleotide positions/targets or map candidate counts. New structural outputs
record gold-file hashes, and known hash mismatches are rejected. New structural
records also preserve training/validation sequence hashes and nucleotide-probe
solver warnings and selected-fit convergence. Older runs do not acquire
invented historical records.

## Native single-target nucleotide protocol

`diagnostics.nucleotide` reads registered nucleotide-level task metadata and
validated native caches. Each sequence row has one list/array of numeric labels
in input nucleotide order, exactly as long as its sequence. NaN/null values are
unlabelled; an ignore code needs an explicit --ignore-label. JSON strings require
an explicit format flag. Token classification uses integer codes, with the larger
binary code positive; the recorded class order defines probability columns.

Scaling and final fitting use training nucleotides only. A declared validation
split selects alpha; otherwise five GroupKFold folds keep every RNA together.
The shared alpha grid, metrics and solver cap are unchanged. Test intervals use
1,000 whole-RNA bootstrap draws. Per-nucleotide point metrics weight longer RNAs
more; these are not macro-RNA metrics. Single-RNA test sets and overlapping RNA
IDs between splits are refused. Structural family similarity may still exist
between distinct RNA IDs and needs separate QC.

`local_window` is a genuine native nucleotide control with no weights. It is
a model adapter, distinct from `builtin_local_window`, the baseline that
`structure` and `archive` compute on their own (model `builtin_local_window`,
variant `radius2` in results.tsv; called `local_window` before 2026-12-10).
The naming of the two is provisional.
`prepare_native_structure` is a local PDB conversion demonstrating this label
contract, not an approved WP1 dataset or redistribution license. The pinned data
dependency's internal assign_sequence_ids helper is used explicitly to preserve
the same native ID convention; recheck it when upgrading that dependency.

Additional decodability metadata are explicitly selected. Numeric properties
use the property regression protocol without implicit transformation;
categorical properties use binary/multiclass metrics. Their training-derived
code order is saved, and unsupported/missing class coverage is not assigned an
invented score. Category recovery is exploratory, especially when experimental
designs differ in obvious sequence features.
