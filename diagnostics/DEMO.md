# WP3 demonstration guide

For a complete step-by-step terminal walkthrough, including setup, input
inspection, every command's outputs and troubleshooting, use
[USER_GUIDE.md](USER_GUIDE.md). This page is the shorter command catalogue.

These commands explore frozen embeddings. They do not download weights or run
foundation models. Start with one model/layer; repeat with k-mer and available
untrained counterparts. A demo is not evidence that one model wins generally.

## Environment and branch

Develop in your fork on a new feature branch based on current `main`. `origin` in Francesco's checkout is
the official repository; `fork` is his fork. Push explicitly to `fork`, never
to the official main branch. Commits and pushes are left to the contributor.

From the project repository in WSL:

```bash
uv sync --frozen --extra visualization
uv run python -m unittest discover -s tests -v
uv run python -m shared.check_structure
uv run python -m shared.smoke_test
```

`visualization` is optional for numerical diagnostics. Each model adapter keeps
its own environment. Do not reuse a Linux virtual environment from Windows.

## Two explicit input routes

**Native:** `shared.cache.load_embeddings` retains its existing split/adapter
hash checks, uses `load_dataset`, and obtains task type from dataset metadata.
Layer/pooling choices belong to the adapter's named variant.

```bash
uv run python -m diagnostics.residual kmer denbi-rna-fm planted_gc
uv run python -m diagnostics.decodability kmer denbi-rna-fm planted_gc
uv run python -m shared.report
```

**Teaching data:** `--demo-root` reads the downloaded files through the demo
repository's `config.toml`. This is a separate, explicit compatibility reader,
not an imported native cache. It verifies subset ID checksums, row alignment,
source-record identity, shape and finite values. Original `run.json` records
are copied into the output provenance. It does not recompute multi-gigabyte
embedding checksums on every invocation. Use the package manifests separately
for a complete download-integrity audit.

Teaching checkpoint/layer names also identify the representation in the TSV's
`variant`, so trained and random controls do not collapse into one result key.
Sequence probe warnings (including convergence and boundary alpha warnings)
are retained in `run.json`, as well as being printed. Inspect these before
interpreting a comparison.

For teaching sequence data, provide the exact checkpoint, layer, task type and
an output directory. Task type is never guessed from floating-point labels.
Known suspect Orthrus `body_1` through `body_5` are refused by this reader.

## First sequence example: BEACON MRL

In Bash, from the main project repository:

```bash
demo_repo=/mnt/d/wdir/biohackathon-germany-2026-rna-fm-wp3-demos-public
output_root=/mnt/d/wdir/wp3-results
common=(rnafm BEACON MeanRibosomeLoading
  --demo-root "$demo_repo" --checkpoint rnafm@91d4a46d
  --layer body_12 --task Regression)

uv run python -m diagnostics.describe "${common[@]}" \
  --out "$output_root/mrl/describe"
uv run python -m diagnostics.residual "${common[@]}" \
  --out "$output_root/mrl/residual"
uv run python -m diagnostics.decodability "${common[@]}" \
  --out "$output_root/mrl/decodability"
uv run python -m diagnostics.visualize "${common[@]}" \
  --max-points 3000 --out "$output_root/mrl/visualize"
```

For development, add `--max-rows 1200` to a command. This samples **each split**
reproducibly and marks the run as sampled. It is not a full benchmark result.
The layer reader streams bounded raw blocks and retains only one selected
float32 layer; it must still read/decompress the complete source array.
On Linux/WSL, prefix a representative command with `/usr/bin/time -v` to
measure elapsed time and maximum resident memory on your own machine.

The scripts and outputs are:

| Command | Question | Additional output |
|---|---|---|
| `describe` | What rows and properties are we analysing? | split counts, first five rows, property summaries, exact overlap |
| `residual` | Does the representation add predictive information? | ordered test predictions for three predictors |
| `decodability` | Are GC and log-length linearly accessible? | skipped constant properties in `run.json` |
| `visualize` | What metadata follows the geometry? | coordinates with IDs/metadata; PCA and UMAP PNGs |
| `groups` | Where does predictive performance vary? | subgroup scores, statuses, intervals and predictions |

Every command writes `run.json` and the standard `results.tsv`. Commands without
scalar results write a header-only file. Each run writes to a new folder of its
own inside the output directory, named after its start time, so repeating a
command keeps earlier results; `latest` points at the newest run, and commands
that read saved runs take the newest one. Use separate directories for models,
variants and seeds. The writer refuses to write into an unrelated directory.

### Read the residual comparison

`score` is reported for the embedding and the `qc_features` baseline.
`score_joint` uses both. `gain` and `gain_joint` subtract the baseline, with
paired bootstrap intervals. Predictors use exactly the same labelled rows.
Scaling and probe selection use train/validation only, following `PROBE.md`.

The baseline is `shared/qc_features.py`, the features gb-qc compares between
classes: log10 length, and the frequency of each base and each dinucleotide,
separately for every sequence column. The bases are those of the train split,
read in upper case as gb-qc reads them (U and T are not merged, and a symbol
such as N gets its own column). It is computed here, not by calling gb-qc.
MFE is not included. Dataset-specific motifs/library indicators are not silently
added to the standard baseline.

GC/length encoding is not inherently bad. A positive joint gain is predictive
evidence beyond this particular baseline, not proof of a biological mechanism.
An embedding that scores below a baseline can still add complementary signal.

### Read the linked plots

The same coordinates are coloured by label, GC, log-length and split. Choose
other metadata with `--colours label library property:gc split`. Scaling/PCA
are fitted on training data. UMAP is descriptive on the selected plotted rows,
using up to 50 train-fitted PCs, not a feature source for predictive evaluation.
Repeat with `--seed 1` or different `--neighbors`/`--min-dist` into a new output
directory to check visual stability. `--pca-only` skips UMAP. Independently
computed model projections do not have aligned axes.

## Second sequence example: Isoform and groups

```bash
isoform=(rnafm BEACON Isoform
  --demo-root "$demo_repo" --checkpoint rnafm@91d4a46d
  --layer body_12 --task Regression)
uv run python -m diagnostics.residual "${isoform[@]}" \
  --out "$output_root/isoform/residual"
uv run python -m diagnostics.decodability "${isoform[@]}" \
  --out "$output_root/isoform/decodability"
uv run python -m diagnostics.visualize "${isoform[@]}" \
  --colours label library property:gc split --out "$output_root/isoform/visualize"
uv run python -m diagnostics.groups "${isoform[@]}" \
  --group library --out "$output_root/isoform/groups"
```

Isoform is fixed-length, so length decodability is skipped. `groups` fits each
predictor once and scores test subsets, reporting small/constant/incomplete-class
groups explicitly. It does not retrain within each test subgroup.

`--held-out GROUP_VALUE` is a different experiment: pool the provided splits,
exclude that entire metadata group as test, and partition the remaining groups
into training and validation with `GroupShuffleSplit`, seed 0. It needs at
least three groups and refuses duplicate full sequences in the pooled data.
Original split/ID fields are retained and the changed evaluation is recorded.
Some group partitions cannot support every class; those fail explicitly. A
single held-out group is a case study, not a full leave-one-group-out average.

## Known-shortcut control: original versus matched

Repeat sequence diagnostics on `denbi-rna-fm/planted_gc` and its matched
counterpart. The explicit two-dataset comparison is:

```bash
uv run python -m diagnostics.debiasing rnafm denbi-rna-fm planted_gc \
  --demo-root "$demo_repo" --checkpoint rnafm@91d4a46d \
  --layer body_12 --task 'Binary classification' \
  --cleaned-dataset planted_gc_matched --out "$output_root/planted/debiasing"
```

This compares separately fitted probes and independently resamples the two test
sets. A different task/population can explain a gap; it is not causal proof.
Cleaning/matching remains a WP1 dataset recipe, not an operation hidden here.

## Sensitivity to train-test similarity

`diagnostics.leakage` accepts a TSV with `id` and `split_hash`, where every hash
is the full original test split's sequence hash. It fits the predictors once,
then scores all and unflagged test rows. Bootstrap draws are shared, taking the
unflagged subset of each whole-test draw. The run records valid draw counts.

```bash
uv run python -m diagnostics.leakage "${common[@]}" \
  --leaked-ids /path/to/validated_leaked_ids.tsv --out "$output_root/mrl/leakage"
```

`diagnostics.leakage_ids` now supports the explicit gb-qc `seq_N_test` /
`seq_N_train` format, with mandatory historical split-hash and alignment checks.
See the extended commands below. Other positional formats remain unsupported;
do not guess their indexing. Similarity and an observed score change alone do
not establish memorization. A missing suitable WP1 report is not a negative
leakage result.

## Nucleotide embeddings: PDB structures

```bash
uv run python -m diagnostics.structure rnafm wang2026 pdb_ss \
  --demo-root "$demo_repo" --checkpoint rnafm@91d4a46d --layer body_12 \
  --out "$output_root/pdb/nucleotide"
```

This explicitly uses VL1 as the probe-training set, with grouped 5-fold CV on
whole RNAs to choose regularization; TS is evaluation. Paired/unpaired labels
come from the gold base pairs; unresolved nucleotides are skipped. A local
five-nucleotide one-hot window is a separate baseline. It is not the pooled
k-mer-frequency baseline. Intervals bootstrap whole test RNAs. Outputs include
per-nucleotide probabilities grouped by RNA. Comparing trained and untrained
weights requires separate runs with their actual checkpoint names.

## Pair maps: PDB structures

```bash
uv run python -m diagnostics.maps rnafm wang2026 pdb_ss \
  --demo-root "$demo_repo" --checkpoint rnafm@91d4a46d \
  --layer body_12 --unit 0 --out "$output_root/pdb/maps-head0"
```

The example's head 0 is an arbitrary declared example, **not a best head**.
Do not search test scores to select it. The command memory-maps one head at a
time, symmetrizes and applies average-product correction, and chooses a
threshold on VL1 from 101 score quantiles. Evaluation uses resolved positions,
upper triangle, separation at least four nucleotides. `--kind pair --unit N`
selects a pair channel when the source provides it.

Report micro F1 and macro per-RNA AUPRC separately. Intervals resample whole
RNAs; RNAs without positive candidate pairs have undefined AUPRC and are
excluded from that macro average. These unconstrained contact predictions are
not a full RNA folding algorithm. One example image shows gold pairs and
corrected scores. Structural pretraining overlap remains an interpretation
limitation, not something this code can infer from embeddings.

## Reporting, scope and remaining work

Use explicit paths to combine teaching outputs:

```bash
uv run python -m shared.report "$output_root/mrl/residual/results.tsv" \
  "$output_root/mrl/decodability/results.tsv" --out "$output_root/report/results.tsv"
```

The native reporter auto-discovers native result folders only. Keep model
checkpoint, layer and source run records with a combined report; TSV alone does
not carry all provenance. No large data, embeddings or generated results belong
in Git. Numerical files are reusable without an interactive dashboard.

Implemented methods are not a completed model survey. Full all-model runs,
uncapped all-family ArchiveII experiments, MFE and an interactive dashboard
remain separate work. The native nucleotide reader and explicit labelled
example are implemented below. The PDB/ArchiveII teaching commands remain a
separate route; they do not silently relabel teaching files as native caches.

## Extended commands: split differences and controls

```bash
uv run --extra visualization python -m diagnostics.splits "${common[@]}" \
  --out "$output_root/mrl/splits"
uv run --extra visualization python -m diagnostics.suite "${common[@]}" \
  --with-controls --out "$output_root/mrl/controls"
```

The split report writes shared-bin density plots, per-split statistics, KS
distribution distances and Wasserstein distances. It does not declare leakage,
or label every statistically detectable difference a problem. Classification
targets additionally receive class-count/proportion tables. Inspect the size
and biological meaning of differences, not just whether they are nonzero.

The sequence suite runs trained embeddings, `random-seed0`, and `kmer/k1-4`
sequentially. `--control MODEL CHECKPOINT LAYER` adds explicit representations.
Files must actually exist for the requested dataset; no missing control is
substituted. To develop quickly use `--max-rows 1200`; omit it for the full
splits. Each representation gets residual and decodability outputs. `summary/`
contains numerical comparisons, paired embedding-score differences, scores.png
and properties.png. Each baseline/control answers a different question: 1-4-mer
counts are a stronger sequence representation than the standard length/1-2-mer
QC baseline, and untrained weights are one particular initialization.

Existing runs can be compared without refitting:

```bash
uv run --extra visualization python -m diagnostics.compare \
  "$output_root/mrl/controls/00-rnafm/residual" \
  "$output_root/mrl/controls/01-rnafm/residual" \
  "$output_root/mrl/controls/02-kmer/residual" \
  --metric spearman --out "$output_root/mrl/comparison"
```

Paired comparisons require identical ordered IDs and targets and matching
recorded input split hashes. Different test populations are not silently
treated as paired. They quantify uncertainty over test rows conditional on the
fitted predictors, not over training samples or architecture choices.

## Projection stability and common colour scales

```bash
uv run --extra visualization python -m diagnostics.visualize "${common[@]}" \
  --max-points 3000 --seed 0 --sample-seed 0 \
  --colour-limit property:gc 0 1 --colour-limit property:length 1.3 2 \
  --out "$output_root/mrl/layout-0"
uv run --extra visualization python -m diagnostics.visualize "${common[@]}" \
  --max-points 3000 --seed 1 --sample-seed 0 \
  --colour-limit property:gc 0 1 --colour-limit property:length 1.3 2 \
  --out "$output_root/mrl/layout-1"
uv run python -m diagnostics.stability \
  "$output_root/mrl/layout-0" "$output_root/mrl/layout-1" \
  --out "$output_root/mrl/stability"
```

Sampling and randomized PCA now stay fixed when the UMAP seed changes. A
supported UMAP compatibility-layout setting is explicit rather than relying
on a changing default. The stability table compares nearest-neighbour overlap
and sampled distance-rank agreement; rotations/reflections do not invalidate
these comparisons. There is no universal threshold for biological validity.
Comparing a different number or set of points is refused. Repeating
`--colour-limit COLUMN MIN MAX` sets shared numeric colour scales across models.

## Groups: full test subsets and all held-out libraries

The groups command now writes groups.png. `--all-held-out` runs one experiment
per group, sequentially, with fresh training/validation group partitions that
exclude the outer test group. Per-case memberships, row counts, warnings and
failures are recorded. It can take much longer than one subgroup evaluation.

```bash
uv run --extra visualization python -m diagnostics.groups "${isoform[@]}" \
  --group library --out "$output_root/isoform/groups-full"
uv run --extra visualization python -m diagnostics.groups "${isoform[@]}" \
  --group library --all-held-out --max-rows 1200 \
  --out "$output_root/isoform/heldout-development"
```

The second command is a sampled demonstration. Do not mix it with the first
as though only one factor changed: the split policy and training/test rows also
change. Failed cases are explicit in experiments.tsv; a run with no successful
case fails. Scalar targets include `label|held_out:GROUP` to identify cases.

## Long-mRNA reuse

```bash
uv run python -m diagnostics.residual rnafm mRNABench mrl-sample-varying \
  --demo-root "$demo_repo" --checkpoint rnafm@91d4a46d --layer body_12 \
  --task Regression --out "$output_root/long-mrna/residual"
```

This uses the standard full-sequence baseline unchanged. The shared reporter
sequence and variable-region design must be considered when interpreting it;
long inputs alone do not demonstrate long-range reasoning. This and short MRL
are related reporter-assay settings, not independent biological validations.

## Validation-only selection of structural map heads

```bash
uv run --extra visualization python -m diagnostics.maps rnafm wang2026 pdb_ss \
  --demo-root "$demo_repo" --checkpoint rnafm@91d4a46d --select-head \
  --out "$output_root/pdb/selected-map"
```

This selects layer/head by macro per-RNA AUPRC on VL1, then selects the contact
threshold on VL1. TS is not opened during head selection. selection.tsv lists
every candidate and the chosen one. Limit cost with `--candidate-layers body_12`
or `--candidate-units 0 1 2`. Fixed-head mode still requires `--layer` and
`--unit`. Choices are not selected from test performance.

## ArchiveII: held-out-family nucleotide probes

```bash
uv run python -m diagnostics.archive rnafm wang2026 archiveii_nr \
  --demo-root "$demo_repo" --checkpoint rnafm@91d4a46d --layer body_12 \
  --held-out telomerase --max-training-nucleotides 5000 \
  --out "$output_root/archive/telomerase-development"
```

The outer family is excluded from training and validation. Remaining RNA
families form separate training/validation groups, and validation chooses the
probe alpha. `--all-families` replaces `--held-out` to repeat every case. The
default training cap is 20,000 nucleotides; `0` disables the cap. The same
sampled training positions are used by the embedding and local-window baseline;
all resolved validation/test nucleotides are retained. The cap changes training
size, is recorded, and must be disclosed. Intervals bootstrap whole RNAs.

The chosen example has only 17 held-out RNAs: inspect uncertainty. The command
streams one layer of the large cache, but its final nucleotide matrix is still
large. It does not supply an untrained counterpart when none was downloaded.

## Verified MMseqs-to-ID conversion

```bash
uv run python -m diagnostics.leakage_ids \
  --train-file /path/to/exact_train.csv.gz \
  --test-file /path/to/exact_test.csv.gz \
  --manifest /path/to/qc_summary.json --hits /path/to/mmseqs2_search_result.tsv \
  --test-side query --threshold 90 --collection COLLECTION --dataset DATASET \
  --out "$output_root/leakage/mapping"
```

The manifest must already record the train/test sequence split hashes. Both
current input hashes must match. Every reported positional hit is additionally
checked against its aligned source subsequence (including strand orientation).
Coverage must be a fraction, identity a percentage. Threshold 90 above is an
explicit example of `min(qcov,tcov)*percent_identity >= 90`, not a guessed
threshold for arbitrary external reports. Output includes leaked_ids.tsv,
mapped_hits.tsv and the report/manifest file hashes.

Pass leaked_ids.tsv to diagnostics.leakage, with `--mapping-run` pointing to
the corresponding run.json. An empty flagged-ID table is accepted only with
this verified zero-hit record. The converter does not support arbitrary
MMseqs naming schemes and refuses mismatched hashes, positions or alignments.

## Numerical convergence and performance records

`--max-iter 5000` increases the logistic solver iteration cap without changing
the protocol's alpha grid, folds, primary metric or test selection rules.
Sequence residual runs record the final selected fit's convergence separately
from warnings emitted by candidate fits. Raising the cap is not guaranteed to
resolve every numerical problem. The planted/matched validation rerun converged
without warnings at this cap; regression uses ridge and does not use this cap.

New run records include performance.elapsed_seconds and
performance.process_peak_rss_bytes. Elapsed time starts at input loading;
peak RAM is the OS high-water mark of the whole process, including imports and
earlier work in a sequential suite. It is not a per-model incremental allocation
measurement. Use separate commands or `/usr/bin/time -v` for isolated timings.

## Paired gains within experimental libraries

```bash
uv run --extra visualization python -m diagnostics.group_gains \
  "$output_root/isoform/groups-full" --out "$output_root/isoform/paired-gains"
```

This reads saved predictions and fits nothing. It computes embedding-minus-QC
and joint-minus-QC differences within each library, using paired bootstrap
draws. Inspect group_gains.tsv and gains.png. The input must be a single
subgroup/held-out experiment, not a concatenated all-held-out run. Small groups,
constant targets and missing classes have explicit statuses. Intervals are
pointwise exploratory intervals, not simultaneous confidence bands across all
libraries/metrics. New classifier group runs record the training class order;
old classifier outputs without it cannot be reconstructed safely.

Score figures from diagnostics.compare now separate absolute scores and gains
into two panels. Re-running that command regenerates figures from existing
results; no predictors need to be refitted.

## Validation-only alpha sensitivity

```bash
uv run --extra visualization python -m diagnostics.tuning "${isoform[@]}" \
  --group library --held-out Simple \
  --alphas .001 .01 .1 1 10 100 1000 10000 100000 1000000 10000000 100000000 1000000000 \
  --out "$output_root/isoform/simple-validation-sensitivity"
uv run --extra visualization python -m diagnostics.tuning kmer BEACON MeanRibosomeLoading \
  --demo-root "$demo_repo" --checkpoint k1-4 --layer kmer --task Regression \
  --alphas .000001 .00001 .0001 .001 .01 .1 1 10 100 1000 10000 100000 1000000 \
  --out "$output_root/mrl/kmer-validation-sensitivity"
```

These commands write validation_curves.tsv and validation.png. They never score
test predictions or modify the official alpha grid/results. Ordinary tuning
opens train/validation only; group-held-out tuning reconstructs the declared
group partition from pooled inputs, then excludes the held-out group before
fitting/scoring. It uses no held-out labels to choose settings. A grid endpoint
warning does not establish that expanding the grid improves the predictor.
Any change to final benchmark settings should be agreed and documented; an
already inspected test set is not a new blind evaluation.

## Structural controls in one command

```bash
uv run --extra visualization python -m diagnostics.structural_suite rnafm wang2026 pdb_ss \
  --demo-root "$demo_repo" --checkpoint rnafm@91d4a46d --layer body_12 \
  --with-untrained --out "$output_root/pdb/controls"
```

This runs trained/untrained nucleotide probes, the local-window baseline, and
validation-selected attention maps sequentially. --skip-maps explicitly limits
it to nucleotide probes. Additional --control MODEL CHECKPOINT LAYER entries
must have real downloaded files; preflight checks refuse missing inputs before
fitting. summary/ contains structural_scores.png, comparison.tsv,
paired_nucleotide.tsv and paired_maps.tsv. Differences resample whole RNAs;
maps retain micro F1 and macro per-RNA AUPRC as separate metrics. Each model's
head is chosen on validation data, never from test comparisons.

Existing structure/map run folders can be passed directly to
diagnostics.structure_compare to add paired comparisons and regenerate figures.
New structural records include the gold-file hash; differing known hashes are
refused. Older runs retain their original provenance rather than acquiring
invented historical hashes.

## Broader declared representation set

The following available MRL representations were exercised in validation:

```bash
uv run --extra visualization python -m diagnostics.suite "${common[@]}" --with-controls \
  --control utrlm UTR-LM@b77b589b body_6 \
  --control utrlm random-seed0 body_6 \
  --control orthrus_4track orthrus-4-track@1326c689 body_6 \
  --control orthrus_4track random-seed0 body_6 \
  --out "$output_root/mrl/seven-representations"
```

Layers here are declared before scoring, not selected from a model's test
curve. The Orthrus final normalized layer is used; documented suspect earlier
layers are refused for the documented trained checkpoint
`orthrus-4-track@1326c689` (both model-name aliases), not for untrained controls
or other revisions. Other revisions still require their own extraction checks. Check model-specific
extraction, pretraining overlap and initialization limits before interpreting
an architectural ranking. Only one random initialization per model is available.

## Inventory and native nucleotide-cache API

```bash
uv run python -m diagnostics.inventory --demo-root "$demo_repo" \
  --out "$output_root/inventory"
```

inventory.tsv and coverage.tsv list cached representations, splits, array
headers, layers and available metadata. This reads headers, not all embedding
values or full checksums. Header readability is not data-integrity certification
or evidence that training-data overlap is absent.

`shared.cache.load_nucleotide_embeddings(model, variant, collection, dataset,
split, seq_col=None, max_bytes=None)` now returns dataset rows, the native
float16 nucleotide matrix, and int64 offsets. It checks adapter/split validity,
IDs, lengths, shape, dtype and finite values. Multi-sequence datasets require
an explicit seq_col. An optional max_bytes limit refuses a large array before
loading it. Both valid NumPy memory orders are accepted. Compressed NPZ arrays
still need RAM; this is not an out-of-core learner.

This reader does not guess how a dataset stores per-nucleotide labels. The
explicit label convention and real native example below cover that next step.
Teaching foundation-model files remain separate. See
[DATA_CONTEXT.md](DATA_CONTEXT.md) for dataset definitions and source context.

## Native nucleotide demonstration from real PDB sequences

```bash
uv run python -m diagnostics.native_demo --demo-root "$demo_repo" \
  --data-root /mnt/d/wdir/wp3-native-data \
  --out "$output_root/pdb/native-local-window"
```

The command runs three concrete stages:

1. `prepare_native_structure` converts the 40 VL1 and 70 TS sequences and their
   gold contacts to a local `wp3-local-demo/pdb_paired` collection. Each Parquet
   row contains `id`, `row_index`, `source_id`, `sequence`, and a numeric `label`
   array. A label is 1 for paired, 0 for unpaired, or NaN for unresolved. VL1
   becomes train and TS becomes test. Metadata validates against the existing
   schema; source hashes and original IDs are retained in provenance.json.
2. `shared.embed` runs the new CPU-only `local_window` adapter in its own locked
   environment. It creates 30 float16 features per nucleotide, with native IDs
   and offsets. These are fresh local sequence features, with no learned weights.
3. `nucleotide` reads that cache through the native reader, validates label
   lengths, selects regularization with five whole-RNA training folds, and
   evaluates TS with whole-RNA bootstrap intervals. Unresolved positions are
   excluded from fitting/scoring, not from the cached sequence coordinates.

Outputs are results.tsv, run.json, nucleotide_predictions.tsv and
alpha_curve.tsv. Prediction positions are zero-based in the original sequence;
result n_train/n_test count labelled nucleotides, while run.json also records
RNA counts. The array memory guard defaults to 2 GiB per embedding file;
standardization/fitting need additional RAM. The verified local-window probe
used about 205 MiB process peak RSS and 12 seconds in this Windows environment;
these are not laptop/VM guarantees.

For another registered dataset with this convention:

```bash
export HACKATHON_DATA=/mnt/d/wdir/wp3-native-data
uv run python -m diagnostics.nucleotide local_window wp3-local-demo pdb_paired \
  --out "$output_root/pdb/native-repeat"
```

Parquet list arrays are the default. CSV labels must be JSON arrays and require
`--label-format json`; `--ignore-label -100` is available only when that sentinel
is explicitly defined by the dataset. Choose --seq-col for multiple sequence
columns and --label-col for multiple declared targets. Only single-target Token
classification, Token regression and Regression (nucleotide-level) are supported.
Multi-label tasks are not silently flattened. This is a proposed documented
target convention, not a claim that the WP1/WP2 leads have approved it.

The converter is for local diagnostics, not a released WP1 recipe. It neither
grants redistribution rights nor changes existing benchmark collections. It
only replaces a collection bearing its own provenance marker.

## Decode additional measured metadata

```bash
uv run python -m diagnostics.decodability "${isoform[@]}" \
  --categorical-property library --out "$output_root/isoform/library-decodability"
```

--categorical-property can be repeated for available complete categorical
columns, such as a library or family. --property-column accepts complete numeric
metadata without an implicit transform; it can also be repeated. Training-derived
category order and definitions are recorded. Missing values or unseen categories
raise an error; incomplete class coverage is explicitly skipped. GC/length
remain the standard properties. All valid sequences are eligible, independently
of missing biological labels. These metadata probes do not alter the standard
residual baseline. A property being decodable does not show that the biological
prediction uses it. Compare controls and colour the same metadata in visualize
using --colours library property:gc split.
