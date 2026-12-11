# Diagnostics

For step-by-step terminal usage, input requirements, output tables and
troubleshooting, start with the [WP3 user manual](USER_GUIDE.md).
[DEMO.md](DEMO.md) is the shorter command catalogue and
[PROBE.md](PROBE.md) specifies the numerical protocol.

What did the model learn? Native diagnostics read cached embeddings, never a model
directly, and read data through `load_dataset`. The explicit teaching-data
reader in DEMO.md preserves its source records separately. All of them fit and score
their probes as [PROBE.md](PROBE.md) says, and write their numbers in its
output format.

In code, `load_embeddings` in [`shared/cache.py`](../shared/cache.py) gives the
rows of a split and their cached embeddings. `probe`, `difference`,
`result_rows` and `write_results` in [`shared/probe.py`](../shared/probe.py)
fit, compare and write.

Each diagnostic is a command, run from the repository root once
`shared.embed` has embedded the dataset. It takes the model, the collection
and the dataset (both datasets, for one that compares two):

```bash
uv run python -m diagnostics.<diagnostic> <model> <collection> <dataset> [--variant <variant>]
```

It writes `results.tsv` and `run.json` (the commit, whether the code had
uncommitted changes, and when it ran) to
`results/<diagnostic>/<model>/<variant>/<collection>/<dataset>/` under the data
root, each run in a new folder of its own named after its start time
(`.../<dataset>/20261209-181530/`), so no run replaces an earlier one;
`latest` points at the newest run. A run with options that make it a different
experiment (`--group`, `--held-out`, `--property-column`,
`--cleaned-dataset`, `--max-rows` and so on) writes to
`<dataset>+<options>/` instead, for example `vexseq_psi+group=exon,held_out=X/`,
so each experiment keeps its own runs. Native nucleotide runs also include
the selected sequence/label column, label format and ignored label value
when non-default, so distinct targets remain visible in the default report.
`--out` sets the experiment folder by
hand; its runs get their own folders in it the same way. `python -m shared.report` joins all of them into
`report/results.tsv` from the newest run of each experiment (`--all-runs`:
from every run), and writes a row that several files repeat (the baseline
rows of each model's residual run) once. The sequence commands now include `residual`, `decodability`, `groups`,
`debiasing`, `leakage`, `describe` and `visualize`. Explicit teaching-data
commands `structure` and `maps` cover PDB examples. See [DEMO.md](DEMO.md)
for runnable examples, output definitions and limitations.

`nucleotide` also evaluates native nucleotide caches using explicit per-sequence
label arrays and whole-RNA folds/intervals. `native_demo` demonstrates the full
registered-data -> adapter -> cache -> probe route with real PDB sequences and
the CPU-only `local_window` control. This local conversion is not a WP1 release.

## Confounder decodability

**Question.** Can GC content, length or MFE be read out of the embeddings?

- **Targets**: sequence properties of each row, corresponding to QC features:
  `gc` (GC fraction) and `length` (log10 of the length in nucleotides), and
  `mfe` once gb-qc computes it. A property that is the same for every train row
  (fixed-length windows, for example) is skipped.
- **Additional metadata**: explicitly request complete numeric columns with
  --property-column or categorical columns with --categorical-property. Their
  definitions/category order are retained; they do not replace the baseline.
- **Probe**: a regression probe from the embedding to the property, on the
  dataset's own splits.
- **Writes**: `score`. Primary: `score`, as R².
- **Reading it**: a property that almost any embedding encodes, such as GC
  content, means something only next to the controls. A high score shows that
  the property is accessible to this probe, not that a label probe uses it.

## Residual signal

**Question.** Does a model beat the baseline built from QC features alone?

- **Baseline**: the per-row features that gb-qc compares between classes:
  length, nucleotide frequencies and dinucleotide frequencies (GC content is
  their sum), plus MFE once gb-qc computes it. They go through the probe
  protocol as one more model, `qc_features`.
  [`shared/qc_features.py`](../shared/qc_features.py) computes them: log10 of
  the length, and the frequencies over the bases of the train split.
- **Probes**: label probes on the embedding, on the QC features, and on both
  side by side.
- **Writes**: `score` for the embedding and for `qc_features`, `score_joint`
  for both side by side, `gain` (the embedding's score minus the baseline's)
  and `gain_joint` (the joint score minus the baseline's), each for every
  metric of the label. Primary: `gain`. The differences are bootstrapped
  paired. The baseline's `score` rows (model `qc_features`, variant `default`)
  are written into each run's `results.tsv` next to the model's, so `compare`
  can show them side by side. `qc_features` as the model
  (`residual qc_features <collection> <dataset>`) fits the baseline alone,
  without embeddings.
- **Reading it**: a `gain` at or below zero means the embedding-only probe does not
  outperform this baseline. It may still contain complementary information. A `gain_joint` above zero means
  the embedding adds something, even where it doesn't beat the baseline on its
  own.

## Debiasing gap

**Question.** How much does a score move from the original splits to QC-cleaned
ones (matched negatives, grouped splits)?

- **Inputs**: the original dataset and its cleaned counterpart. The cleaned one
  is a dataset of its own, built by a recipe and read through `load_dataset`.
- **Probes**: label probes on each dataset, for the model and for
  `qc_features`.
- **Writes**: `score` on each dataset, and `gap` (the original score minus the
  cleaned one). The two test splits hold different rows, so each is resampled
  on its own. Primary: `gap`.
- **Reading it**: compare the model's gap with the baseline's. If the cleaning
  removed the shortcut, the baseline's gap is large, and a model with a similar
  gap is sensitive to that dataset change; this alone does not prove reliance
  on the same shortcut. Part of any gap is that the cleaned task is
  a different, often harder one.

## Leakage cost

**Question.** How much does a score move when leaked test sequences are
removed?

- **Inputs**: the test rows for which gb-qc's Data Leakage check finds a
  near-identical train sequence, at its default similarity threshold. gb-qc
  exports these hits in its split report (`mmseqs/mmseqs2_search_result.tsv`),
  but by row position, not by `id`.
- **Probe**: the label probe, fitted once, scored on the whole test split and
  on its unleaked rows.
- **Writes**: `score`, `score_unleaked`, and `cost` (the first minus the
  second, bootstrapped paired). Primary: `cost`.
- **Reading it**: a large `cost` shows sensitivity to removing flagged sequences.
  Different subset difficulty can also explain a change; it is not proof
  of memorization.

## Implemented demonstration commands

See [DEMO.md](DEMO.md) for all commands. Teaching inputs are explicitly
separate from native cache entries. MFE is not implemented. Sequence baselines
have documented ambiguity handling. Group and robustness scores describe
predictive differences; they do not prove causal reliance or memorization.

## Extended workflow

`splits` quantifies split distributions. `suite` sequentially evaluates declared
trained/control representations; `compare` plots and pairs saved results.
`stability` compares layouts on the same RNAs. `groups --all-held-out` repeats
library/group holdouts; `archive` holds out RNA families for nucleotide probes.
`maps --select-head` selects on validation data. `leakage_ids` verifies input
hashes and aligned subsequences before converting gb-qc positions to IDs.

See [DEMO.md](DEMO.md) for commands, [VALIDATION.md](VALIDATION.md) for actual
executions and [REVIEW.md](REVIEW.md) for review order and integration decisions.
[TESTING.md](TESTING.md) records the tests after the merge, with other models
and datasets. [OPEN_ISSUES.md](OPEN_ISSUES.md) lists what is still open.

## Completion utilities

`group_gains` computes paired within-library improvements from saved
predictions. `tuning` inspects validation-only alpha curves without changing the
official grid or test results. Score figures now separate absolute scores from
gains. `structural_suite` and `structure_compare` include trained/random
nucleotide/map controls with whole-RNA paired intervals. `inventory` lists
actual available teaching caches. See DATA_CONTEXT.md before giving biological
interpretations, and DEMO.md for executable examples.
