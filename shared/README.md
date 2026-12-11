# Shared code

Code that more than one part of the repository uses:

| File | What it does |
|---|---|
| `check_structure.py` | The structure check that CI runs on every pull request |
| `build.py` | The build step: `python -m shared.build <dataset>` runs a recipe, as [`datasets/README.md`](../datasets/README.md#building-a-dataset) says |
| `data.py` | The data root, and `load_dataset` and `get_dataset_info`, which read every collection through `genomic-benchmarks-data`, the one that the build step wrote to the data root included |
| `split_hash.py` | The `split_hash` of a split |
| `embed.py` | The embedding runner: `python -m shared.embed <model> <collection> <dataset>` |
| `cache.py` | The [embedding cache](#embedding-cache): `load_embeddings` gives a diagnostic the rows of a split and their embeddings |
| `probe.py` | The probe protocol of [`diagnostics/PROBE.md`](../diagnostics/PROBE.md), and `results.tsv` |
| `qc_features.py` | The QC-feature baseline of [`diagnostics/README.md`](../diagnostics/README.md#residual-signal): length, nucleotide and dinucleotide frequencies, as gb-qc compares them |
| `report.py` | The report: `python -m shared.report` joins the diagnostics' `results.tsv` files into one |
| `smoke_test.py` | The end-to-end smoke test: `planted_gc` and the k-mer control, from the recipe to the report, each stage as its command |

The embedding runner starts each model adapter in the adapter's own
environment, through the contract in [`models/README.md`](../models/README.md).
Adapters import nothing from here, so none of this code has to fit into a
model's environment. The rest needs the `genomic-benchmarks-data` package.

This is not an installable package. Run code from the repository root, for
example `uv run python -m shared.build planted_gc`, so that `shared` is
importable.

## Embedding cache

The embedding runner writes the cache, and the diagnostics read only the cache.
One entry is one adapter run: one split, one sequence column, one model, one
variant, one level and one layer. Each entry is a folder under the data root (see
[`datasets/README.md`](../datasets/README.md#where-the-data-goes)):

```
cache/<model>/<variant>/<level>/<layer>/<collection>/<dataset>/<major_version>/<split>/<seq_col>/
    embeddings.npz   the adapter's output, as the contract in models/README.md gives it
    run.json         the runner's record of the run
```

The model comes first, so that one model's embeddings can be copied or deleted
as one folder, for example the ones precomputed for a large model.

`run.json` holds:

- the nine parts of the path, under the names above: `model`, `variant`,
  `level`, `layer`, `collection`, `dataset`, `major_version`, `split` and `seq_col`
- `split_hash`: the split's, computed with [`split_hash.py`](split_hash.py)
  from the split that `load_dataset` returns
- `adapter_hash`: SHA-256 over the adapter's `adapter.py`, `pyproject.toml` and
  `uv.lock`, read one after the other. The adapter pins its weights in
  `adapter.py`, so new weights change it too
- `commit`: the repository commit, and `uncommitted_changes`: whether the
  working tree had uncommitted changes
- `device`, and `started` and `ended`: when the run started and ended, in UTC

`<layer>` is `layer_<n>`, where n is a layer that the runner's `--layers` (as
in `ADAPTER_LAYERS`, e.g. `6,12`, default -1) resolves to with `num_layers`
from the model's `model.yaml`; `--layers all` is every layer the variant can
return (`available_layers`: 0 to `num_layers`, or its `layers` list). So -1
and 12 are the same entry, `layer_12`, for a model with 12 layers. A model
without layers has `layer_none`. The runner starts the adapter once per split
and sequence column for all layers whose entry is missing or stale, and skips
the others.

There is no central manifest, because parallel runs would write to it at the
same time. To list the cache, find its `run.json` files.

- **Stale entries**: an entry is stale when its `split_hash` or `adapter_hash`
  differs from the current one. Diagnostics refuse a stale entry. The runner
  skips an entry that is up to date, and runs a stale one again.
- **Complete entries only**: the runner writes into a temporary folder and
  renames it when the run is done, so a run that crashes never looks complete.
- **Uncommitted changes** are recorded, not refused. The diagnostic report
  marks the results that come from them.
- **No labels**: the cache holds only `id` and the embeddings. Diagnostics get
  the labels from `load_dataset` and join them on `id`.
- **Levels**: `sequence` by default, and `nucleotide` only for a dataset with
  nucleotide-level labels. Those embeddings are large: about 90 GB for one
  model on RiboNN's human transcripts.

## Native nucleotide reader

`cache.load_nucleotide_embeddings` returns dataset rows, a float16 nucleotide
matrix and int64 offsets, with existing adapter/split validity checks plus
ID/length/dtype/finite-value checks. Select seq_col explicitly for multiple
sequence columns. Optional max_bytes limits allocation before reading the
matrix. Both NumPy memory orders are supported. Label interpretation remains
in the task layer; teaching data are not fabricated native cache entries.
