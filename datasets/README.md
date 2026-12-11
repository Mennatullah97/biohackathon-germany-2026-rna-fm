# Dataset recipes

One folder per dataset. A recipe turns published data into a dataset in the
[`genomic-benchmarks-data`](https://github.com/genomic-benchmarks/genomic-benchmarks-data)
format.

To add one, copy `_template/` to a folder named after the dataset and fill in:

| File | What it holds |
|---|---|
| `README.md` | The task card: biological question, source, input, label, splits, metric, known confounders |
| `dataset.json` | The hand-written part of the dataset's metadata entry. The field meanings are the `description`s in [`schemas/metadata.schema.json`](../schemas/metadata.schema.json) |
| `recipe.py` | Turns the upstream files into one table per split, as [Building a dataset](#building-a-dataset) says |
| `source.json` | The upstream files that `recipe.py` reads, by URL and SHA-256 (see [Pinned downloads](#pinned-downloads)) |
| `split_hashes.json` | The `split_hash` of each split. The build step writes it on the first build; commit it (see [Pinned splits](#pinned-splits)) |

Candidates that have a task card but no recipe yet are in
[`_candidates/`](_candidates/).

`collection.json` holds the collection-level fields that every dataset here
shares.

A dataset is accepted once it passes the schema validator and has its
[`genomic-benchmarks-qc`](https://github.com/genomic-benchmarks/genomic-benchmarks-qc)
report attached.

- **Folder name**: the same as `dataset_name` in `dataset.json`.
- **Model-agnostic data**: no U/T conversion, truncation or tokenization. That
  is the model adapters' job.
- **License**: every recipe records its upstream license in `licence` in
  `dataset.json`. If the upstream license forbids redistribution, commit the
  recipe only, never data files.
- **`core_set`** in `dataset.json` is `false`. Which datasets are in the core
  set is decided in `genomic-benchmarks-data`, not here.
- **No `__init__.py` in this folder**: code runs from the repository root, and a
  `datasets` package here would shadow the Hugging Face `datasets` library.

## Building a dataset

The build step ([`shared/build.py`](../shared/build.py)) turns a recipe into a
dataset. Run it from the repository root:

```bash
uv run python -m shared.build <dataset_name>
```

Don't run `recipe.py` itself: the build step loads it by its file path. Then it:

1. Downloads each file in `source.json` into `raw_dir`, and checks its
   SHA-256. A file that is already there is checked, not downloaded again. It
   stops if a checksum differs (see [Pinned downloads](#pinned-downloads)).
2. Calls `build(raw_dir)` in `recipe.py`, which returns one pandas DataFrame
   per split in `dataset.json`, for example
   `{"train": ..., "val": ..., "test": ...}`.
3. Checks the tables against `dataset.json`: the split names, the columns
   that `seq_col` and `label_col` name, and the class codes of a
   classification task.
4. Compares each split's `split_hash` with `split_hashes.json`, and stops if
   one differs (see [Pinned splits](#pinned-splits)). If the file isn't there,
   it writes it.
5. Adds the `id` and `row_index` columns in front, with gb-data's
   `sequence_ids`.
6. Writes each split to the data root (see [Where the data goes](#where-the-data-goes))
   as gzipped CSV. A column that holds lists needs Parquet, because CSV would
   read it back as strings. The build step doesn't write Parquet yet: it stops
   on such a column.
7. Computes each split's `split_metadata` (checksums, lengths, labels) and
   writes the collection's metadata file: the fields of `collection.json`, and
   an entry for each dataset built so far, from its `dataset.json` and
   `split_metadata`. It stops if the file doesn't pass the schema. Nobody edits
   that file by hand.

A recipe:

- **Returns** the sequence and label columns under the names `dataset.json`
  gives them. Other columns, for example a gene ID, may stay. It doesn't add
  `id` or `row_index`.
- **Codes the classes** of a classification task as integers, such as 0 and
  1, and `label_categories` in `dataset.json` names each code. This is
  gb-data's format: its schema allows only numbers as labels. For a
  regression task, `label_categories` is `null`.
- **Is deterministic**: the same downloads give the same rows in the same
  order. A random split uses a seed fixed in the recipe. `split_hashes.json`
  catches a build that differs.
- **Reads its input from `raw_dir`**: the files in `source.json`, which the
  build step downloads. It downloads nothing itself, and keeps its
  intermediate files in `raw_dir`.
- **Runs in the root environment**. Add a package it needs to the root
  `pyproject.toml` with `uv add <package>`.
- **May import from `shared`**.

### Pinned downloads

Upstream files change, and some disappear. `source.json` pins each file that
the recipe reads, so that a changed file stops the build instead of changing
the dataset. It is a JSON list, with one entry per file:

| Field | What it holds |
|---|---|
| `file` | The file name in `raw_dir` |
| `url` | Where the build step downloads it |
| `sha256` | The SHA-256 of the file that the reviewed build used |
| `accessed` | The date of that download, as `YYYY-MM-DD` |
| `note` | Optional: what a person needs to know to get the file, for example that its original host is gone |

A file that the build step can't download, for example one behind a login,
goes into `raw_dir` by hand. The build step checks it like any other. A recipe
that downloads nothing, such as `planted_gc`, has an empty list.

### Pinned splits

A row's `id` is its row number
(`<collection>:<dataset>:<major_version>:<split>:<index>`). Everyone builds
the datasets on their own machine, so each build of a dataset must give the
same rows in the same order, or one `id` names different sequences on
different machines.

`split_hashes.json` holds the `split_hash` of each split from the build that
was reviewed: SHA-256 over the sequence columns, in row order, as
[`shared/split_hash.py`](../shared/split_hash.py) computes it. A build that
differs means that the upstream data or the recipe changed, and the build step
stops. The hash covers the sequences, not the labels. It isn't the SHA-256 of
the file: two machines can write the same rows to files with different bytes.

To change the rows on purpose, delete `split_hashes.json` and build again. If
the dataset is already merged, also raise `major_version` in `dataset.json`,
because its IDs are in use on other machines. Before the merge, keep
`major_version` as it is.

## Where the data goes

Data never goes into git. It sits under one data root: `data/` in the
repository, which git ignores, or the folder that the environment variable
`HACKATHON_DATA` names.

| Path under the data root | What it holds |
|---|---|
| `raw/<dataset_name>/` | The downloads of the files in `source.json`: the recipe's `raw_dir` |
| `<collection>/<dataset_name>_<split>.csv.gz` | The built splits (`.parquet` for a split with a list-valued column) |
| `<collection>/<collection>_metadata.json` | The collection's metadata, from the build step |
| `cache/` | Embeddings, as [`shared/README.md`](../shared/README.md#embedding-cache) says |
| `results/<diagnostic>/<model>/<variant>/<collection>/<dataset>[+<options>]/<start time>/` | One run of a diagnostic: its `results.tsv` and `run.json`, as [`diagnostics/README.md`](../diagnostics/README.md) says |
| `report/results.tsv` | All of the diagnostics' `results.tsv` files in one, from `python -m shared.report` |
| `qc/<dataset_name>/` | The gb-qc report, which the pull request carries as a zip |

`<collection>` is `collection` in `collection.json`. The file names follow
gb-data's own layout.

A split's `dataset_url` in the metadata is the `file://` URL that the build
step wrote the split to. `load_dataset` uses only the file name from it: it
reads the file of that name next to the metadata file, and checks its SHA-256.
So the data root can move.

### A shared data root

On a machine that several people use, such as a cluster, the data root can be
one folder for everyone: each person sets `HACKATHON_DATA` to it. Then:

- **Datasets have one writer.** A maintainer builds a dataset into the shared
  data root once its pull request is merged. For everyone else, `raw/` and
  `<collection>/` are read-only. The build gives the same rows on every
  machine, and `split_hashes.json` checks them, so the shared build is the
  reviewed one. While you work on a recipe, build it into a data root of your
  own.
- **Embeddings and results have many writers.** Anyone in the group adds
  entries to `cache/` and `results/`. Each entry is a folder of its own that
  becomes complete in one rename, and no file lists the entries, so parallel
  runs don't get in each other's way. A diagnostic checks an entry's
  `split_hash` and `adapter_hash` when it reads it, and refuses a stale one.
- **Permissions**: the folders belong to one Unix group and have the setgid
  bit, and everyone writes with `umask 002`. Otherwise nobody can replace an
  entry that someone else wrote.

The build step locks the collection's folder while it writes, so two builds
at the same time don't lose each other's entry in the metadata file.
