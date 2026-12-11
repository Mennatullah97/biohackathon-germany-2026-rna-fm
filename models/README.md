# Model adapters

One folder per model. An adapter is the only place that knows about its model:
the alphabet (U or T), the context length, tokenization, and how tokens map back
to nucleotides. It runs in its own environment, reads sequences from a file and
writes their embeddings to a file. It imports nothing from this repository except
[`adapter_base`](_adapter_base/README.md), the shared code for reading the
input and writing the output, which uv installs into each model's environment. The
embedding runner in [`shared/`](../shared/) writes that input file from
`load_dataset`, starts the adapter, and puts its output in the
[embedding cache](../shared/README.md#embedding-cache).
Diagnostics read the cache and never import a model.

To add one, copy `_template/` to a folder named after the model, in lowercase
with underscores (`rinalmo`, `rna_fm`), and fill in:

| File | What it holds |
|---|---|
| `README.md` | The model card: source, weight license, input requirements, variants |
| `model.yaml` | The variants and the training data, for code to read. [`schemas/model.schema.json`](../schemas/model.schema.json) gives the fields |
| `pyproject.toml` | The model's environment |
| `adapter.py` | The adapter: a subclass of `BaseAdapter` from [`adapter_base`](_adapter_base/README.md) |
| `uv.lock` | The exact package versions. uv writes it; commit it, so that every machine runs the same environment |

- **Weight license**: the README states the license of the original weights.
  Some are non-commercial.
- **No weights in the repository**: the README says where to get them.
- **Pinned weights**: the adapter loads one fixed version of the weights, set
  in `adapter.py`: a Hugging Face commit, or a file checked against its
  checksum. The embedding cache sees a change only through the adapter's files.

## The adapter contract

The runner calls the adapter once per dataset split, sequence column and
variant, from the repository root, in the adapter's environment:

```bash
uv run --project models/<name> python models/<name>/adapter.py
```

It passes everything in environment variables. Paths are absolute.

| Variable | What it holds |
|---|---|
| `ADAPTER_INPUT` | The sequences to embed: a tab-separated file with a header and the columns `id` and `sequence` |
| `ADAPTER_OUT` | The output folder, which the runner creates. Write one `layer_<n>/embeddings.npz` per layer here (see Output) |
| `ADAPTER_VARIANT` | The variant to run, for example `default` |
| `ADAPTER_LEVEL` | `sequence` for one vector per sequence, `nucleotide` for one vector per nucleotide |
| `ADAPTER_DEVICE` | Where to run, for example `cuda` or `cpu` |
| `ADAPTER_LAYERS` | Optional. The layers to return, for example `12` or `6,12`; negative numbers count from the end. Without it, `-1`: the last layer. The model's README says what each number means |
| `ADAPTER_BATCH_SIZE` | Optional. How many sequences to embed at once. Without it, the model's own default, which its README gives |

### Input

- One row per row of the split, in the split's order. `id` is the row's
  permanent ID from `load_dataset`.
- The sequence is exactly as the dataset stores it: U or T, upper or lower
  case, possibly with `N` or other symbols. Converting it is the adapter's job.
- A dataset with several sequence columns (for example a miRNA and its target)
  gets one run per column, so each sequence is embedded on its own.

### Output

One folder per layer in `ADAPTER_LAYERS`, named after the resolved layer:
`layer_12/` for 12 or -1 in a model with 12 layers, or `layer_none/` for a
model without layers. Each holds one `embeddings.npz`, written with
`numpy.savez`, and the runner files each as its own cache entry. Get all
requested layers from one forward pass. At `nucleotide` level every requested
layer is held in memory until it is written, so on a small machine ask for
fewer layers per run. An adapter that writes a single `embeddings.npz` without
a layer folder still works when only one layer is asked for.

Each `embeddings.npz`:

| Array | `sequence` level | `nucleotide` level |
|---|---|---|
| `id` | The input's IDs, in input order, as a string array (not an object array, so that it loads without pickle) | The same |
| `embedding` | float32, shape (sequences, dimensions) | float16, shape (nucleotides, dimensions): one row per nucleotide, the sequences one after the other |
| `offset` | Not written | int64, shape (sequences + 1): the rows of sequence `i` are `offset[i]` up to `offset[i + 1]` |

- Every input row gets an embedding. The runner rejects an output whose `id`
  array differs from the input's, and one whose arrays have other dtypes
  than the table above (a float64 `embedding`, say, or an object `id` array).
- At `nucleotide` level, each sequence gets exactly as many rows as it has
  nucleotides in the input. For a k-mer or BPE model, the variant says how a
  token's vector maps back to the nucleotides it covers.
- Run the model in evaluation mode: no dropout, no gradients.
- The adapter may write logs to the same folder. The runner reads only the
  `embeddings.npz` files.

### Variants

A variant fixes every choice that changes the numbers: the layer, how token
vectors are pooled into one vector per sequence, and what happens to a
sequence longer than the model's context.

- **`default`** follows the model authors' recommendation. If they give none,
  it takes the last layer and the mean over the sequence's tokens, without
  special tokens (`CLS`, `EOS`, padding).
- **Any other variant** has a lowercase name, and says what it changes and
  why.
- **Long sequences**: the variant says whether to truncate or to chunk. At
  `nucleotide` level every nucleotide needs a vector, so only chunking works
  there.

`model.yaml` lists the variants that the adapter accepts, each with a short
description. The README describes each one under "Embeddings", `default`
first.

A variant with transformer layers also gives `num_layers`, its number of blocks. 
Layer 0 is the input embeddings, so `ADAPTER_LAYERS=-1` means layer `num_layers`, 
and the embedding cache files both under the same layer. Leave it out for models 
without layers, such as k-mer baselines.

Each variant also gives `levels`, the levels it can embed at (`[sequence]`,
`[nucleotide]` or both); the runner stops before starting the adapter for any
other level. A variant that can't return every layer from 0 to `num_layers`
lists the ones it can in `layers`, for example `[12]` for a model that gives
only its last layer; `--layers all` then means those layers, and the runner
refuses the others. WP3 code can read both with `variant_card(model, variant)`
and `available_layers(model, variant)` from `shared/cache.py`.

### Training data

A model can score well on a dataset because it saw the dataset in training.
`training_data` in `model.yaml` lists what the weights saw before this project
used them:

- `corpora`: the sequence corpora of pretraining, with the version that the
  authors used.
- `datasets`: the benchmark datasets that the weights were trained or tuned on,
  or that the authors developed the model on, as `collection/dataset_name`.
  The diagnostic report shows these (model, dataset) pairs apart from the
  others.

Take both from the paper and its supplement.

### Running an adapter by hand

An adapter can be tried on its own, without the runner (uv installs
`adapter_base` with the model's environment):

```bash
printf 'id\tsequence\nx1\tACGUACGUAC\n' > /tmp/input.tsv
mkdir -p /tmp/out
ADAPTER_INPUT=/tmp/input.tsv ADAPTER_OUT=/tmp/out ADAPTER_VARIANT=default \
ADAPTER_LEVEL=sequence ADAPTER_DEVICE=cpu \
  uv run --project models/<name> python models/<name>/adapter.py
```

### Embedding a dataset

The embedding runner embeds every split of a dataset with one adapter, and
skips the cache entries that are up to date. Run it from the repository root:

```bash
uv run python -m shared.embed <name> <collection> <dataset>
```

`--variant`, `--level` and `--device` set the variant, the level and the
device. Without them, the runner uses `default`, `sequence` and `cpu`.