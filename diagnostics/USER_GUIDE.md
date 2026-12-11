# WP3 user manual: run the diagnostics from the terminal

This manual explains how to use the code, from opening a terminal to reading
the results. Commands use **Bash on Linux or inside WSL**. They are not
PowerShell commands. No open Python session or notebook is required.

The main workflow is:

```text
RNA sequences + measurements + existing embeddings
                |
       validate and align RNA IDs
                |
       choose an analysis below
                |
    tables, figures and a run record
```

Most examples read downloaded embeddings and attention maps. They do not run
RNA foundation models again. PCA, UMAP, small prediction probes, scores and
confidence intervals are computed locally. The native examples generate
inexpensive k-mer or local-window features, with no learned model weights.

## Contents

1. [Terms and input routes](#1-terms-and-input-routes)
2. [Open the project and prepare the environment](#2-open-the-project-and-prepare-the-environment)
3. [Obtain and check the teaching data](#3-obtain-and-check-the-teaching-data)
4. [Define reusable command arguments](#4-define-reusable-command-arguments)
5. [Try a native example without downloading embeddings](#5-try-a-native-example-without-downloading-embeddings)
6. [Describe a dataset and inspect its splits](#6-describe-a-dataset-and-inspect-its-splits)
7. [Measure predictive information beyond sequence features](#7-measure-predictive-information-beyond-sequence-features)
8. [Decode sequence properties and metadata](#8-decode-sequence-properties-and-metadata)
9. [Compare models and control representations](#9-compare-models-and-control-representations)
10. [Make linked PCA and UMAP plots](#10-make-linked-pca-and-umap-plots)
11. [Compare experimental groups and hold groups out](#11-compare-experimental-groups-and-hold-groups-out)
12. [Compare an original dataset with a matched counterpart](#12-compare-an-original-dataset-with-a-matched-counterpart)
13. [Evaluate sensitivity to train-test similarity](#13-evaluate-sensitivity-to-train-test-similarity)
14. [Reuse the workflow for long mRNAs](#14-reuse-the-workflow-for-long-mrnas)
15. [Probe nucleotide embeddings using PDB structures](#15-probe-nucleotide-embeddings-using-pdb-structures)
16. [Evaluate attention and pair maps](#16-evaluate-attention-and-pair-maps)
17. [Run and compare structural controls](#17-run-and-compare-structural-controls)
18. [Hold out RNA families in ArchiveII](#18-hold-out-rna-families-in-archiveii)
19. [Run the native nucleotide workflow](#19-run-the-native-nucleotide-workflow)
20. [Inspect regularization using validation data only](#20-inspect-regularization-using-validation-data-only)
21. [Read, combine and preserve outputs](#21-read-combine-and-preserve-outputs)
22. [Choose another dataset or representation](#22-choose-another-dataset-or-representation)
23. [Troubleshooting](#23-troubleshooting)
24. [Suggested routes through the manual](#24-suggested-routes-through-the-manual)

## 1. Terms and input routes

| Term | Meaning in these commands |
|---|---|
| Sequence | The RNA/DNA letters supplied as input |
| ID | The identifier used to connect a sequence, its measurement and its embedding |
| Target or label | The value to predict, such as a measurement or class |
| Metadata | Other information about a row, such as experimental library |
| Collection | A dataset namespace, for example `BEACON` |
| Dataset | A named task inside a collection, for example `MeanRibosomeLoading` |
| Split | Training, validation or test rows; they have different roles |
| Model | The representation-producing model or control, for example `rnafm` or `kmer` |
| Checkpoint | The exact teaching-file model/weight folder, such as `rnafm@91d4a46d` |
| Layer | The selected representation inside a teaching embedding file, such as `body_12` |
| Variant | A native adapter's named extraction configuration, such as `default` |
| Probe | A small linear predictor fitted on fixed embeddings |
| Baseline | A simpler representation used as a comparison |

Training data fit the predictor. Validation data select its settings. Test
data evaluate the selected predictor. Without a validation split, the probe
uses training cross-validation; nucleotide folds keep whole RNAs together.
See [PROBE.md](PROBE.md) for the numerical protocol.

There are **two input routes**. Their flags are different:

| Route | Data location | How the command identifies a representation |
|---|---|---|
| Teaching files | A separate demo repository and its downloaded files | `--demo-root`, `--checkpoint`, usually `--layer`, and `--task` for sequence analyses |
| Native cache | Registered benchmark data/cache under `HACKATHON_DATA` | Model and `--variant`; task type comes from metadata |

`--checkpoint` is not interchangeable with `--variant`. Teaching files do not
become native cache entries merely by changing their folder names.

There are also different representation shapes:

| Representation | Logical shape | Commands |
|---|---|---|
| Sequence embedding | One vector per RNA | `residual`, `decodability`, `visualize`, `groups`, etc. |
| Nucleotide embedding | One vector per nucleotide, with RNA boundaries | `structure`, `archive`, native `nucleotide` |
| Attention/pair map | Position-by-position scores for each RNA | `maps` |

A map is an additional model output. It cannot be reconstructed from a pooled
sequence embedding by this software. PCA/UMAP, in contrast, are calculated
from the embedding vectors.

### Two different "local window" controls

Two controls look at each nucleotide together with its two neighbours on each
side, and both answer the same question: how much of a nucleotide-level
result does the local sequence alone explain? They are separate pieces of
software with separate names:

| | `builtin_local_window` | `local_window` |
|---|---|---|
| What it is | A baseline built into the teaching structure analyses | A model adapter in `models/local_window/`, run like any model |
| Where it appears | Automatically, in every `structure` and `archive` run (sections 15 and 18) | Only when you run it: `shared.embed local_window ...`, then `diagnostics.nucleotide local_window ...` (section 19) |
| Input route | Teaching files | Native (registered dataset and embedding cache) |
| In `results.tsv` | model `builtin_local_window`, variant `radius2` | model `local_window`, variant `default` |
| In prediction files | column `builtin_local_window` | its own run, like any model |

Runs from before 2026-12-10 named the built-in baseline `local_window` (model
`local_window`, variant `radius2`, and the prediction column `local_window`).
`structure_compare` still reads those older runs.

**Naming is provisional.** These two names are the result of a quick fix to
stop them colliding, not a considered design. When this work is polished
and finalised, someone should decide whether both controls are needed, and
give them clearer names, and then update the code, these docs and any saved
reports in one go.

## 2. Open the project and prepare the environment

### 2.1 Open the correct terminal and folder

On Windows, open your Ubuntu/WSL terminal. The Windows path `D:\wdir` is
`/mnt/d/wdir` inside WSL. Run from the **main project's root**, not from a
notebook directory or from inside `diagnostics/`.

If the checkout already exists, use it. For a new checkout, clone the main
project into an unused directory:

```bash
git clone \
  https://github.com/genomic-benchmarks/biohackathon-germany-2026-rna-fm.git \
  /mnt/d/wdir/rna-fm-wp3-guide
```

For an existing checkout, the example paths below match the workshop setup.
If you just cloned into `rna-fm-wp3-guide`, change `project_root` accordingly.
Edit these four paths once, then run the block:

```bash
project_root=/mnt/d/wdir/biohackathon-germany-2026-rna-fm
demo_root=/mnt/d/wdir/biohackathon-germany-2026-rna-fm-wp3-demos-public
results_root=/mnt/d/wdir/wp3-results/manual
native_root=/mnt/d/wdir/wp3-native-manual

cd "$project_root"
pwd
git branch --show-current
```

`pwd` should show the main project folder. Check that the selected branch
contains the diagnostics you intend to run. Our initial contribution is merged
into `main`; follow-up features require a checkout that includes their PR.
Do not switch branches over uncommitted work just to follow this guide.

### 2.2 Limit numerical threads and install the environment

Check that Git and uv are available:

```bash
git --version
uv --version
```

If uv is missing, follow the installation link in the project's
[contributing guide](../CONTRIBUTING.md#setting-up), then reopen the terminal.

Set these variables **before** starting Python:

```bash
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export UV_LINK_MODE=copy
export HACKATHON_DATA="$native_root"

mkdir -p "$results_root"
uv sync --frozen --extra visualization
```

The thread limits avoid excessive numerical threading on small matrices or
shared machines. They do not change the declared probe protocol. The copy
setting avoids uv's cross-filesystem hardlink warning, common with `/mnt/d`.
`HACKATHON_DATA` selects native data/cache storage; it does not relocate
teaching files supplied through `--demo-root`.

The first environment installation needs network access. The environment is
Python 3.12 or newer, selected by uv. Do not share one `.venv` between Windows
Python and WSL Python. Each model adapter also has its own environment.

### 2.3 Check the installation

Run each command and check that it succeeds before proceeding:

```bash
uv run python -m unittest discover -s tests -q
uv run python -m shared.check_structure
uv run python -m shared.smoke_test
```

For this contribution, the focused suite contains 50 tests. The structure
check reports three datasets and three models. The smoke test ends with
`smoke test passed`, with k-mer AUROC about 0.931. Counts may grow in future
contributions; see [VALIDATION.md](VALIDATION.md) for the recorded version.

### 2.4 How to copy commands

- Do not type a terminal prompt such as `(base) francesco@...$`.
- A trailing `\` continues a Bash command onto the next line. It must be the
  final character on that line, with no trailing space.
- A block containing `<<'PY'` runs the enclosed Python code from the terminal.
  Copy the closing `PY` too, alone on its line. It is not a Python REPL session.
- Variables and arrays defined here last only in this terminal. Repeat setup
  and argument definitions after opening another terminal.
- Use a new `--out` directory for a different experiment. Each run writes to a
  new folder of its own inside it, named after its start time
  (`<out>/20261209-181530/`), so repeating an analysis keeps the earlier
  results. `<out>/latest/` points at the newest run.

## 3. Obtain and check the teaching data

Skip this section for the data-free native example in section 5.

### 3.1 Download only the packages needed

The teaching repository contains the notebook/code/configuration, not all the
large arrays. Obtain its data packages using its
[data instructions](https://github.com/lambosaur/biohackathon-germany-2026-rna-fm-wp3-demos-public#get-the-data).
The workshop data folder is linked there. Availability/access is managed by
the organizers; these CLI commands do not authenticate to Google Drive.

Each demo's `packages.txt` identifies its required archives. For example:

```bash
cat "$demo_root/demos/02-beacon-mrl/packages.txt"
```

The original six teaching demos and this CLI contribution overlap in methods
but are separate codebases. A method present in a teaching notebook, such as
LEACE or RNAfold, is not automatically a command in this repository.

### 3.2 Unpack the source packages

The source `wp3-*.tar.gz` packages contain paths beginning with `data/` or
`precomputed_results/`. Unpack those packages at the teaching repository root.
For a single archive, replace the example filename with the downloaded one:

```bash
tar -tzf /mnt/d/wdir/demodata/wp3-data.tar.gz | head -20
tar -xzf /mnt/d/wdir/demodata/wp3-data.tar.gz -C "$demo_root"
```

The first command lists paths. The second extracts the package. Repeat for
the packages listed for your chosen demo. Extract into the intended teaching
folder; existing files with the same archive paths can be overwritten.

If Drive delivered wrapper ZIP files, first list/extract those into a separate
staging folder. They may contain the `tar.gz` packages rather than the final
data tree. Do not rename numbered ZIP files or concatenate independent ZIPs.
The final folder structure below, rather than a wrapper filename, determines
whether the diagnostics can find the data.

For a wrapper ZIP, the standard-library CLI avoids requiring a separate unzip
program. This creates a fresh staging directory, not the final teaching tree:

```bash
read -r -p "Downloaded wrapper ZIP path: " wrapper_zip
zip_stage=$(mktemp -d /mnt/d/wdir/wp3-download.XXXXXX)
uv run python -m zipfile -l "$wrapper_zip"
uv run python -m zipfile -e "$wrapper_zip" "$zip_stage"
find "$zip_stage" -type f -name 'wp3-*.tar.gz'
```

Use the printed package paths with `tar -xzf PACKAGE_PATH -C "$demo_root"`,
replacing `PACKAGE_PATH` with the actual path and quoting it. Repeat for other
wrapper ZIPs/packages as needed; retain downloads until integrity is checked.

### 3.3 Verify the folder layout

```bash
ls "$demo_root/config.toml"
ls "$demo_root/data"
ls "$demo_root/precomputed_results"
```

Expected structure with the default configuration:

```text
teaching-repository/
  config.toml
  data/
    inputs/          sequences, one RNA per row
    covariates/      targets, split labels and metadata
    subsets/         ordered IDs and subset index/checksums
    goldstandard/    structural labels
    wp1_qc/          supplied QC context
  precomputed_results/
    precomputed/              pooled sequence embeddings
    precomputed_nucleotide/   nucleotide embeddings and offsets
    precomputed_maps/         map indices and array files
```

The CLI reads `config.toml` from the exact `--demo-root` folder. Relative paths
are relative to that folder. This reader does not use a notebook's `WP3_CONFIG`
environment variable. If data were placed elsewhere, edit the appropriate
paths in this configuration or supply the correctly assembled teaching root.

### 3.4 Inventory available representations

```bash
uv run python -m diagnostics.inventory \
  --demo-root "$demo_root" \
  --out "$results_root/inventory"
```

Read the inventory from the terminal:

```bash
uv run python - "$results_root/inventory/latest/coverage.tsv" <<'PY'
import sys
import pandas as pd
table = pd.read_csv(sys.argv[1], sep="\t")
print(table.to_string(index=False))
PY
```

`coverage.tsv` lists representation/dataset combinations and their readable
split entries. `inventory.tsv` includes checkpoint folders, layer names,
array headers and per-entry errors. It inventories downloaded files only:
absent packages do not produce imaginary model results. Header readability
does not certify every value or file checksum. For a full integrity check,
follow the teaching repository's manifest/checksum instructions; hashing
large packages can take substantial time.

### 3.5 Inspect physical input tables and embedding headers

With the default data layout and the MRL RNA-FM package present:

```bash
uv run python - "$demo_root" <<'PY'
from pathlib import Path
import json
import sys
import pandas as pd
from diagnostics.inventory import array_headers
root = Path(sys.argv[1])
index = pd.read_csv(root / "data/subsets/index.tsv", sep="\t")
selected = index.loc[(index["collection"] == "BEACON") &
                     (index["dataset"] == "MeanRibosomeLoading") &
                     (index["split"] == "train")]
if len(selected) != 1:
    raise ValueError("Expected one indexed MRL training subset")
entry = selected.iloc[0]
relative = Path(entry["collection"]) / entry["dataset"] / entry["major_version"] / entry["split"]
inputs = pd.read_csv(root / "data/inputs" / relative.with_suffix(".tsv.gz"), sep="\t")
metadata = pd.read_csv(root / "data/covariates" / relative.with_suffix(".tsv.gz"), sep="\t")
print("SEQUENCES:", inputs.shape)
print(inputs.head(3).to_string(index=False))
print("METADATA:", metadata.shape)
print(metadata.head(3).to_string(index=False))
array = root / "precomputed_results/precomputed/rnafm/rnafm@91d4a46d" / relative / entry["seq_col"] / "embeddings.npz"
print("ARRAY HEADERS:", json.dumps(array_headers(array), indent=2))
PY
```

The sequence table and covariate table are separate physical files connected
by ordered RNA IDs. The reader validates that alignment before joining them.
An embedding header describes the array dimensions; this example does not
load every layer into RAM just to print its shape. If config paths were moved,
adjust these inspection paths to the values in your `config.toml`.
The cache's sequence-column folder comes from the subset index: for MRL it
is `seq`, not `sequence`. Do not guess this folder name from the normalized
input table's column names.

## 4. Define reusable command arguments

After the path variables from section 2, run this Bash block once:

```bash
mrl_args=(rnafm BEACON MeanRibosomeLoading
  --demo-root "$demo_root"
  --checkpoint rnafm@91d4a46d --layer body_12 --task Regression)

isoform_args=(rnafm BEACON Isoform
  --demo-root "$demo_root"
  --checkpoint rnafm@91d4a46d --layer body_12 --task Regression)

pdb_args=(rnafm wang2026 pdb_ss
  --demo-root "$demo_root"
  --checkpoint rnafm@91d4a46d --layer body_12)

archive_args=(rnafm wang2026 archiveii_nr
  --demo-root "$demo_root"
  --checkpoint rnafm@91d4a46d --layer body_12)
```

These are **Bash arrays**, not datasets loaded into memory. For example,
`"${mrl_args[@]}"` inserts all the stored arguments into a command. They avoid
retyping the same model/checkpoint/task. The first MRL command in full is:

```bash
uv run python -m diagnostics.describe rnafm BEACON MeanRibosomeLoading \
  --demo-root "$demo_root" \
  --checkpoint rnafm@91d4a46d --layer body_12 --task Regression \
  --out "$results_root/mrl/describe"
```

Structural commands obtain their task from their explicit structural workflow,
so `pdb_args` and `archive_args` do not supply a sequence `--task`.

For a first development run, most sequence commands accept `--max-rows 1200`.
This samples up to 1,200 rows **per split**, before analysis, using a fixed
seed. It can change the result materially. Use a directory ending in
`-development`, and omit that flag for the full supplied splits. In contrast,
`visualize --max-points` limits plotted points while retaining full training
data for PCA fitting. Structural commands do not accept `--max-rows` sampling.

Diagnostic commands' exact accepted arguments can be inspected with `--help`:

```bash
uv run python -m diagnostics.residual --help
uv run python -m diagnostics.maps --help
```

## 5. Try a native example without downloading embeddings

**Purpose:** confirm the normal dataset/adapter/cache/diagnostic route using
synthetic data and a CPU-only k-mer control. This needs the main project and
its installed environment, not Lambert's arrays.

```bash
uv run python -m shared.build planted_gc
uv run python -m shared.embed kmer denbi-rna-fm planted_gc \
  --variant default --level sequence --device cpu

uv run python -m diagnostics.residual kmer denbi-rna-fm planted_gc \
  --out "$results_root/native-planted/residual"
uv run python -m diagnostics.decodability kmer denbi-rna-fm planted_gc \
  --out "$results_root/native-planted/decodability"
```

The build writes synthetic benchmark splits under
`$native_root/denbi-rna-fm/`. The embedding runner writes native cache entries
under `$native_root/cache/`. The diagnostics read them and write only the
requested result folders. A repeat embedding run can print `up to date` when
its split and adapter hashes still match.

The k-mer adapter generates features here. The other teaching examples below
read already generated k-mer/model embeddings. Do not add teaching-only
`--checkpoint`, `--layer` or `--task` flags to these native commands.

## 6. Describe a dataset and inspect its splits

**Inputs:** sequence embeddings, sequence rows and metadata for the chosen
dataset. **Question:** what are these rows, and how do the splits differ?

```bash
uv run python -m diagnostics.describe "${mrl_args[@]}" \
  --out "$results_root/mrl/describe"
uv run --extra visualization python -m diagnostics.splits "${mrl_args[@]}" \
  --out "$results_root/mrl/splits"
```

| Output | What to inspect |
|---|---|
| `describe/examples.tsv` | First five rows of each split, sequences, targets and available metadata |
| `describe/splits.tsv` | Row/ID counts, missing labels and embedding dimensions |
| `describe/properties.tsv` | Min/median/max GC and log-length |
| `describe/labels.tsv` | Continuous target summaries or class counts |
| `describe/overlap.tsv` | Number of distinct exact full sequences shared between splits |
| `splits/summary.tsv` | Split/property distributions, including means and quantiles |
| `splits/differences.tsv` | Distribution distances and mean differences |
| `splits/classes.tsv` | Class proportions for classification; header-only for regression |
| `splits/distributions.png` | Shared-bin distributions of GC, log-length and, for regression, target |

Print a table without opening a spreadsheet:

```bash
uv run python - "$results_root/mrl/describe/latest/examples.tsv" <<'PY'
import sys
import pandas as pd
table = pd.read_csv(sys.argv[1], sep="\t")
print("Rows and columns:", table.shape)
print("Columns:", table.columns.tolist())
print(table.head(10).to_string(index=False))
PY
```

A row is an RNA sequence, not one nucleotide. A metadata column named `label`
is the stored biological measurement for this task; `library` elsewhere is
experimental provenance, not necessarily a target class. Read
[DATA_CONTEXT.md](DATA_CONTEXT.md) before assigning biological meaning.

Exact overlap is not a homology search. KS/Wasserstein statistics describe
distribution differences; they are not automatic leakage tests or biological
pass/fail decisions.

### Read the supplied WP1 QC context

The teaching configuration also points to a combined upstream QC CSV. Inspect
the available MRL checks separately from the WP3 results:

```bash
uv run python - "$demo_root" <<'PY'
from pathlib import Path
import sys
import tomllib
import pandas as pd
root = Path(sys.argv[1])
with (root / "config.toml").open("rb") as handle:
    config = tomllib.load(handle)
path = Path(config["data"]["wp1_qc"])
if not path.is_absolute():
    path = root / path
table = pd.read_csv(path)
selected = table.loc[(table["collection"] == "BEACON") &
                     (table["dataset_name"] == "MeanRibosomeLoading")]
print("QC columns:", table.columns.tolist())
print(selected.to_string(index=False))
PY
```

`check` names the upstream test and `flag` its upstream result. Interpret a
flag with the dataset context and the underlying QC report; the CSV is not a
new WP3 conclusion. This is class/task QC context, not a positional MMseqs
train-test report. The code does not automatically rerun all WP1 QC or merge
this CSV into every WP3 output record. Section 13 handles verified similarity
reports separately.

## 7. Measure predictive information beyond sequence features

**Question:** does the embedding predict the biological target better than
simple sequence features, or add information when combined with them?

```bash
uv run python -m diagnostics.residual "${mrl_args[@]}" \
  --out "$results_root/mrl/residual"
```

The command fits three predictors on the same eligible rows:

1. `embedding`: the chosen frozen model vectors.
2. `qc_features`: log10 length plus the frequency of each base and each
   dinucleotide of the train split, per sequence column (`shared/qc_features.py`).
3. `joint`: embedding and QC features concatenated together.

Both the baseline and property decodability use log10 length. The baseline
reads sequences as gb-qc does: U and T are not merged, and a symbol such as N
gets its own column. MFE and task-specific motifs are not added.

Inspect scores:

```bash
uv run python - "$results_root/mrl/residual/latest/results.tsv" <<'PY'
import sys
import pandas as pd
table = pd.read_csv(sys.argv[1], sep="\t")
columns = ["model", "variant", "quantity", "metric", "value", "ci_low", "ci_high", "alpha"]
print(table[columns].round(4).to_string(index=False))
PY
```

| Quantity | Meaning |
|---|---|
| `score`, model `rnafm` | Embedding-only score |
| `score`, model `qc_features` | Sequence-feature baseline score |
| `score_joint` | Combined predictor score |
| `gain` | Embedding score minus baseline score |
| `gain_joint` | Combined score minus baseline score |

`predictions.tsv` has one row per scored test RNA: ID, target, embedding,
QC-feature and joint predictions. Classification uses separate `:class_N`
probability columns; their training class order is in `run.json`.

A positive gain favours the first predictor for this metric. An interval
crossing zero does not establish a clear difference. A negative embedding
gain does not exclude complementary information: inspect `gain_joint` too.
No gain identifies a biological mechanism by itself.

With native inputs, the baseline can also run alone, without any embeddings,
for example to have its score before any model is embedded:

```bash
uv run python -m diagnostics.residual qc_features <collection> <dataset>
```

It writes the baseline's `score` rows and `predictions.tsv` (prediction
columns named `qc_features`), and `compare` can pair it with any model's
residual run on the same dataset. `--max-rows` uses the same deterministic
per-split sample as model runs, before dropping missing labels; repeat the
same option for both runs when comparing development samples.

## 8. Decode sequence properties and metadata

**Question:** which properties are accessible to a small predictor reading
the embedding? This is separate from predicting the biological target.

```bash
uv run python -m diagnostics.decodability "${mrl_args[@]}" \
  --out "$results_root/mrl/decodability"
```

The standard targets are `gc` and `length` (log10 nucleotide count).
`results.tsv` reports R² and Spearman. `run.json` records skipped constant
properties and warnings. Isoform has fixed sequence length, so skipping its
length property is expected, not a failed run.

Decode experimental-library identity from Isoform:

```bash
uv run python -m diagnostics.decodability "${isoform_args[@]}" \
  --categorical-property library --max-rows 1200 \
  --out "$results_root/isoform/library-trained-development"
```

The categorical target is named `metadata:library`; classification metrics
replace regression metrics for that target. The same run still evaluates
standard GC/length properties where informative.

Repeat on the same development rows with the available controls:

```bash
uv run python -m diagnostics.decodability rnafm BEACON Isoform \
  --demo-root "$demo_root" --checkpoint random-seed0 --layer body_12 \
  --task Regression --categorical-property library --max-rows 1200 \
  --out "$results_root/isoform/library-untrained-development"

uv run python -m diagnostics.decodability kmer BEACON Isoform \
  --demo-root "$demo_root" --checkpoint k1-4 --layer kmer \
  --task Regression --categorical-property library --max-rows 1200 \
  --out "$results_root/isoform/library-kmer-development"
```

Compare rows with `target = metadata:library` in each `results.tsv`; do not
mix GC R² with library accuracy/AUROC. These three commands use the same fixed
per-split sample. For full-data runs, omit `--max-rows` from all three and use
new output names. This is classification of library identity even though
`--task Regression` declares the separate dataset's biological target.

For another **available, complete numeric** metadata column, choose its exact
name from `describe/examples.tsv`, then enter it interactively:

```bash
read -r -p "Numeric metadata column to decode: " property_column
uv run python -m diagnostics.decodability "${mrl_args[@]}" \
  --property-column "$property_column" \
  --out "$results_root/mrl/extra-property"
```

Use the dataset whose metadata actually contain the column; replace `mrl_args`
with `isoform_args` if appropriate. Numeric columns are used without an
implicit transform. Do not treat integer library IDs as continuous biology.
Use `--categorical-property library` for that question. Both options are
repeatable. Missing values/unseen categories are refused; incomplete class
coverage may be explicitly skipped rather than assigned a misleading AUROC.

A high score shows property accessibility, not use by the biological predictor.
Include untrained and k-mer controls before interpreting learned biology.

## 9. Compare models and control representations

### 9.1 Run trained, untrained and k-mer controls together

**Prerequisite:** all requested pooled files exist for this dataset. Consult
the inventory first. The suite cannot supply an absent control.

```bash
uv run --extra visualization python -m diagnostics.suite "${mrl_args[@]}" \
  --with-controls \
  --out "$results_root/mrl/controls"
```

The suite runs sequentially:

```text
controls/
  00-rnafm/residual/       trained RNA-FM
  00-rnafm/decodability/
  01-rnafm/residual/       random-seed0 RNA-FM
  01-rnafm/decodability/
  02-kmer/residual/        downloaded 1-4-mer control
  02-kmer/decodability/
  summary/
```

Each of these folders holds one folder per run, named after its start time,
and `latest`, which points at the newest run (section 21.5). Running the suite
again adds new runs; it never replaces the earlier ones.

`--with-controls` adds the untrained twin from the checkpoint folder
`random-seed0` and the k-mer control `kmer k1-4 kmer`. If the teaching files
name them differently, set `--untrained-checkpoint <folder>` and
`--kmer-control <model> <checkpoint> <layer>`.

Each representation receives residual and standard property analyses.
`summary/comparison.tsv` collects scalar results; `paired.tsv` contains
embedding-score differences on matched test rows; `scores.png` separates
absolute scores and gains; `properties.png` shows numerical property R².
The suite does not accept the extra metadata flags from `decodability`;
run that command separately for library or other additional properties.

For a quick development check, add `--max-rows 1200` and use
`--out "$results_root/mrl/controls-development"`. Omit the cap for full rows.

### 9.2 Add explicitly selected representations

The following available MRL settings were exercised in validation:

```bash
uv run --extra visualization python -m diagnostics.suite "${mrl_args[@]}" \
  --with-controls \
  --control utrlm UTR-LM@b77b589b body_6 \
  --control utrlm random-seed0 body_6 \
  --control orthrus_4track orthrus-4-track@1326c689 body_6 \
  --control orthrus_4track random-seed0 body_6 \
  --out "$results_root/mrl/seven-representations"
```

Every `--control` is a triple: model, checkpoint folder and layer. The order
controls output numbering. Do not assume a folder number from the three-model
suite still names the same model in this larger suite. Inspect `run.json`.
Declared layers are not selected from test performance. Orthrus `body_1`
through `body_5` are refused by the teaching sequence reader.

### 9.3 Compare existing runs without refitting

After section 9.1, run:

```bash
uv run --extra visualization python -m diagnostics.compare \
  "$results_root/mrl/controls/00-rnafm/residual" \
  "$results_root/mrl/controls/01-rnafm/residual" \
  "$results_root/mrl/controls/02-kmer/residual" \
  "$results_root/mrl/controls/00-rnafm/decodability" \
  "$results_root/mrl/controls/01-rnafm/decodability" \
  "$results_root/mrl/controls/02-kmer/decodability" \
  --metric spearman --out "$results_root/mrl/recomparison"
```

Without `--metric`, compare uses the primary metric of the runs' task: AUROC
for binary/multiclass targets, Spearman for regression. It prints the metric
it chose, and says when it skips the paired comparison or the score plot
because the metric doesn't fit the runs. Each folder given may be an
experiment folder, as above (compare reads its newest run), or one run's own
folder. Debiasing runs, which hold rows of two datasets, are accepted.
Paired predictions require identical ordered test IDs/targets and compatible
recorded input splits. A development run and a full run are not a paired
comparison. Do not combine different datasets into one model ranking.

## 10. Make linked PCA and UMAP plots

**Question:** how are the representations organized, and which metadata follow
their geometry? One point is one RNA. The point positions stay the same across
colour panels; the colours change.

```bash
uv run --extra visualization python -m diagnostics.visualize "${mrl_args[@]}" \
  --max-points 3000 --seed 0 --sample-seed 0 \
  --out "$results_root/mrl/layout-0"
```

Outputs: `coordinates.tsv`, `pca.png`, `umap.png`, and the usual run record.
Coordinates retain IDs, split membership and metadata. The derived property
columns are prefixed `property:`, preserving source columns unchanged.
Scaling and PCA are fitted on training data. UMAP uses the selected plotted
RNAs after that preprocessing; it is descriptive, not an independently tested
feature transformation. Independently computed model plots have different axes.

To colour by experimental library, use a dataset with that column:

```bash
uv run --extra visualization python -m diagnostics.visualize "${isoform_args[@]}" \
  --colours label library property:gc split \
  --max-points 3000 \
  --out "$results_root/isoform/layout-library"
```

Choose only columns present in the coordinate/input metadata. A categorical
column with more than 30 categories is refused because it cannot be coloured
clearly. Numerical columns with more than ten distinct values use a continuous
colour scale; other columns are plotted categorically.

For PCA without UMAP, add `--pca-only` and choose a new output directory.

### Check stability and use matching colour scales

Run two layouts with identical point sampling and colour limits, changing only
the UMAP seed. The new directories distinguish these from the first plot:

```bash
uv run --extra visualization python -m diagnostics.visualize "${mrl_args[@]}" \
  --max-points 3000 --seed 0 --sample-seed 0 \
  --colour-limit property:gc 0 1 --colour-limit property:length 1.3 2 \
  --out "$results_root/mrl/stability-layout-0"

uv run --extra visualization python -m diagnostics.visualize "${mrl_args[@]}" \
  --max-points 3000 --seed 1 --sample-seed 0 \
  --colour-limit property:gc 0 1 --colour-limit property:length 1.3 2 \
  --out "$results_root/mrl/stability-layout-1"

uv run python -m diagnostics.stability \
  "$results_root/mrl/stability-layout-0" \
  "$results_root/mrl/stability-layout-1" \
  --k 15 --out "$results_root/mrl/layout-stability"
```

Read `layout-stability/latest/stability.tsv`. Mean neighbour overlap is the fraction
of neighbours preserved between layouts; sampled-distance Spearman measures
agreement in distance ranking. Larger values mean greater agreement by these
definitions, not stronger biological validity. Rigid rotations/reflections
do not invalidate the comparison. PCA should remain unchanged when only the
UMAP seed changes.

`--neighbors` and `--min-dist` can also be varied in separate runs. Preserve
`--sample-seed` and `--max-points` if comparing identical RNAs. The stability
command refuses differing point sets or different model/variant identities.
Changing a colour limit changes the display, not the underlying embedding.

## 11. Compare experimental groups and hold groups out

These are two different experiments. Choose according to the question.

| Experiment | Fitting | Evaluation |
|---|---|---|
| Subgroup scores | Ordinary training/validation data | Subsets of the ordinary test split |
| Held-out group | Other groups only, with group-disjoint validation | An entire group absent from fitting/selection |

### 11.1 Ordinary-test subgroup performance

```bash
uv run --extra visualization python -m diagnostics.groups "${isoform_args[@]}" \
  --group library --min-size 20 \
  --out "$results_root/isoform/groups"
```

`groups.tsv` has one row per group/predictor/metric: `group`, `predictor`,
`metric`, `n`, `value`, interval limits and `status`. `groups.png` plots the
primary metric. `predictions.tsv` retains test predictions and the grouping
column. The standard scalar file contains overall scores and gains.

The three predictors are fitted once, not separately inside each test group.
Statuses such as `too_few_rows`, `constant_target`, `missing_class` and
`undefined_metric` identify cases where a score should not be interpreted.
`--min-size` controls reporting eligibility, not training data selection.

### 11.2 Paired improvements within each group

After the preceding command:

```bash
uv run --extra visualization python -m diagnostics.group_gains \
  "$results_root/isoform/groups" \
  --min-size 20 --out "$results_root/isoform/group-gains"
```

Give the experiment folder, as above (the newest run is read), or one run's
own folder. This reads saved predictions and fits nothing. `group_gains.tsv` and
`gains.png` compare embedding/joint predictions with the QC baseline using
paired draws within each group. The input must be a single subgroup/held-out
experiment, not the concatenated output of `--all-held-out`. Classifier
outputs require the saved training class order.

### 11.3 Hold out one library

```bash
uv run --extra visualization python -m diagnostics.groups "${isoform_args[@]}" \
  --group library --held-out Simple \
  --out "$results_root/isoform/heldout-simple"
```

This pools the original provided splits, makes all `Simple` rows the new test
set, and partitions the other **groups**, not individual random rows, into
training/validation. Source IDs/splits are retained; new pooled IDs identify
rows in this experiment. `run.json` lists training groups, validation groups,
the held-out group and counts.

Read those memberships, rather than assuming the original test split is still
being used. The experiment's split hashes identify the new memberships;
`provenance.source_split_hashes` retains the source dataset identities.
The command needs at least two rows in the held-out group and at
least two other groups. A sequence that appears in more than one group is
refused, because it could end up on both sides of the new split; a sequence
repeated within one group is fine, since a whole group always goes to one side.
For classification, every class must be on both the training and the
validation side, or the probe can't choose its regularisation: the command
draws the validation groups again (with fixed seeds, so the split is
reproducible) until it is, and refuses with a clear message if no split can
manage it, for example when one class lives in a single remaining group.
Compare this with ordinary subgroup performance as a different generalization
experiment, not as a paired score change.

With native inputs and no `--out`, each held-out group gets its own experiment
folder, `<dataset>+group=library,held_out=Simple/`, so the runs for different
groups are kept apart.

### 11.4 Repeat every library holdout

For a development sweep:

```bash
uv run --extra visualization python -m diagnostics.groups "${isoform_args[@]}" \
  --group library --all-held-out --max-rows 1200 \
  --out "$results_root/isoform/all-heldout-development"
```

For all supplied rows:

```bash
uv run --extra visualization python -m diagnostics.groups "${isoform_args[@]}" \
  --group library --all-held-out \
  --out "$results_root/isoform/all-heldout-full"
```

These runs repeat fitting and may take much longer. `experiments.tsv` and
the run record identify successful/failed cases and group memberships;
`groups.tsv`/`predictions.tsv` collect the outputs. A run with no successful
case fails. Standard targets include `label|held_out:GROUP` to distinguish
the fitted experiments. A group the command can't hold out (one with a
single row, say) is recorded as failed with its reason, and the sweep carries
on. Intervals are pointwise exploratory intervals, not simultaneous
guarantees across all groups.

## 12. Compare an original dataset with a matched counterpart

**Prerequisite:** WP1 or the source provides a justified counterpart with the
same target meaning. This command does not create matched or cleaned data.

The known planted-shortcut example is:

```bash
uv run python -m diagnostics.debiasing rnafm denbi-rna-fm planted_gc \
  --demo-root "$demo_root" \
  --checkpoint rnafm@91d4a46d --layer body_12 \
  --task 'Binary classification' \
  --cleaned-dataset planted_gc_matched --max-iter 5000 \
  --out "$results_root/planted/debiasing"
```

The command fits embedding, QC-feature and joint predictors separately on the
two datasets. `results.tsv` retains their scores and reports `gap`/`gap_joint`:
original score minus cleaned score. Different test populations are resampled
independently. `run.json` retains the cleaned dataset's provenance too.
`--cleaned-collection` can name a different collection when required.
`compare` accepts debiasing runs: their two test splits belong to two
datasets.

A large gap shows sensitivity to this dataset change. It does not prove a
particular shortcut caused the original performance: matching can also change
task difficulty. This is different from removing flagged rows from one fixed
test set in the next section.

## 13. Evaluate sensitivity to train-test similarity

**Prerequisites:** an existing WP1 QC report, its exact ordered train/test input
files and historical split hashes. If those are unavailable, leave this
analysis pending. No similarity result is not a result of "no leakage".

The supported positional names are `seq_N_test` and `seq_N_train`, with
zero-based row positions. This is what `gb-qc evaluate-splits` writes in
`mmseqs/mmseqs2_search_result.tsv` (checked with gb-qc and MMseqs2 on a test
set with planted copies of training rows: test row 20 matched `seq_0_train`). The converter requires aligned sequence strings and
checks them, including orientation. It does not guess another naming scheme.

### 13.1 Identify the report inputs

Enter actual paths from the QC run, not newly assembled substitute inputs:

```bash
read -r -p "Exact QC train input file: " qc_train
read -r -p "Exact QC test input file: " qc_test
read -r -p "Existing QC manifest JSON: " qc_manifest
read -r -p "MMseqs hit TSV with headers: " qc_hits
read -r -p "Collection identifier for these inputs: " qc_collection
read -r -p "Dataset identifier for these inputs: " qc_dataset
read -r -p "Which hit column holds TEST IDs (query or target): " qc_test_side
```

Inspect the hit table:

```bash
uv run python - "$qc_hits" <<'PY'
import sys
import pandas as pd
table = pd.read_csv(sys.argv[1], sep="\t")
print("Columns:", table.columns.tolist())
print(table.head(5).to_string(index=False))
PY
```

Required columns are `query`, `target`, `qcov`, `tcov`, `pident`, `qstart`,
`qend`, `tstart`, `tend`, `qaln`, `taln`. Coverage values must be fractions
between 0 and 1; identity is a percentage between 0 and 100. Alignment
coordinates are interpreted as one-based inclusive coordinates.

The existing manifest must contain this structure:

```json
{
  "split_hashes": {
    "train": "historical train sequence split hash",
    "test": "historical test sequence split hash"
  }
}
```

The quoted descriptions above are explanatory, not real hashes. These are
the repository's ordered sequence split hashes, **not** SHA-256 values of the
compressed CSV files. Do not manufacture a manifest from today's inputs and
present it as evidence of what an older QC run examined. If the QC report
uses another manifest layout, recover/verify its provenance with its provider
before adapting it to this explicit input contract.
The example converter hashes one selected sequence column. A multi-sequence
dataset needs a mapping compatible with its full native input-hash contract;
do not force acceptance by editing hashes.

### 13.2 Convert validated hits to RNA IDs

```bash
uv run python -m diagnostics.leakage_ids \
  --train-file "$qc_train" --test-file "$qc_test" \
  --manifest "$qc_manifest" --hits "$qc_hits" \
  --test-side "$qc_test_side" --threshold 90 \
  --sequence-column sequence \
  --collection "$qc_collection" --dataset "$qc_dataset" \
  --out "$results_root/leakage/mapping"
```

Use the real sequence column name if it is not `sequence`. The explicit
example cutoff is `min(qcov, tcov) * pident >= 90`. Agree/report the cutoff;
it is not a universal definition of unacceptable similarity.

Outputs: `mapped_hits.tsv` with source row positions, IDs and similarity;
`leaked_ids.tsv` with unique test `id` and `split_hash`; `run.json` retaining
the QC manifest, file hashes, mapped test hash and flagged count. A hash,
position, orientation or alignment mismatch stops conversion.

### 13.3 Score the full and unflagged test subsets

For a **registered native dataset** with matching inputs, build its native
k-mer cache if needed and run:

```bash
uv run python -m shared.embed kmer "$qc_collection" "$qc_dataset" \
  --level sequence --device cpu

uv run python -m diagnostics.leakage kmer "$qc_collection" "$qc_dataset" \
  --leaked-ids "$results_root/leakage/mapping/leaked_ids.tsv" \
  --mapping-run "$results_root/leakage/mapping/run.json" \
  --out "$results_root/leakage/native-kmer"
```

The dataset must already be registered under the selected `HACKATHON_DATA` or
available through the data library; entering its name does not register it.
For matching MRL **teaching** inputs, the diagnostic form instead is:

```bash
uv run python -m diagnostics.leakage "${mrl_args[@]}" \
  --leaked-ids "$results_root/leakage/mapping/leaked_ids.tsv" \
  --mapping-run "$results_root/leakage/mapping/run.json" \
  --out "$results_root/leakage/teaching-mrl"
```

`--leaked-ids` and `--mapping-run` may name the files in the mapping's
experiment folder, as above: they are read from its newest run. Run only the
form whose full test input matches the mapping. A mask from
another dataset or input order is rejected. `--max-rows` is not allowed.

The diagnostic fits each predictor once, then evaluates the full test set
and its unflagged subset. Inspect `score_unleaked`, `cost` (full minus
unflagged), their `_joint` versions and `test_mask.tsv`. The resampling is
paired over the full test rows and their corresponding unflagged subset.
Zero-hit tables require the verified mapping record; they are not accepted
as an unsupported assertion. Changes in subset difficulty can change scores.

## 14. Reuse the workflow for long mRNAs

```bash
uv run python -m diagnostics.residual rnafm mRNABench mrl-sample-varying \
  --demo-root "$demo_root" \
  --checkpoint rnafm@91d4a46d --layer body_12 --task Regression \
  --out "$results_root/long-mrna/residual"
```

The generic sequence workflow is reused unchanged. The full sequence supplies
the baseline features. Related reporter inputs have substantial shared context
around a variable region; read DATA_CONTEXT.md before attributing a score to
long-range biology. These CLI commands do not automatically crop the variable
region, rerun a model on truncated sequences or search chunking strategies.

## 15. Probe nucleotide embeddings using PDB structures

**Inputs:** downloaded nucleotide embeddings plus PDB sequence/gold files.
**Question:** can a small predictor distinguish paired and unpaired positions?

```bash
uv run python -m diagnostics.structure "${pdb_args[@]}" \
  --out "$results_root/pdb/nucleotide"
```

VL1's 40 RNAs are probe training data, with five whole-RNA folds for alpha
selection. TS's 70 RNAs are evaluation data. Gold base pairs define paired
positions; unresolved positions are excluded from fitting/scoring. The
built-in local-window baseline (`builtin_local_window`, a five-nucleotide
window; see "Two different local window controls" in section 1) is fitted on
the same positions.

`nucleotide_predictions.tsv` has RNA `id`, zero-based `position`, binary
`paired` target and paired-state probabilities for the model (column named
after it) and the built-in baseline (column `builtin_local_window`; in
`results.tsv`, model `builtin_local_window`, variant `radius2`). The scalar
file reports AUROC/AUPRC; `n_train` and `n_test` count
labelled nucleotides, not RNAs. Intervals resample whole RNAs. Solver warnings,
selected-fit convergence and source/gold hashes are retained in the run record.

These are per-position pooled metrics, so longer RNAs contribute more positions.
They are not a full folding algorithm or a guarantee of structurally valid
pairings. In particular, predicting that a nucleotide is paired does not say
which other nucleotide it pairs with.

## 16. Evaluate attention and pair maps

### 16.1 A declared fixed attention head

```bash
uv run --extra visualization python -m diagnostics.maps "${pdb_args[@]}" \
  --unit 0 --out "$results_root/pdb/maps-head0"
```

This uses `body_12` from `pdb_args` and head 0. They are declared choices,
not the best choices found on test data. `--unit` identifies the head index.
The command symmetrizes and applies average-product correction (APC), chooses
a contact threshold on VL1, then evaluates TS. Candidate pairs use resolved
positions in the upper triangle, separated by at least four positions.

### 16.2 Select layers/heads using validation data

To search all available layers/heads, do **not** use `pdb_args`, because that
array already fixes `--layer body_12`:

```bash
uv run --extra visualization python -m diagnostics.maps rnafm wang2026 pdb_ss \
  --demo-root "$demo_root" --checkpoint rnafm@91d4a46d \
  --select-head --out "$results_root/pdb/maps-selected"
```

Head selection uses VL1 macro per-RNA AUPRC. The contact threshold is also
selected on VL1. TS is not opened during head selection. To restrict a search
in advance, add `--candidate-layers body_12` and/or
`--candidate-units 0 1 2`, with a separate output directory. Do not choose those
candidates after seeing which TS scores are highest.

Layer names are compared as text, so `--layer 3` and `--candidate-layers 3`
also match map files that store their layer names as numbers. Head selection
has been run on RNA-FM, structRFM (12 layers × 12 heads) and RibonanzaNet
(9 layers × 8 heads); it reads the layer and head counts from the files.

### 16.3 Read map outputs

| File | Meaning |
|---|---|
| `selection.tsv` | Validation candidates and chosen layer/unit; may be empty in fixed-head mode |
| `per_rna.tsv` | Candidate/positive pair counts, TP/FP/FN, F1 and AUPRC per test RNA |
| `example.png` | Gold contacts beside corrected map scores for one test RNA |
| `results.tsv` | Micro F1 and macro per-RNA AUPRC, with whole-RNA intervals |
| `run.json` | Selected settings, threshold, provenance and resource record |

Micro F1 pools contact counts across RNAs. Macro AUPRC averages the defined
per-RNA AUPRC values. RNAs with no positive candidate pairs have undefined
AUPRC and are excluded from that macro average. Do not compare the two metrics
as if they were the same quantity. For maps, scalar `n_train`/`n_test` count
RNAs, not nucleotide positions or pair candidates.

### 16.4 Pair-score channels

`--kind pair --unit N` reads a pair-score channel rather than an attention
head, **only if** the requested model/checkpoint provides `pair.npy` and a
matching `pair_layer` index. Choose model/checkpoint/layer/channel from the
actual downloaded map files; the RNA-FM attention example above does not
promise a pair channel exists. The same selection options can restrict valid
pair channels. This CLI does not derive pair maps from pooled embeddings.

## 17. Run and compare structural controls

### 17.1 Full trained/untrained structural suite

**Prerequisite:** both trained and `random-seed0` PDB nucleotide/map packages.

```bash
uv run --extra visualization python -m diagnostics.structural_suite "${pdb_args[@]}" \
  --with-untrained --out "$results_root/pdb/controls"
```

The suite announces stages and runs sequentially. Output structure:

```text
controls/
  representation-00/nucleotide/   trained model and local control
  representation-00/maps/         validation-selected trained maps
  representation-01/nucleotide/   untrained model and local control
  representation-01/maps/         validation-selected untrained maps
  summary/
```

The `--layer body_12` in `pdb_args` fixes the nucleotide-probe layer, not the
map search: the suite searches map layers/heads on VL1. `--skip-maps` limits
the suite to nucleotide probes and their comparison. Repeat
`--control MODEL CHECKPOINT LAYER` for additional real downloaded structural
representations. Preflight checks refuse missing files before fitting.

`summary/` contains `comparison.tsv`, `paired_nucleotide.tsv`,
`paired_maps.tsv` and `structural_scores.png`. Differences resample whole RNAs;
positive `value_first_minus_second` favours the first named representation.
An interval crossing zero leaves the direction uncertain by this procedure.

### 17.2 Resume unfinished stages manually

The suite has no automatic resume switch. If interrupted after a completed
stage, inspect which output folders actually contain a completed run: a
time-stamped folder with `run.json` in it (an interrupted run leaves none).
Keep the same declared inputs/settings. For example, if representation 00 is
complete and the untrained model remains:

```bash
uv run python -m diagnostics.structure rnafm wang2026 pdb_ss \
  --demo-root "$demo_root" --checkpoint random-seed0 --layer body_12 \
  --out "$results_root/pdb/controls/representation-01/nucleotide"

uv run --extra visualization python -m diagnostics.maps rnafm wang2026 pdb_ss \
  --demo-root "$demo_root" --checkpoint random-seed0 --select-head \
  --out "$results_root/pdb/controls/representation-01/maps"
```

After both succeed, compare the four completed runs without refitting:

```bash
uv run --extra visualization python -m diagnostics.structure_compare \
  "$results_root/pdb/controls/representation-00/nucleotide" \
  "$results_root/pdb/controls/representation-00/maps" \
  "$results_root/pdb/controls/representation-01/nucleotide" \
  "$results_root/pdb/controls/representation-01/maps" \
  --out "$results_root/pdb/controls/summary"
```

This comparator accepts the teaching PDB `structure`/`maps` outputs and binary
native `nucleotide` runs (for example a model and the native `local_window`
control on the same dataset). Native runs are compared with each other only,
and must share split hashes, label hashes, label/sequence columns and class
codes. It validates matching test
inputs/targets and known gold/training/validation hashes where recorded.
Old outputs do not acquire missing historical hashes by being compared again.

## 18. Hold out RNA families in ArchiveII

**Inputs:** ArchiveII nucleotide embeddings, RNA family metadata and gold
structures. The family label is not the paired/unpaired nucleotide target.

Start with one declared family and a manageable training cap:

```bash
uv run python -m diagnostics.archive "${archive_args[@]}" \
  --held-out telomerase --max-training-nucleotides 5000 \
  --out "$results_root/archive/telomerase-capped"
```

The held-out family is excluded from both training and validation. Other
families form disjoint training/validation groups. The embedding and local
window predictors use the same sampled training positions. Validation and
test retain all resolved positions; uncertainty resamples whole test RNAs.

Outputs include `families.tsv` with available family sizes,
`nucleotide_predictions.tsv`, the standard scalar results and experiment
memberships/counts/warnings in `run.json`. The telomerase example has relatively
few test RNAs; inspect uncertainty before interpreting a point score.

Repeat all families with the same explicit cap:

```bash
uv run python -m diagnostics.archive "${archive_args[@]}" \
  --all-families --max-training-nucleotides 5000 \
  --out "$results_root/archive/all-families-capped"
```

A family that cannot be evaluated (a single RNA, which gives no whole-RNA
interval, or a split lacking a class) is refused on its own with
`--held-out`; with `--all-families` it is recorded as `failed` with its
reason in `experiments.tsv` and `run.json`, and the other families go on.

The default cap is 20,000 training nucleotides. `--max-training-nucleotides 0`
disables the cap, potentially increasing compute/RAM substantially. Use a new
output directory and disclose any cap. Capped results are not uncapped final
benchmarks. Loading even one selected layer can still require substantial
RAM, independently of the training cap. Do not request an untrained counterpart
unless its files actually exist.

## 19. Run the native nucleotide workflow

This verifies the main project's own registered-data/adapter/cache path.
It uses real PDB sequences and structural targets, with newly generated local
sequence features. It does not import RNA-FM's teaching vectors into that cache.

### 19.1 Run the complete example

```bash
uv run python -m diagnostics.native_demo \
  --demo-root "$demo_root" --data-root "$native_root" \
  --out "$results_root/pdb/native-local-window"
```

The command performs the following stages in order:

1. Convert real PDB inputs/gold contacts into local Parquet data and validated
   metadata under `$native_root/wp3-local-demo/`.
2. Run the `local_window` adapter through `shared.embed` at nucleotide level.
   This is the native adapter, not the `builtin_local_window` baseline of the
   teaching structure analyses (section 1, "Two different local window
   controls").
3. Read the native cache and evaluate a grouped probe through `nucleotide`.

The adapter has no learned weights. Each position receives 30 float16 features:
five positions around the centre, each one-hot encoded with canonical,
unknown-base and outside-sequence-padding channels. There is no truncation.
The adapter's isolated environment is installed on its first run.

### 19.2 Run each stage manually

These commands expose the same stages if you want to inspect their outputs
between steps. They can reuse the collection/cache from section 19.1:

```bash
uv run python -m diagnostics.prepare_native_structure \
  --demo-root "$demo_root" --data-root "$native_root"

export HACKATHON_DATA="$native_root"
uv run python -m shared.embed local_window wp3-local-demo pdb_paired \
  --variant default --level nucleotide --device cpu

uv run python -m diagnostics.nucleotide local_window wp3-local-demo pdb_paired \
  --variant default --seq-col sequence --label-col label \
  --label-format array --max-embedding-bytes 2147483648 \
  --out "$results_root/pdb/native-manual-steps"
```

`--max-embedding-bytes` is an approximate memory limit. It refuses a float16
cache array above it before loading, and refuses the probe if the estimated
peak is above it: the float16 arrays plus float64 standardised copies of the
training and scored nucleotides, roughly 8-10 times the training array.

The converter only replaces a collection bearing its own provenance marker.
It is a local diagnostic conversion, not an accepted/released WP1 dataset
recipe, and grants no data redistribution rights.

Inspect the converted rows:

```bash
uv run python - "$native_root/wp3-local-demo/pdb_paired_train.parquet" <<'PY'
import sys
import pandas as pd
table = pd.read_parquet(sys.argv[1])
print("RNA rows and columns:", table.shape)
print(table[["id", "source_id", "sequence"]].head(3).to_string(index=False))
row = table.iloc[0]
print("First sequence length:", len(row["sequence"]))
print("First label-vector length:", len(row["label"]))
print("First 12 nucleotide labels:", row["label"][:12])
PY
```

One Parquet row is one RNA. The `label` cell contains one label per nucleotide:
0 = unpaired, 1 = paired, NaN = unresolved/unlabelled. `source_id` retains the
teaching identity; `id` is the new native benchmark ID. VL1 becomes native
train and TS becomes native test. The cache includes all nucleotide positions;
the probe excludes unresolved positions without shifting their coordinates.

### 19.3 Understand the native label contract

| Requirement | Behaviour |
|---|---|
| Task metadata | `Token classification`, `Token regression` or `Regression (nucleotide-level)` |
| Target | One numeric vector per sequence, exactly sequence length |
| Array labels | Parquet list/array cells; `--label-format array` is default |
| String labels | Explicit JSON arrays; require `--label-format json`, never Python expression evaluation |
| Missing labels | NaN/null values are excluded; positions are retained |
| Other missing-value code | Use `--ignore-label` only for a documented finite sentinel, e.g. `--ignore-label -100` |
| Classification | Integer codes; larger binary code is positive; saved class order defines probability columns |
| Several sequence columns | Choose `--seq-col` explicitly |
| Several target columns | Choose one declared `--label-col`; this is not multi-label evaluation |
| Missing/stale cache | Rebuild through the actual adapter with `shared.embed --level nucleotide` |

Do not pass `--demo-root`, `--checkpoint`, `--layer`, `--task` or `--max-rows`
to `diagnostics.nucleotide`; it reads native metadata and adapter variants.
The 2-GiB default memory guard applies to the uncompressed embedding array
per file, not to total RAM during fitting. Do not raise it without checking
available memory; scaling and estimator copies need additional RAM.

The dataset metadata/schema and adapter contract are described in
[datasets/README.md](../datasets/README.md) and
[models/README.md](../models/README.md). Arbitrary new files must first satisfy
those registration/identity contracts. These example labels are a proposed
documented convention for team review, not a claim of prior team agreement.

### 19.4 Read the outputs

`results.tsv` counts labelled nucleotides in `n_train`/`n_test`.
`nucleotide_predictions.tsv` has `id`, zero-based `position`, original numeric
`target`, and either a regression `prediction` or `class_N` probabilities.
Read `run.json` for the classification code order, RNA counts, label-coordinate
hashes, whole-RNA folds, warnings and convergence. `alpha_curve.tsv` lists
selection scores across the fixed grid.

For the supplied PDB inputs and this fixed local control, recorded results
were AUROC approximately 0.6544 and AUPRC 0.8111, with alpha 100. There were
3,338 labelled training nucleotides and 7,653 labelled test nucleotides across
40 and 70 RNAs. These provide a useful reproduction check, not a target for
tuning the test set. See VALIDATION.md for the tested environments.

The PDB example uses grouped training-RNA CV because it has no native validation
split. For another supported dataset with a declared validation split, that
split selects alpha. RNA IDs must not overlap between splits. A grouped CV
fold missing a required class is refused; supply a suitable RNA-disjoint
validation split rather than falling back to random nucleotide folds.

### 19.5 Use a real model and compare it with the control

The same native route works with any adapter that writes per-nucleotide
embeddings, for example structRFM. Its embeddings need a GPU; on a cluster,
run the first command as a GPU job (structRFM took under a minute on one GPU
for the 110 PDB RNAs):

```bash
uv run python -m shared.embed structrfm wp3-local-demo pdb_paired \
  --variant default --level nucleotide --device cuda

uv run python -m diagnostics.nucleotide structrfm wp3-local-demo pdb_paired \
  --out "$results_root/pdb/native-structrfm"

uv run python -m diagnostics.structure_compare \
  "$results_root/pdb/native-structrfm" \
  "$results_root/pdb/native-manual-steps" \
  --out "$results_root/pdb/native-structrfm-vs-local"
```

`structure_compare` pairs the two runs on the same test nucleotides and
resamples whole RNAs, so the interval of the difference is the one to read,
not the overlap of the two runs' own intervals. It refuses runs that differ in
test nucleotides, targets, label columns or class codes. A few PDB sequences
contain `X`; the structRFM adapter reads any letter outside A, C, G, U/T and N
as N, so every nucleotide keeps its position.

## 20. Inspect regularization using validation data only

**Question:** is the best validation score near a grid boundary, and how
sensitive is the choice? This is exploratory protocol checking, not a new
test-set evaluation.

The baseline MRL k-mer example is:

```bash
uv run --extra visualization python -m diagnostics.tuning \
  kmer BEACON MeanRibosomeLoading \
  --demo-root "$demo_root" --checkpoint k1-4 --layer kmer --task Regression \
  --alphas .000001 .00001 .0001 .001 .01 .1 1 10 100 1000 10000 100000 1000000 \
  --out "$results_root/mrl/kmer-validation-sensitivity"
```

The single held-out-library example is:

```bash
uv run --extra visualization python -m diagnostics.tuning "${isoform_args[@]}" \
  --group library --held-out Simple \
  --alphas .001 .01 .1 1 10 100 1000 10000 100000 1000000 10000000 100000000 1000000000 \
  --out "$results_root/isoform/simple-validation-sensitivity"
```

`validation_curves.tsv` records predictor, candidate alpha, primary validation
score, warnings and counts. `chosen_on_validation` marks the best candidate
per predictor; `grid_endpoint` marks boundary candidates. `validation.png`
plots the curves. No new test scores are written and the shared official grid
is not changed.

Ordinary tuning opens train/validation only and requires a validation split.
Group-held-out tuning reads the original inputs to reconstruct its declared
group partition, then removes the held-out group before fitting/scoring.
It does not use held-out labels to choose settings. A grid endpoint warning
does not itself establish that expanding the grid improves a predictor.
Agree protocol changes before making final claims; already viewed test data
do not become a fresh blind evaluation.

## 21. Read, combine and preserve outputs

### 21.1 Files shared by the diagnostics

Every run writes its files into a new folder of its own, named after its start
time, inside the folder given with `--out` (or its default under
`results/`): for example `$results_root/mrl/residual/20261209-181530/`.
`latest` in the same folder points at the newest run, so
`$results_root/mrl/residual/latest/results.tsv` always reads the newest
result. Earlier runs stay as they are (section 21.5).

Every diagnostic writes `results.tsv` and `run.json`. Commands without scalar
scores, such as `describe` and `visualize`, may have header-only `results.tsv`;
their useful outputs are the additional tables/figures. Some optional tables
can be completely empty when no relevant rows exist. This is different from a
missing output caused by a failed command.

| Standard column | Meaning |
|---|---|
| `diagnostic` | Which analysis produced the row |
| `collection`, `dataset` | Dataset identity |
| `split_hash` | Identity of the experiment's ordered test split, before missing-label filtering. Ordinary runs use the dataset split; held-out designs use their new membership and preserve source hashes separately. A `--max-rows` run identifies its sample |
| `model`, `variant` | Model/control identity and native variant or teaching checkpoint/layer combination |
| `target` | Biological label, derived property or a named held-out case |
| `quantity` | Absolute score, gain, gap or another documented comparison |
| `metric` | Metric name |
| `value` | Point estimate |
| `ci_low`, `ci_high` | 95% bootstrap interval limits |
| `alpha` | Selected regularization; usually blank for differences |
| `n_train`, `n_test` | Rows used, with units depending on analysis |

**Count units matter:** sequence diagnostics count RNAs; nucleotide probes
count labelled positions; map scalar results count RNAs. Do not compare counts
across these analyses as if they were the same unit.

Useful metric interpretations:

| Metric | How to read it |
|---|---|
| Spearman | Agreement in ranking, from -1 to 1; larger is better |
| Pearson | Linear correlation, from -1 to 1; larger is better |
| R² | Squared-error coefficient of determination; can be negative, larger is better |
| AUROC | Binary ranking discrimination; 0.5 is the usual chance reference |
| AUPRC | Precision-recall summary; class prevalence matters, so no universal 0.5 reference |
| Accuracy | Fraction of correct classes; inspect class imbalance |
| F1 | Precision/recall combination at the declared/validation-selected threshold |

Our `r2` is not squared Pearson correlation. See DATA_CONTEXT.md before
comparing with an upstream paper that uses a different definition.

### 21.2 Read the run record

```bash
uv run python - "$results_root/mrl/residual/latest/run.json" <<'PY'
import json
import sys
with open(sys.argv[1]) as handle:
    run = json.load(handle)
for key in ("diagnostic", "model", "variant", "commit", "uncommitted_changes", "rows_used"):
    print(key, ":", run.get(key))
print("Settings:", json.dumps(run.get("settings", {}), indent=2))
print("Performance:", json.dumps(run.get("performance", {}), indent=2))
print("Probe warnings:", run.get("provenance", {}).get("probe_warnings", {}))
PY
```

`elapsed_seconds` begins at input loading, not package installation.
`process_peak_rss_bytes` is the process memory high-water mark, including
imports and earlier sequential work. Divide by `1024**2` for MiB. It is not
an isolated GPU/model allocation or a promise for another machine. Use separate
processes, or `/usr/bin/time -v` before a command, for isolated measurements.

A saved historical run's provenance is not updated merely because the source
code is later edited. Rerunning writes a new run, in a folder of its own, next
to the earlier one, which keeps its record.

### 21.3 Combine selected scalar results

```bash
uv run python -m shared.report \
  "$results_root/mrl/residual/latest/results.tsv" \
  "$results_root/mrl/decodability/latest/results.tsv" \
  --out "$results_root/report/results.tsv"
```

This concatenates compatible scalar files. A path into an experiment folder,
as above, is read from its newest run. It does not refit, average or interpret
the rows; a row repeated exactly in several files (such as the `qc_features`
baseline rows that every model's residual run carries) is written once, and
the command says how many. Coordinate/group/prediction TSVs have different
schemas and must not be passed to `shared.report`.

Without explicit input paths, `shared.report` joins the newest run of every
experiment in the standard native results layout under `HACKATHON_DATA`
(`--all-runs`: every run). This guide's explicit `--out` folders are elsewhere;
supply their scalar paths as above.

### 21.4 View and share results

In WSL, open the output folder in Windows Explorer if available:

```bash
explorer.exe "$(wslpath -w "$results_root")"
```

On Linux, use your file manager or transfer the output folder to a machine
with an image viewer. A terminal-only machine does not need a GUI to generate
the figures. Share each relevant run folder with its `run.json`, not only a
screenshot or scalar score. Preserve the accompanying source/protocol context.
Generated outputs, embeddings and data stay outside Git. Their redistribution
still depends on the applicable source terms.

### 21.5 Rerunning

Use a distinct `--out` for each model, checkpoint, layer, seed, split design
and development/full setting. No run replaces another: each run writes to a new
folder named after its start time inside `--out` (or inside its default folder
under `results/`), and `latest` points at the newest. Commands that read saved
runs (`compare`, `group_gains`, `stability`, `structure_compare`, `leakage`,
`shared.report`) take the newest run when given the experiment folder; give a
run's own folder to use an older one. The writer refuses to write into an
unrelated existing directory.

Stopping a process before its final write normally leaves the earlier
completed output in place, or no completed output for a new run. Check its
exit status and output record; do not treat an interrupted run as complete.

## 22. Choose another dataset or representation

For teaching sequence analyses:

1. Use `inventory/coverage.tsv` to identify a downloaded collection/dataset
   and representation with the splits needed by the selected diagnostic.
2. Read the dataset context and inspect its sequence/metadata rows.
3. Choose the exact model/checkpoint/layer from the inventory. Select them
   before looking at test results, or use a separately declared validation
   procedure. This CLI does not implement a general sequence-layer search.
4. Declare the real sequence task: `Regression`, `'Binary classification'`
   or `'Multi-class classification'`. A floating-point target alone does not
   establish which task it is.
5. Substitute those identifiers into the sequence command pattern and use a
   new output directory. Commands using a metadata column require that column
   to exist for that dataset.
6. Compare available, compatible controls on matched inputs. Record missing
   controls; do not substitute another model's random checkpoint.

For native analyses, use registered task metadata and a real adapter's named
variant instead. Build the actual cache with `shared.embed` if needed; a
foundation-model adapter can require weights/compute that these lightweight
examples do not (structRFM, for example, needs a GPU; on a cluster, run
`shared.embed` as a GPU job). Consult its own model card before invoking it.
`shared.embed` checks each adapter's output against the contract in
`models/README.md` when it runs, including the array types (float32 vectors
per sequence; float16 vectors and int64 offsets per nucleotide; IDs as a
string array), and refuses a wrong output before it reaches the cache.
Changing any of an adapter's files makes its cached embeddings stale: they
are refused until `shared.embed` computes them again.

The current teaching sequence reader needs train/test, with optional val;
ordinary tuning specifically requires train/val. An `all`-only family dataset
is not automatically a sequence prediction benchmark. Use the supported
ArchiveII structural workflow or define a justified new dataset/split contract.

| Command group | Current scope |
|---|---|
| Sequence diagnostics | Supported single-target sequence tasks, native or teaching inputs |
| `structure`, `maps`, `structural_suite` | Explicit `wang2026/pdb_ss` teaching demonstration |
| `archive` | Explicit `wang2026/archiveii_nr` teaching demonstration |
| `nucleotide` | Registered native single-target nucleotide tasks with the explicit label/cache contract |
| Saved-run comparators | Their documented saved-result schemas and matching-input requirements |

Not implemented here: multi-label probing, general arbitrary-format importing,
MFE calculation, model inference for the teaching files, an interactive
dashboard, automatic RNAfold/LEACE, general attribution/mutagenesis, or a full
model survey. None should be inferred from similar methods in the separate
notebook repository.

## 23. Troubleshooting

| Symptom | Check or action |
|---|---|
| `No module named diagnostics` or `shared` | Run from `project_root` with `uv run python -m ...`; do not execute from `diagnostics/` |
| Empty/incorrect paths after opening a new terminal | Repeat section 2 variables and section 4 arrays; quote expansions |
| Bash waits at a `>` prompt | Check unfinished `\`, quote, array or heredoc; Ctrl+C abandons an incomplete command |
| Missing `matplotlib` or `umap` | Run `uv sync --frozen --extra visualization`; use `uv run --extra visualization ...` for plotting commands |
| Missing `config.toml` | `--demo-root` must name the teaching root, not its `data/` folder or the main project |
| Missing NPZ/NPY/run files | Check the exact model/checkpoint/dataset/split/layer against inventory and required packages |
| Teaching task error | Supply the exact supported `--task` for sequence analyses; structural examples have their own route |
| Stale native cache or ID/offset mismatch (`the entry is stale: adapter_hash changed`) | The adapter's files changed since the embeddings were computed (any edit counts), or the data root is wrong. Run `shared.embed` again; do not edit validity hashes to silence the check |
| `the adapter's ... array has dtype ...` or `id array is an object array` | The adapter breaks the output contract in `models/README.md`; fix the adapter (float32 per sequence, float16 + int64 offsets per nucleotide, string IDs) |
| Where are my results? | In a new folder per run, named after its start time, inside the `--out` folder (or its default under `results/`); `latest` points at the newest. Section 21.1 |
| `need at least two rows in the held-out group` | That group has fewer than two rows, so it can't be scored on its own; `--all-held-out` records it as failed and goes on |
| `... sequences belong to more than one <column> group` | The same sequence is in two groups and could land on both sides of the held-out split; deduplicate or regroup first. Repeats within one group are fine |
| `no split of the remaining groups ... keeps every class on both sides` | Too few groups per class for a classification holdout: some class has no group left for training or validation |
| `documented suspect Orthrus layer` | Trained Orthrus `body_1` to `body_5` are known to hold broken values; choose `stem`, `body_6` or the untrained twin |
| `no paired comparison` or `no score plot` from `compare` | The chosen `--metric` doesn't belong to the runs' task; omit `--metric` to use the task's primary metric |
| Constant length skipped | Expected on fixed-length inputs; read `skipped_properties` in the run record |
| Unknown metadata or unseen category | Inspect columns/categories; choose the right dataset or provide justified complete metadata |
| Chosen alpha at grid boundary | Inspect recorded validation sensitivity; it is not automatically a failed run or a reason to tune on test |
| Logistic convergence warning | Inspect selected-fit status and candidate warnings; a declared `--max-iter 5000` can be tried in a new run, with no guarantee of resolution |
| `Failed to hardlink` from uv | It normally falls back to copying; `export UV_LINK_MODE=copy` makes that choice explicit |
| Slow fitting, high CPU | Set thread variables from section 2 before Python starts; inherited running processes need a restart for new environment values |
| RAM exhaustion or `MemoryError` | Inspect array sizes; use sequence development sampling/capped ArchiveII where appropriate; do not confuse a plot-point cap with a loading cap |
| `refusing to write runs into unrelated directory` | `--out` names a folder that holds other things than runs of this analysis; choose a new folder. Runs are only added, never replaced |
| Different paired-input hashes/IDs | Compare compatible runs; do not relabel or reorder files to force acceptance |
| Wrong MMseqs ID format/alignment/hash | Obtain the exact supported report inputs and provenance; do not guess positions |
| Empty scalar file | Some descriptive commands intentionally write no scalar scores; inspect their additional artifacts |

For a long-running process, inspect activity from a second WSL terminal:

```bash
ps -eo pid,etime,pcpu,pmem,args | grep -E '[d]iagnostics\.'
```

Elapsed time is not proof of a hang. On an eight-thread machine, a value near
800% CPU means substantial CPU activity. Some operations read large arrays
before printing their next message. Use Ctrl+C in the original terminal if
you decide to stop; resume only completed/missing stages as in section 17.
There is no GPU requirement for these precomputed-data diagnostics.

Development row caps reduce fitting size after loading/validation; they do
not guarantee that a large embedding file can be loaded on a low-memory
machine. Likewise, an ArchiveII training cap does not remove its initial
selected-layer matrix from RAM. Check actual array headers and process memory.

## 24. Suggested routes through the manual

You do not need to run every method on every dataset.

| Goal | Sections |
|---|---|
| Check the installation without downloading model outputs | 2, 5 |
| First embedding analysis | 2-4, 6-10, 21 |
| Investigate experimental-library effects | 6, 8, 11, 20 |
| Check a known shortcut or WP1 similarity finding | 12 or 13 |
| Explore local structure information | 15-17 |
| Test a new RNA family | 18 |
| Understand the native nucleotide data/cache contract | 19 |
| Adapt an analysis to another available dataset/model | 22 |

A useful first report states: the question; exact dataset/model/checkpoint/
layer; input and split sizes; control results; metric with uncertainty;
warnings and limitations; and the path to the saved run record. For numerical
definitions use [PROBE.md](PROBE.md), for biological caveats use
[DATA_CONTEXT.md](DATA_CONTEXT.md), and for already exercised examples use
[VALIDATION.md](VALIDATION.md). [DEMO.md](DEMO.md) remains the shorter command
catalogue; this manual is the step-by-step usage reference.
