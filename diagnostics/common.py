"""Validated inputs and run records shared by the WP3 commands.

Native cache access retains shared.cache's checks. --demo-root explicitly
reads Lambert's teaching files, never manufactures an adapter/cache hash.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile
import time
import tomllib
import warnings
import zipfile

import numpy as np
import pandas as pd

from shared.split_hash import split_hash

ROOT = Path(__file__).resolve().parents[1]


def start_record():
    return {"_started_clock": time.perf_counter(),
            "_started_at": datetime.now(timezone.utc).isoformat()}


def process_peak_memory():
    """OS-reported process high-water mark, not a Python-only allocation count."""
    if platform.system() == "Windows":
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ("PeakWorkingSetSize", "WorkingSetSize",
                "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
        record = Counters()
        record.cb = ctypes.sizeof(record)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        if psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(record), record.cb):
            return int(record.PeakWorkingSetSize)
        return None
    import resource
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if platform.system() == "Darwin" else value * 1024)


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("model")
    parser.add_argument("collection")
    parser.add_argument("dataset")
    parser.add_argument("--variant", default="default")
    parser.add_argument("--demo-root", type=Path, help="explicit teaching-demo repository root")
    parser.add_argument("--checkpoint", help="exact teaching checkpoint folder name")
    parser.add_argument("--layer", help="explicit teaching embedding layer name")
    parser.add_argument("--task", choices=("Regression", "Binary classification", "Multi-class classification"),
                        help="required for teaching files: do not infer task from label dtype")
    parser.add_argument("--max-rows", type=int, help="development only: maximum rows PER split")
    parser.add_argument("--max-iter", type=int, default=1000,
                        help="logistic solver iteration cap; recorded separately from probe selection")
    parser.add_argument("--out", type=Path, help="explicit output directory")
    return parser


def _validate(rows, embedding):
    if rows.id.isna().any() or rows.id.duplicated().any():
        raise ValueError("RNA identifiers must be present and unique within each split")
    if embedding.ndim != 2 or len(embedding) != len(rows) or embedding.shape[1] == 0:
        raise ValueError(f"expected (RNAs, dimensions), got {embedding.shape}")
    if not np.isfinite(embedding).all():
        raise ValueError("embedding contains NaN or infinity")
    if np.max(np.abs(embedding), initial=0) > 1e8:
        warnings.warn("very large embedding values: inspect extraction and numerical stability")


def read_layer(path, layer, nucleotide=False):
    """Stream one layer from a C-order NPY inside NPZ; retain no all-layer copy.

Zip compression still requires reading all bytes, but RAM holds only selected
float32 vectors and a bounded raw block. This is not a nucleotide loader.
"""
    with np.load(path, allow_pickle=False) as z:
        ids = z["id"].astype(str)
        names = z["layer"].astype(str).tolist() if "layer" in z else None
    with zipfile.ZipFile(path) as archive, archive.open("embedding.npy") as f:
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
        else:
            raise ValueError(f"unsupported NPY version {version}")
        if fortran or dtype.hasobject or dtype.kind != "f" or len(shape) not in (2, 3):
            raise ValueError("expected a C-order floating-point sequence embedding")
        if len(shape) == 3:
            if names is None or len(names) != shape[1] or layer not in names:
                raise ValueError(f"choose --layer from {names}")
            li = names.index(layer)
        elif layer is not None and names is not None and names != [layer]:
            raise ValueError(f"choose --layer from {names}")
        if not nucleotide and shape[0] != len(ids):
            raise ValueError("embedding row count differs from id count")
        out = np.empty((shape[0], shape[-1]), dtype=np.float32)
        width = int(np.prod(shape[1:])) * dtype.itemsize
        block_rows = max(1, (8 * 1024**2) // width)
        for start in range(0, shape[0], block_rows):
            n = min(block_rows, shape[0] - start)
            raw = f.read(n * width)
            if len(raw) != n * width:
                raise ValueError("truncated embedding array")
            block = np.frombuffer(raw, dtype=dtype).reshape((n, *shape[1:]))
            out[start:start+n] = block[:, li] if len(shape) == 3 else block
    return ids, out


def _demo(args, splits=("train", "val", "test")):
    if not args.checkpoint or not args.task:
        raise ValueError("--demo-root requires --checkpoint and --task")
    if (args.model.lower().startswith("orthrus")
            and args.checkpoint.startswith("orthrus-4-track@1326c689")
            and args.layer in {f"body_{i}" for i in range(1, 6)}):
        raise ValueError("documented suspect Orthrus layer; choose a different representation")
    root = args.demo_root.resolve()
    with (root / "config.toml").open("rb") as f:
        config = tomllib.load(f)
    def configured(section, key):
        p = Path(config[section][key])
        return p if p.is_absolute() else root / p
    index = pd.read_csv(configured("data", "subsets") / "index.tsv", sep="\t")
    index = index[(index.collection == args.collection) & (index.dataset == args.dataset)]
    tables, vectors, records = {}, {}, {}
    for split in splits:
        hit = index[index.split == split]
        if hit.empty:
            continue
        if len(hit) != 1:
            raise ValueError("ambiguous teaching subset version")
        row = hit.iloc[0]
        rel = Path(args.collection) / args.dataset / row.major_version
        rows = pd.read_csv(configured("data", "inputs") / rel / f"{split}.tsv.gz",
                           sep="\t", dtype={"id": str})
        cov = pd.read_csv(configured("data", "covariates") / rel / f"{split}.tsv.gz",
                          sep="\t", dtype={"id": str})
        if rows.id.tolist() != cov.id.tolist() or cov.id.duplicated().any():
            raise ValueError(f"{split}: input and covariate identifiers differ")
        rows = rows.join(cov.drop(columns=[c for c in cov if c in rows]))
        folder = (configured("precomputed_results", "precomputed") / args.model /
                  args.checkpoint / rel / split / row.seq_col)
        run = json.loads((folder / "run.json").read_text())
        for key, expected in (("model", args.model), ("collection", args.collection),
                              ("dataset", args.dataset), ("split", split)):
            if run.get(key) != expected:
                raise ValueError(f"{folder}: source record disagrees on {key}")
        ids_path = configured("data", "subsets") / rel / f"{split}.ids.txt"
        digest = hashlib.sha256(ids_path.read_bytes()).hexdigest()
        if digest != row.sha256 or run.get("subset_sha256") != digest:
            raise ValueError(f"{split}: teaching subset checksum differs")
        if ids_path.read_text().splitlines() != rows.id.tolist():
            raise ValueError(f"{split}: input IDs differ from teaching subset")
        ids, x = read_layer(folder / "embeddings.npz", args.layer)
        if ids.tolist() != rows.id.tolist():
            raise ValueError(f"{split}: embedding identifiers differ from input")
        tables[split], vectors[split] = rows, x
        records[split] = {"folder": str(folder), "source_run": run}
    info = {"seq_col": ["sequence"], "label_col": "label", "task_type": args.task}
    return tables, vectors, info, {"source": "teaching_precomputed", "root": str(root),
                                  "checkpoint": args.checkpoint, "layer": args.layer,
                                  "splits": records}


def sample_splits(tables, vectors, max_rows):
    """Use the same deterministic row sample in every sequence input route.

    Sample before filtering labels; leave the caller's full tables untouched.
    """
    if max_rows is not None and max_rows < 2:
        raise ValueError("--max-rows must be at least 2")
    tables, vectors = dict(tables), dict(vectors)
    for split, rows in tables.items():
        if max_rows is not None and len(rows) > max_rows:
            selected = np.sort(np.random.default_rng(0).choice(len(rows), max_rows, replace=False))
            tables[split] = rows.iloc[selected].reset_index(drop=True)
            vectors[split] = vectors[split][selected]
    return tables, vectors


def load(args, *, splits=("train", "val", "test"), require_test=True):
    """Load complete splits once, optionally sample reproducibly for development."""
    started = start_record()
    if getattr(args, "max_iter", 1000) < 1:
        raise ValueError("--max-iter must be positive")
    if args.demo_root and getattr(args, "out", None) is None:
        raise ValueError("teaching runs require --out, separate from native cache results")
    if args.max_rows is not None and args.max_rows < 2:
        raise ValueError("--max-rows must be at least 2")
    if args.demo_root:
        tables, vectors, info, provenance = _demo(args, splits)
    else:
        if args.checkpoint or args.layer or args.task:
            raise ValueError("native inputs use the adapter variant and registered task metadata")
        from shared.cache import load_embeddings
        from shared.data import get_dataset_info
        info = get_dataset_info(args.collection, args.dataset)
        tables, vectors, records = {}, {}, {}
        for split in splits:
            if split in info["splits"]:
                tables[split], vectors[split] = load_embeddings(
                    args.model, args.variant, args.collection, args.dataset, split)
                from shared.cache import entry_path, resolve_layer
                columns = info["seq_col"]
                columns = [columns] if isinstance(columns, str) else columns
                records[split] = {}
                for column in columns:
                    folder = entry_path(args.model, args.variant, "sequence",
                                        resolve_layer(args.model, args.variant, -1),
                                        args.collection, args.dataset,
                                        info["major_version"], split, column)
                    records[split][column] = json.loads((folder / "run.json").read_text())
        provenance = {"source": "project_cache", "source_runs": records}
    required = {"train", "test"} if require_test else {"train", "val"}
    if not required <= tables.keys():
        raise ValueError(f"this workflow requires splits {sorted(required)}")
    if isinstance(info["seq_col"], str):
        info = {**info, "seq_col": [info["seq_col"]]}
    dimensions = set()
    original_hashes = {}
    for split, rows in tables.items():
        _validate(rows, vectors[split])
        dimensions.add(vectors[split].shape[1])
        original_hashes[split] = split_hash(rows, info["seq_col"])
    if len(dimensions) != 1:
        raise ValueError("embedding dimensions differ across splits")
    tables, vectors = sample_splits(tables, vectors, args.max_rows)
    provenance.update(original_split_hashes=original_hashes, max_rows_per_split=args.max_rows)
    provenance["sampled"] = args.max_rows is not None
    provenance["used_split_hashes"] = {s: split_hash(t, info["seq_col"]) for s, t in tables.items()}
    provenance["task_type"] = info["task_type"]
    return {"tables": tables, "vectors": vectors, "info": info, "provenance": provenance,
            "probe_options": {"max_iter": getattr(args, "max_iter", 1000)}, **started}


def labelled(bundle):
    """Use exactly the same finite labelled rows for every predictor."""
    tables, vectors = {}, {}
    kind = bundle["info"]["task_type"]
    for split, rows in bundle["tables"].items():
        y = rows[bundle["info"]["label_col"]]
        mask = y.notna().to_numpy(copy=True)
        if kind == "Regression":
            mask &= np.isfinite(pd.to_numeric(y, errors="raise").to_numpy(dtype=float))
        if (~mask).any():
            print(f"{split}: dropped {(~mask).sum()} missing/nonfinite labels")
        if mask.sum() < 2:
            raise ValueError(f"{split}: fewer than two labelled rows")
        tables[split] = rows.loc[mask].reset_index(drop=True)
        vectors[split] = bundle["vectors"][split][mask]
    return {**bundle, "tables": tables, "vectors": vectors}


def representation_variant(args):
    """Keep trained/random checkpoints and selected layers distinct in TSVs."""
    if args.demo_root and getattr(args, "checkpoint", None):
        return f"{args.checkpoint}__{args.layer or 'single'}"
    return args.variant


def identity(args, bundle, diagnostic, target="label"):
    """The identifying columns of results.tsv. split_hash is the test split's as
    the dataset defines it, before rows without a label are dropped, so it
    matches the dataset's own split_hash. A held-out design refreshes these
    hashes and keeps the source dataset hashes separately. A sampled run
    (--max-rows) keeps the hash of its sample, so that compare never mixes
    it with a full run."""
    provenance = bundle.get("provenance", {})
    test_hash = provenance.get("original_split_hashes", {}).get("test")
    if provenance.get("sampled") or test_hash is None:
        test_hash = split_hash(bundle["tables"]["test"], bundle["info"]["seq_col"])
    return dict(diagnostic=diagnostic, collection=args.collection, dataset=args.dataset,
                split_hash=test_hash,
                model=args.model, variant=representation_variant(args), target=target)


def probe_inputs(bundle, vectors=None, target=None):
    vectors = bundle["vectors"] if vectors is None else vectors
    col = bundle["info"]["label_col"]
    return {s: (vectors[s], rows[col].to_numpy() if target is None else target[s])
            for s, rows in bundle["tables"].items()}


def run_probe(kind, inputs, **options):
    from shared.probe import probe
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always")
        result = probe(kind, inputs["train"], inputs.get("val"), inputs["test"], **options)
    result["warnings"] = sorted(set(f"{w.category.__name__}: {w.message}" for w in messages))
    for w in messages:
        warnings.warn(str(w.message), w.category, stacklevel=2)
    return result


# Options that make a run a different experiment, with their defaults. A native
# run that sets any of them gets its own results folder (see run_folder_name),
# so that, for example, two held-out groups don't replace each other.
RUN_OPTIONS = {
    "group": None, "held_out": None, "all_held_out": False,
    "property_column": [], "categorical_property": [],
    "seq_col": None, "label_col": None, "label_format": "array", "ignore_label": None,
    "min_size": 20,
    "cleaned_dataset": None, "cleaned_collection": None, "leaked_ids": None,
    "max_rows": None, "max_iter": 1000, "alphas": None, "colours": None,
    "max_points": 3000, "seed": 0, "sample_seed": 0, "neighbors": 15,
    "min_dist": .1, "pca_only": False, "colour_limit": [],
}


def run_folder_name(args):
    """The dataset's folder name, followed by each run option that differs from
    its default: vexseq_psi+group=exon,held_out=X. Without such options, the
    dataset name alone, as before. A long or unsafe tag becomes a short hash."""
    parts = []
    for name, default in RUN_OPTIONS.items():
        value = getattr(args, name, default)
        if value is None or value == default or value is False:
            continue
        if value is True:
            parts.append(name)
            continue
        if isinstance(value, (list, tuple)):
            value = ",".join(" ".join(map(str, v)) if isinstance(v, (list, tuple)) else str(v)
                             for v in value)
        parts.append(f"{name}={value}")
    if not parts:
        return args.dataset
    tag = ",".join(parts)
    if len(tag) > 120 or any(c in tag for c in '/\\\0'):
        tag = hashlib.sha256(tag.encode()).hexdigest()[:12]
    return f"{args.dataset}+{tag}"


# A run's own folder: its start time, YYYYMMDD-HHMMSS, local time, plus -2,
# -3, ... if two runs start in the same second. The names sort in time order.
RUN_STAMP = re.compile(r"^\d{8}-\d{6}(-\d+)?$")


def is_run(folder):
    return folder.is_dir() and RUN_STAMP.match(folder.name) and (folder / "run.json").is_file()


def run_order(folder):
    """Sort key of run folders: start time, then the -2, -3, ... of runs that
    started in the same second, as numbers."""
    stamp, _, n = folder.name.partition("-")[2].partition("-")
    return folder.name[:8], stamp, int(n or 1)


def resolve_run(path):
    """The run that path names. An experiment folder (the folder a diagnostic
    was given, or its default under results/) gives its newest run; a run's own
    folder gives itself; a folder from before runs had their own folder, with
    run.json directly in it, gives itself. A file in a run (run.json,
    leaked_ids.tsv, ...) that isn't there is looked up in the newest run of its
    folder. Older runs stay readable by naming their folder."""
    path = Path(path)
    if path.is_dir():
        runs = sorted((p for p in path.iterdir() if is_run(p)), key=run_order)
        if runs and not RUN_STAMP.match(path.name):
            return runs[-1]
        if (path / "run.json").is_file():
            return path
        raise FileNotFoundError(f"{path}: no diagnostic run here")
    if not path.exists() and path.parent.is_dir():
        return resolve_run(path.parent) / path.name
    return path


def new_run_folder(base):
    """A new, not yet existing folder for one run inside base."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    folder, n = base / stamp, 1
    while folder.exists():
        n += 1
        folder = base / f"{stamp}-{n}"
    return folder


def point_latest(base, folder):
    """Points base/latest at the newest run, as a shortcut for reading its files
    by path (base/latest/results.tsv). Best effort: where symbolic links aren't
    allowed, there is no shortcut, and resolve_run still finds the newest run."""
    link = base / "latest"
    if link.exists() and not link.is_symlink():
        return
    temporary = base / f".latest-{os.getpid()}"
    try:
        temporary.symlink_to(folder.name, target_is_directory=True)
        os.replace(temporary, link)
    except OSError:
        temporary.unlink(missing_ok=True)


def save(args, bundle, diagnostic, rows, extra=None, artifacts=None):
    """Compute first, then write the run to a new folder of its own, named after
    its start time, inside the experiment folder (--out, or its default under
    results/ in the data root). No run replaces or deletes an earlier one;
    readers take the newest run of an experiment folder (resolve_run)."""
    from shared.probe import write_results
    if args.demo_root and args.out is None:
        raise ValueError("teaching runs require --out to keep them distinct from native cache results")
    if args.out:
        base = args.out.resolve()
    else:
        from shared.data import data_root
        base = (data_root() / "results" / diagnostic / args.model / args.variant
                / args.collection / run_folder_name(args))
    # Write only into a new folder or one that holds runs (from before runs had
    # their own folder too): never into an unrelated folder.
    if base.exists() and any(base.iterdir()):
        legacy = base / "run.json"
        holds_runs = any(is_run(p) for p in base.iterdir())
        if not holds_runs and not (legacy.is_file() and
                                   json.loads(legacy.read_text()).get("diagnostic") == diagnostic):
            raise ValueError(f"refusing to write runs into unrelated directory {base}")
    if args.demo_root and (base == args.demo_root.resolve() or base in args.demo_root.resolve().parents):
        raise ValueError("output must not be the input repository or its parents")
    folder = new_run_folder(base)
    def git(*command):
        result = subprocess.run(["git", "-c", f"safe.directory={ROOT.as_posix()}", *command],
                                cwd=ROOT, capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None
    import importlib.metadata
    versions = {}
    for name in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "umap-learn"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    run = {"diagnostic": diagnostic, "model": args.model, "variant": representation_variant(args),
           "collection": args.collection, "dataset": args.dataset,
           "commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(git("status", "--porcelain")),
           "ended": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
           "packages": versions, "provenance": bundle["provenance"],
           "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
           "rows_used": {s: len(t) for s, t in bundle["tables"].items()}, **(extra or {})}
    run["performance"] = {"started": bundle.get("_started_at"),
                          "elapsed_seconds": time.perf_counter()-bundle["_started_clock"] if "_started_clock" in bundle else None,
                          "process_peak_rss_bytes": process_peak_memory(),
                          "scope": "elapsed since input load; memory high-water mark of entire process"}
    run["performance"]["numerical_thread_environment"] = {
        name: os.environ[name] for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")
        if name in os.environ}
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".wp3-", dir=folder.parent) as temp:
        out = Path(temp) / "out"
        out.mkdir()
        write_results(out / "results.tsv", rows)
        (out / "run.json").write_text(json.dumps(run, indent=2, allow_nan=False) + "\n")
        for name, value in (artifacts or {}).items():
            destination = out / name
            if isinstance(value, pd.DataFrame):
                value.to_csv(destination, sep="\t", index=False)
            else:
                shutil.copyfile(value, destination)
        out.rename(folder)
    point_latest(base, folder)
    print(f"wrote {folder}")
