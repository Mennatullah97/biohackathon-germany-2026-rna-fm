"""The embedding runner: embeds every split of a dataset with one model adapter,
and puts the embeddings into the cache. Run it from the repository root:

    uv run python -m shared.embed <model> <collection> <dataset>

It starts the adapter once per split and sequence column, through the contract
in models/README.md, and writes the cache as "Embedding cache" in
shared/README.md says. It skips an entry that is up to date.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from shared.cache import adapter_hash, check_entry, entry_path, resolve_layer
from shared.data import ROOT, get_dataset_info, load_dataset
from shared.split_hash import split_hash


def now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()


def run_adapter(model, variant, level, layer, device, sequences, work):
    """Runs the adapter in its own environment on sequences, a table with the
    columns id and sequence. Returns the folder with its output."""
    sequences.to_csv(work / "input.tsv", sep="\t", index=False)
    out = work / "out"
    out.mkdir()
    env = {**os.environ, "ADAPTER_INPUT": str(work / "input.tsv"),
           "ADAPTER_OUT": str(out), "ADAPTER_VARIANT": variant,
           "ADAPTER_LEVEL": level,
           "ADAPTER_LAYERS": "-1" if layer is None else str(layer),
           "ADAPTER_DEVICE": device}
    env.pop("VIRTUAL_ENV", None)  # the runner's environment, not the adapter's
    command = ["uv", "run", "--project", f"models/{model}", "python",
               f"models/{model}/adapter.py"]
    if subprocess.run(command, cwd=ROOT, env=env, check=False).returncode:
        sys.exit(f"the adapter {model} failed")
    return out


# The dtypes of embeddings.npz, by level, as the contract in models/README.md says.
DTYPES = {"sequence": {"embedding": np.float32},
          "nucleotide": {"embedding": np.float16, "offset": np.int64}}


def check_output(out, sequences, level):
    """Stops unless the adapter gave every input row its embedding, in the
    array dtypes of the contract."""
    with np.load(out / "embeddings.npz") as npz:
        try:
            ids = npz["id"]
        except ValueError:  # an object array, which needs pickle to load
            sys.exit("the adapter's id array is an object array, not a string array")
        if ids.dtype.kind != "U":
            sys.exit(f"the adapter's id array has dtype {ids.dtype}, not a string array")
        for name, dtype in DTYPES[level].items():
            if name not in npz.files:
                sys.exit(f"the adapter wrote no {name} array")
            if npz[name].dtype != dtype:
                sys.exit(f"the adapter's {name} array has dtype {npz[name].dtype}, "
                         f"not {np.dtype(dtype)} at {level} level")
        if ids.tolist() != sequences["id"].tolist():
            sys.exit("the adapter's id array differs from its input's")
        expected = len(sequences)
        if level == "nucleotide":
            lengths = sequences["sequence"].str.len().to_numpy()
            offset = np.concatenate([[0], np.cumsum(lengths)])
            if not np.array_equal(npz["offset"], offset):
                sys.exit("the adapter's offset array doesn't match the sequence lengths")
            expected = offset[-1]
        if len(npz["embedding"]) != expected:
            sys.exit(f"the adapter gave {len(npz['embedding'])} embedding rows, "
                     f"not {expected}")


def embed(model, collection, dataset, variant, level, layer, device):
    try:
        resolved = resolve_layer(model, variant, layer)
    except ValueError as error:
        sys.exit(str(error))
    info = get_dataset_info(collection, dataset)
    provenance = {"commit": git("rev-parse", "HEAD"),
                  "uncommitted_changes": bool(git("status", "--porcelain"))}
    current_adapter_hash = adapter_hash(model)
    for split in info["splits"]:
        rows = load_dataset(collection, dataset, split)
        current = {"split_hash": split_hash(rows, info["seq_col"]),
                   "adapter_hash": current_adapter_hash}
        for seq_col in info["seq_col"]:
            path = entry_path(model, variant, level, resolved, collection, dataset,
                              info["major_version"], split, seq_col)
            if check_entry(path, current) is None:
                print(f"up to date: {path}")
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            started = now()
            # A run that crashes leaves no entry: the output becomes the entry
            # only once it is complete.
            with tempfile.TemporaryDirectory(prefix=f".{seq_col}.", dir=path.parent) as work:
                sequences = rows[["id", seq_col]].rename(columns={seq_col: "sequence"})
                out = run_adapter(model, variant, level, resolved, device, sequences, Path(work))
                check_output(out, sequences, level)
                run = {"model": model, "variant": variant, "level": level,
                       "layer": resolved,
                       "collection": collection, "dataset": dataset,
                       "major_version": info["major_version"], "split": split,
                       "seq_col": seq_col, **current, **provenance,
                       "device": device, "started": started, "ended": now()}
                (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
                if path.exists():
                    shutil.rmtree(path)
                out.rename(path)
            print(f"wrote {path}")


def main():
    parser = argparse.ArgumentParser(
        description="Embed every split of a dataset with one model adapter.")
    parser.add_argument("model", help="the adapter's folder in models/")
    parser.add_argument("collection")
    parser.add_argument("dataset")
    parser.add_argument("--variant", default="default")
    parser.add_argument("--level", default="sequence", choices=("sequence", "nucleotide"))
    parser.add_argument("--layer", type=int, default=-1,
                        help="the layer to embed, as in ADAPTER_LAYERS: -1 is the last layer")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if not (ROOT / "models" / args.model / "adapter.py").is_file():
        sys.exit(f"there is no adapter models/{args.model}/adapter.py")
    embed(args.model, args.collection, args.dataset, args.variant, args.level,
          args.layer, args.device)


if __name__ == "__main__":
    main()
