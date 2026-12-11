"""Native single-target nucleotide evaluation using an explicitly declared label format."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from diagnostics.common import arguments, save, start_record
from shared.cache import entry_path, load_nucleotide_embeddings, resolve_layer
from shared.data import get_dataset_info
from shared.grouped_probe import grouped_probe
from shared.nucleotide_labels import flatten_labels
from shared.probe import result_rows
from shared.split_hash import split_hash


def load_native(args):
    started = start_record()
    if args.ignore_label is not None and not np.isfinite(args.ignore_label):
        raise ValueError("ignore-label must be a finite numeric sentinel; NaN is already unlabelled")
    if args.demo_root or args.checkpoint or args.layer or args.task or args.max_rows:
        raise ValueError("native nucleotide evaluation uses registered metadata and cache variants")
    info = get_dataset_info(args.collection, args.dataset)
    if not {"train", "test"} <= set(info["splits"]):
        raise ValueError("native nucleotide evaluation needs train and test splits")
    task = info["task_type"]
    if task not in ("Token classification", "Token regression", "Regression (nucleotide-level)"):
        raise ValueError("metadata must explicitly declare a supported nucleotide-level task")
    column = args.label_col or info["label_col"]
    if not isinstance(column, str):
        raise ValueError("select one --label-col for multi-target metadata")
    allowed_labels = info["label_col"] if isinstance(info["label_col"], list) else [info["label_col"]]
    if column not in allowed_labels:
        raise ValueError("label column is not declared in dataset metadata")
    tables, inputs, decoded, records, hashes = {}, {}, {}, {}, {}
    seq_col = args.seq_col
    for split in ("train", "val", "test"):
        if split not in info["splits"]:
            continue
        rows, vectors, offset = load_nucleotide_embeddings(args.model, args.variant, args.collection,
            args.dataset, split, seq_col=seq_col, max_bytes=args.max_embedding_bytes)
        columns = info["seq_col"]
        columns = [columns] if isinstance(columns, str) else columns
        selected_col = seq_col or columns[0]
        target = flatten_labels(rows, selected_col, column, offset, label_format=args.label_format,
                                ignore_label=args.ignore_label)
        mask = target["labelled"]
        if not mask.any():
            raise ValueError(f"{split}: no labelled nucleotides")
        tables[split] = rows
        decoded[split] = {k: a[mask] for k, a in target.items() if k != "labelled"}
        inputs[split] = (vectors[mask], target["target"][mask], target["rna"][mask])
        hashes[split] = split_hash(rows, columns)
        folder = entry_path(args.model, args.variant, "nucleotide",
                            resolve_layer(args.model, args.variant, -1),
                            args.collection, args.dataset,
                            info["major_version"], split, selected_col)
        records[split] = json.loads((folder/"run.json").read_text(encoding="utf-8"))
    kind = "continuous"
    if task == "Token classification":
        if any((y != np.floor(y)).any() for _, y, _ in inputs.values()):
            raise ValueError("token classification labels must be integer codes")
        classes = np.unique(inputs["train"][1])
        kind = "binary" if len(classes) == 2 else "multiclass"
    bundle = {"tables": tables, "info": info, "provenance": {"source": "native_nucleotide_cache",
              "source_runs": records, "split_hashes": hashes, "task_type": task,
              "label_column": column, "sequence_column": selected_col,
              "label_format": args.label_format, "ignore_label": args.ignore_label}, **started}
    return bundle, inputs, decoded, kind


def main():
    parser = arguments(__doc__)
    parser.add_argument("--seq-col")
    parser.add_argument("--label-col")
    parser.add_argument("--label-format", choices=("array", "json"), default="array")
    parser.add_argument("--ignore-label", type=float)
    parser.add_argument("--max-embedding-bytes", type=int, default=2*1024**3,
                        help="approximate memory limit in bytes: refuses a float16 cache array above it "
                             "before loading, and refuses the probe if its estimated peak (the loaded float16 "
                             "arrays plus float64 standardised copies of training and scored rows, see "
                             "shared.grouped_probe.working_bytes) is above it")
    args = parser.parse_args()
    bundle, inputs, decoded, kind = load_native(args)
    result = grouped_probe(kind, inputs["train"], inputs.get("val"), inputs["test"], max_iter=args.max_iter,
                           max_bytes=args.max_embedding_bytes)
    base = {"diagnostic": "nucleotide", "collection": args.collection, "dataset": args.dataset,
            "split_hash": bundle["provenance"]["split_hashes"]["test"], "model": args.model,
            "variant": args.variant, "target": bundle["provenance"]["label_column"], "quantity": "score"}
    predictions = pd.DataFrame({"id": decoded["test"]["rna"], "position": decoded["test"]["position"],
                                "target": decoded["test"]["target"]})
    if result["prediction"].ndim == 1:
        predictions["prediction"] = result["prediction"]
    else:
        for i in range(result["prediction"].shape[1]):
            predictions[f"class_{i}"] = result["prediction"][:, i]
    details = {k: v for k, v in result.items() if k not in ("prediction", "target", "scores")}
    # Label changes need provenance even when the sequence-only cache stays valid.
    label_hashes = {}
    for split, data in decoded.items():
        digest = hashlib.sha256()
        # Include IDs and coordinates, so moving a missing position changes the hash
        # even if the remaining numeric labels happen to be identical.
        digest.update(json.dumps(data["rna"].tolist(), ensure_ascii=True).encode("utf-8"))
        digest.update(np.asarray(data["position"], dtype="<i8").tobytes())
        digest.update(np.asarray(data["target"], dtype="<f8").tobytes())
        label_hashes[split] = digest.hexdigest()
    save(args, bundle, "nucleotide", result_rows(result, **base),
         extra={"grouped_probe": details, "label_hashes": label_hashes, "bootstrap_unit": "whole_RNA"},
         artifacts={"nucleotide_predictions.tsv": predictions,
                    "alpha_curve.tsv": pd.DataFrame(result["alpha_curve"])})


if __name__ == "__main__":
    main()
