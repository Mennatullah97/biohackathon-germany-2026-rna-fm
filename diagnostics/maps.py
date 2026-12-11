"""Evaluate one declared attention head/pair channel on PDB structures.

The head/channel is specified before running; only its contact threshold is
chosen on VL1. TS is evaluation. Maps are memory-mapped one RNA at a time.
"""

import json
import hashlib
from pathlib import Path
import tempfile
import tomllib

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from diagnostics.common import arguments, representation_variant, save, start_record
from diagnostics.structure import gold_records
from shared.probe import RESAMPLES
from shared.split_hash import split_hash


def correct_map(matrix):
    matrix = (matrix + matrix.T) / 2
    overall = matrix.mean()
    if overall != 0:
        matrix = matrix - np.outer(matrix.mean(axis=1), matrix.mean(axis=0)) / overall
    return matrix


def contact_counts(y, scores, threshold):
    predicted = scores >= threshold
    return np.array([np.sum(predicted & y), np.sum(predicted & ~y), np.sum(~predicted & y)])


def f1(counts):
    tp, fp, fn = counts
    denominator = 2*tp + fp + fn
    return float(2*tp/denominator) if denominator else 0.


def read_index(folder, kind):
    """IDs, lengths, offsets and layer names of a map folder. Layer names are
    compared as text, as --layer gives them, even if index.npz stores integers."""
    with np.load(folder/"index.npz") as z:
        layers = [str(layer) for layer in z["attn_layer" if kind == "attention" else "pair_layer"].tolist()]
        return z["id"], z["length"], z["offset"], layers


def select_head(folder, table, gold, kind, candidate_layers, candidate_units, separation):
    """Macro-RNA AUPRC on VL1 only; no TS file is opened here."""
    ids, lengths, offsets, layers = read_index(folder, kind)
    if ids.tolist() != table.id.tolist() or not np.array_equal(lengths, table.sequence.str.len()):
        raise ValueError("validation map IDs/lengths differ from input")
    array = np.load(folder/f"{kind}.npy", mmap_mode="r")
    if not np.array_equal(np.diff(offsets), lengths**2) or offsets[0] != 0 or offsets[-1] != len(array):
        raise ValueError("validation map offsets differ from RNA squared lengths")
    selected_layers = [str(layer) for layer in candidate_layers] if candidate_layers else layers
    units = candidate_units if candidate_units is not None else list(range(array.shape[-1]))
    if not set(selected_layers) <= set(layers) or not units or any(not 0 <= u < array.shape[-1] for u in units):
        raise ValueError("invalid validation candidate layers/units")
    scores = []
    for layer in selected_layers:
        for unit in units:
            per_rna = []
            for i, id_ in enumerate(ids):
                length = int(lengths[i])
                pairs, resolved = gold[str(id_)]
                if len(resolved) != length:
                    raise ValueError("validation gold length differs")
                matrix = correct_map(np.asarray(array[offsets[i]:offsets[i+1], layers.index(layer), unit],
                                               dtype=float).reshape(length, length))
                a, b = np.triu_indices(length, k=separation)
                valid = resolved[a] & resolved[b]
                target = np.zeros((length, length), dtype=bool)
                if pairs.size:
                    if pairs.min() < 0 or pairs.max() >= length:
                        raise ValueError("validation gold pair outside sequence")
                    target[pairs[:, 0], pairs[:, 1]] = True
                    target[pairs[:, 1], pairs[:, 0]] = True
                y, values = target[a[valid], b[valid]], matrix[a[valid], b[valid]]
                if not np.isfinite(values).all():
                    raise ValueError("nonfinite validation map")
                if y.any() and (~y).any():
                    per_rna.append(average_precision_score(y, values))
            if per_rna:
                scores.append({"layer": layer, "unit": unit, "validation_auprc_macro_rna": np.mean(per_rna),
                               "n_validation_rnas": len(per_rna)})
    if not scores:
        raise ValueError("no candidate head has evaluable validation RNAs")
    result = pd.DataFrame(scores)
    winner = result.validation_auprc_macro_rna.idxmax()
    result["chosen"] = result.index == winner
    return str(result.loc[winner, "layer"]), int(result.loc[winner, "unit"]), result


def main():
    parser = arguments(__doc__)
    parser.add_argument("--kind", choices=("attention", "pair"), default="attention")
    parser.add_argument("--unit", type=int, help="fixed head/channel index")
    parser.add_argument("--select-head", action="store_true", help="select a layer/unit on VL1 only")
    parser.add_argument("--candidate-layers", nargs="+")
    parser.add_argument("--candidate-units", nargs="+", type=int)
    parser.add_argument("--min-separation", type=int, default=4)
    args = parser.parse_args()
    started = start_record()
    if not args.demo_root or not args.checkpoint or not args.out:
        parser.error("requires --demo-root, --checkpoint and --out")
    if not args.select_head and (not args.layer or args.unit is None):
        parser.error("fixed-head mode requires --layer and --unit")
    if args.select_head and args.unit is not None:
        parser.error("use --candidate-units for validation selection, not --unit")
    if not args.select_head and (args.candidate_layers or args.candidate_units):
        parser.error("candidate lists require --select-head")
    if (args.collection, args.dataset) != ("wang2026", "pdb_ss") or args.max_rows:
        parser.error("supports full wang2026/pdb_ss only")
    if args.min_separation < 1:
        parser.error("--min-separation must be positive")
    root = args.demo_root.resolve()
    with (root / "config.toml").open("rb") as f:
        config = tomllib.load(f)
    def path(section, key):
        p = Path(config[section][key])
        return p if p.is_absolute() else root / p
    gold_path = path("data", "goldstandard") / "wang2026_pdb_ss_basepairs.npz"
    gold = gold_records(gold_path)
    selection = pd.DataFrame()
    if args.select_head:
        table = pd.read_csv(path("data", "inputs")/"wang2026/pdb_ss/v1/vl1.tsv.gz", sep="\t", dtype={"id": str})
        folder = (path("precomputed_results", "precomputed_maps") / args.model / args.checkpoint /
                  "wang2026/pdb_ss/v1/vl1/sequence")
        candidates = args.candidate_layers or ([args.layer] if args.layer else None)
        args.layer, args.unit, selection = select_head(folder, table, gold, args.kind, candidates,
                                                      args.candidate_units, args.min_separation)
        print(f"VL1 selected {args.layer}, unit {args.unit}", flush=True)
    sets, tables, records, example = {}, {}, {}, None
    for split in ("vl1", "ts"):
        table = pd.read_csv(path("data", "inputs") / "wang2026/pdb_ss/v1" / f"{split}.tsv.gz",
                            sep="\t", dtype={"id": str})
        folder = (path("precomputed_results", "precomputed_maps") / args.model / args.checkpoint /
                  "wang2026/pdb_ss/v1" / split / "sequence")
        ids, lengths, offsets, layers = read_index(folder, args.kind)
        if ids.tolist() != table.id.tolist() or not np.array_equal(lengths, table.sequence.str.len()):
            raise ValueError("map index and sequences differ")
        if args.layer not in layers:
            raise ValueError(f"choose --layer from {layers}")
        array = np.load(folder / f"{args.kind}.npy", mmap_mode="r")
        if not np.array_equal(np.diff(offsets), lengths**2) or offsets[0] != 0 or offsets[-1] != len(array):
            raise ValueError("map offsets differ from RNA squared lengths")
        if not 0 <= args.unit < array.shape[-1]:
            raise ValueError("head/channel index outside map array")
        observations = []
        for i, id_ in enumerate(ids):
            length = int(lengths[i])
            matrix = array[offsets[i]:offsets[i+1], layers.index(args.layer), args.unit]
            matrix = correct_map(np.asarray(matrix, dtype=np.float64).reshape(length, length))
            if not np.isfinite(matrix).all():
                raise ValueError("nonfinite map scores")
            pairs, resolved = gold[str(id_)]
            if len(resolved) != length or (pairs.size and (pairs.min() < 0 or pairs.max() >= length)):
                raise ValueError("gold structure length/indices differ from map")
            target = np.zeros((length, length), dtype=bool)
            if pairs.size:
                target[pairs[:, 0], pairs[:, 1]] = True
                target[pairs[:, 1], pairs[:, 0]] = True
            a, b = np.triu_indices(length, k=args.min_separation)
            valid = resolved[a] & resolved[b]
            y, values = target[a[valid], b[valid]], matrix[a[valid], b[valid]]
            if not len(y):
                continue
            observations.append((str(id_), y, values))
            if split == "ts" and example is None:
                example = (str(id_), target, matrix)
        sets[split], tables[split] = observations, table
        records[split] = {"folder": str(folder), "source_run": json.loads((folder / "run.json").read_text())}
    if set(tables["vl1"].id) & set(tables["ts"].id):
        raise ValueError("validation and test RNA IDs overlap")
    val_y = np.concatenate([y for _, y, _ in sets["vl1"]])
    val_scores = np.concatenate([s for _, _, s in sets["vl1"]])
    thresholds = np.unique(np.quantile(val_scores, np.linspace(0, 1, 101)))
    threshold = float(max(thresholds, key=lambda t: f1(contact_counts(val_y, val_scores, t))))
    per_rna = []
    for id_, y, values in sets["ts"]:
        counts = contact_counts(y, values, threshold)
        per_rna.append({"id": id_, "candidate_pairs": len(y), "positive_pairs": int(y.sum()),
                        "tp": counts[0], "fp": counts[1], "fn": counts[2], "f1": f1(counts),
                        "auprc": average_precision_score(y, values) if y.any() else np.nan})
    per_rna = pd.DataFrame(per_rna)
    counts = per_rna[["tp", "fp", "fn"]].to_numpy()
    rng = np.random.default_rng(0)
    boot_f1, boot_ap = [], []
    for _ in range(RESAMPLES):
        selected = rng.integers(len(per_rna), size=len(per_rna))
        boot_f1.append(f1(counts[selected].sum(axis=0)))
        boot_ap.append(per_rna.auprc.to_numpy()[selected].mean() if per_rna.auprc.notna().all()
                       else np.nanmean(per_rna.auprc.to_numpy()[selected]))
    bundle = {"tables": {"train": tables["vl1"], "test": tables["ts"]},
              "provenance": {"source": "teaching_maps", "splits": records,
                             "gold_sha256": hashlib.sha256(gold_path.read_bytes()).hexdigest(),
                             "validation_split_hash": split_hash(tables["vl1"], "sequence"),
                             "selection": "layer/unit and threshold chosen on VL1" if args.select_head else
                                          "fixed layer/unit; threshold chosen on VL1"}, **started}
    rows = []
    for metric, value, bootstrap in (("f1_micro", f1(counts.sum(axis=0)), boot_f1),
                                     ("auprc_macro_rna", per_rna.auprc.mean(), boot_ap)):
        lo, hi = np.nanpercentile(bootstrap, [2.5, 97.5])
        rows.append({"diagnostic": "maps", "collection": args.collection, "dataset": args.dataset,
                     "split_hash": split_hash(tables["ts"], "sequence"), "model": args.model,
                     "variant": representation_variant(args)+f"__{args.kind}_{args.unit}",
                     "target": "base_pair", "quantity": "score",
                     "metric": metric, "value": value, "ci_low": lo, "ci_high": hi,
                     "n_train": len(tables["vl1"]), "n_test": len(tables["ts"])})
    with tempfile.TemporaryDirectory() as work:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        axes[0].imshow(example[1], cmap="Greys", origin="lower")
        axes[0].set_title("Gold base pairs: " + example[0])
        axes[1].imshow(example[2], cmap="viridis", origin="lower")
        axes[1].set_title("Symmetrized, APC-corrected scores")
        fig.tight_layout()
        image = Path(work) / "example.png"
        fig.savefig(image, dpi=150)
        plt.close(fig)
        save(args, bundle, "maps", rows, extra={"threshold": threshold, "bootstrap_unit": "whole_RNA",
             "counts_unit": "RNA", "correction": "symmetrize_then_APC"},
             artifacts={"per_rna.tsv": per_rna, "example.png": image, "selection.tsv": selection})


if __name__ == "__main__":
    main()
