"""ArchiveII paired-state probes with an entire RNA family held out.

Remaining families are partitioned into train/validation groups. Every test
nucleotide is scored; an explicit training-nucleotide cap controls laptop cost.
This changes training size and is recorded, never called a full training run.
"""

import json
import hashlib
from pathlib import Path
import tomllib
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from diagnostics.common import arguments, read_layer, representation_variant, save, start_record
from diagnostics.structure import BASELINE_COLUMN, gold_records, sequence_interval, window_features
from shared.probe import ALPHAS, METRICS, choose_alpha, fit, predict, standardise
from shared.split_hash import split_hash


def family_partition(families, held_out):
    families = np.asarray(families, dtype=str)
    test = np.flatnonzero(families == held_out)
    rest = np.flatnonzero(families != held_out)
    if not len(test) or len(np.unique(families[rest])) < 2:
        raise ValueError("need the held-out family and at least two other families")
    if len(test) < 2:
        raise ValueError(f"held-out family {held_out} has a single RNA; whole-RNA intervals "
                         "require at least two test RNAs")
    train, val = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=0).split(
        np.zeros(len(rest)), groups=families[rest]))
    return {"train": rest[train], "val": rest[val], "test": test}


def load_archive(args):
    started = start_record()
    root = args.demo_root.resolve()
    with (root/"config.toml").open("rb") as f:
        config = tomllib.load(f)
    def path(section, key):
        p = Path(config[section][key])
        return p if p.is_absolute() else root/p
    rel = Path("wang2026/archiveii_nr/v1")
    rows = pd.read_csv(path("data", "inputs")/rel/"all.tsv.gz", sep="\t", dtype={"id": str})
    cov = pd.read_csv(path("data", "covariates")/rel/"all.tsv.gz", sep="\t", dtype={"id": str})
    if rows.id.duplicated().any() or rows.id.tolist() != cov.id.tolist() or cov.label.isna().any():
        raise ValueError("ArchiveII input/covariate IDs or family labels are invalid")
    rows["family"] = cov.label.astype(str)
    if args.held_out is not None and args.held_out not in set(rows.family):
        raise ValueError(f"unknown family; choose from {sorted(rows.family.unique())}")
    folder = (path("precomputed_results", "precomputed_nucleotide")/args.model/args.checkpoint/
              rel/"all/sequence")
    ids, vectors = read_layer(folder/"embeddings.npz", args.layer, nucleotide=True)
    with np.load(folder/"embeddings.npz") as z:
        offsets = z["offset"]
    if ids.tolist() != rows.id.tolist() or offsets[0] != 0 or offsets[-1] != len(vectors):
        raise ValueError("ArchiveII nucleotide IDs/offsets differ")
    if not np.array_equal(np.diff(offsets), rows.sequence.str.len()) or not np.isfinite(vectors).all():
        raise ValueError("ArchiveII lengths or embedding values are invalid")
    gold_path = path("data", "goldstandard")/"archiveii_nr_basepairs.npz"
    gold = gold_records(gold_path)
    labels, masks, groups, local, positions, rna_index = [], [], [], [], [], []
    for i, row in rows.iterrows():
        pairs, resolved = gold[row.id]
        if len(resolved) != len(row.sequence):
            raise ValueError("ArchiveII gold length differs")
        y = np.zeros(len(resolved), dtype=int)
        if pairs.size:
            if pairs.min() < 0 or pairs.max() >= len(y):
                raise ValueError("ArchiveII gold pair outside sequence")
            y[np.unique(pairs)] = 1
        labels.append(y)
        masks.append(resolved)
        groups.extend([row.id]*len(y))
        positions.append(np.arange(len(y)))
        rna_index.extend([i]*len(y))
        local.append(window_features(row.sequence))
    valid = np.concatenate(masks)
    data = {"x": vectors[valid], "local": np.concatenate(local)[valid],
            "y": np.concatenate(labels)[valid], "groups": np.asarray(groups)[valid],
            "position": np.concatenate(positions)[valid], "rna_index": np.asarray(rna_index)[valid]}
    bundle = {"tables": {"all": rows}, "provenance": {"source": "teaching_archive_nucleotide",
              "gold_sha256": hashlib.sha256(gold_path.read_bytes()).hexdigest(),
              "source_run": json.loads((folder/"run.json").read_text(encoding="utf-8")),
              "layer": args.layer, "family_column": "covariates.label"}, **started}
    return bundle, data


def evaluate_family(args, bundle, data, family):
    rows = bundle["tables"]["all"]
    rnas = family_partition(rows.family.to_numpy(), family)
    selected = {s: np.flatnonzero(np.isin(data["rna_index"], indices)) for s, indices in rnas.items()}
    if args.max_training_nucleotides and len(selected["train"]) > args.max_training_nucleotides:
        rng = np.random.default_rng(0)
        selected["train"] = np.sort(rng.choice(selected["train"], args.max_training_nucleotides, replace=False))
    y = {s: data["y"][indices] for s, indices in selected.items()}
    if any(len(np.unique(target)) != 2 for target in y.values()):
        raise ValueError("paired-state experiment needs both classes in every split")
    output = pd.DataFrame({"id": data["groups"][selected["test"]],
                           "position": data["position"][selected["test"]],
                           "paired": y["test"], "held_out": family})
    result_rows, recorded_warnings = [], {}
    for name, key in ((args.model, "x"), (BASELINE_COLUMN, "local")):
        with warnings.catch_warnings(record=True) as messages:
            warnings.simplefilter("always")
            x = {s: data[key][indices] for s, indices in selected.items()}
            alpha = choose_alpha("binary", x["train"], y["train"], (x["val"], y["val"]), max_iter=args.max_iter)
            if alpha in (ALPHAS[0], ALPHAS[-1]):
                warnings.warn("chosen alpha is at the boundary of the protocol grid")
            train, test = standardise(x["train"], x["test"])
            estimator = fit("binary", train, y["train"], alpha, max_iter=args.max_iter)
            probabilities = predict("binary", estimator, test)
        recorded_warnings[name] = sorted(set(f"{w.category.__name__}: {w.message}" for w in messages))
        for warning in messages:
            warnings.warn(str(warning.message), warning.category)
        output[name] = probabilities[:, 1]
        for metric in METRICS["binary"]:
            value, lo, hi = sequence_interval(y["test"], probabilities, output.id.to_numpy(), metric)
            result_rows.append({"diagnostic": "archive", "collection": args.collection, "dataset": args.dataset,
                                "split_hash": split_hash(rows.iloc[rnas["test"]], "sequence"),
                                "model": args.model if key == "x" else BASELINE_COLUMN,
                                "variant": representation_variant(args) if key == "x" else "radius2",
                                "target": "paired|held_out:"+family, "quantity": "score", "metric": metric,
                                "value": value, "ci_low": lo, "ci_high": hi, "alpha": alpha,
                                "n_train": len(y["train"]), "n_test": len(y["test"])})
    experiment = {"held_out": family, "status": "ok", "training_families": sorted(set(rows.iloc[rnas["train"]].family)),
                  "validation_families": sorted(set(rows.iloc[rnas["val"]].family)),
                  "n_rnas": {s: len(indices) for s, indices in rnas.items()},
                  "n_nucleotides": {s: len(indices) for s, indices in selected.items()},
                  "warnings": recorded_warnings}
    return result_rows, output, experiment


def run_families(args, bundle, data, families):
    """Evaluates each held-out family. With --all-families a family that fails
    (a single RNA, a missing class) is recorded as failed and the rest go on."""
    rows, predictions, experiments = [], [], []
    for family in families:
        print(f"ArchiveII: holding out {family}", flush=True)
        try:
            result, table, experiment = evaluate_family(args, bundle, data, family)
        except ValueError as error:
            if not args.all_families:
                raise
            print(f"ArchiveII: {family} failed: {error}", flush=True)
            experiments.append({"held_out": family, "status": "failed", "reason": str(error)})
            continue
        rows.extend(result)
        predictions.append(table)
        experiments.append(experiment)
    if not rows:
        raise ValueError(f"no held-out family succeeded: {experiments}")
    return rows, predictions, experiments


def main():
    parser = arguments(__doc__)
    parser.add_argument("--held-out", help="one RNA family label from the metadata")
    parser.add_argument("--all-families", action="store_true", help="expensive: repeat for all families")
    parser.add_argument("--max-training-nucleotides", type=int, default=20000,
                        help="training cap; 0 means uncapped. Test nucleotides are never sampled")
    args = parser.parse_args()
    if not args.demo_root or not args.checkpoint or not args.layer or not args.out:
        parser.error("requires teaching root, checkpoint, layer and output")
    if (args.collection, args.dataset) != ("wang2026", "archiveii_nr") or args.max_rows:
        parser.error("supports full wang2026/archiveii_nr inputs; use the training-nucleotide cap")
    if (args.held_out is None) == (not args.all_families):
        parser.error("choose exactly one of --held-out or --all-families")
    if args.max_training_nucleotides < 0:
        parser.error("training cap must be nonnegative")
    if args.max_iter < 1:
        parser.error("--max-iter must be positive")
    if args.model == BASELINE_COLUMN:
        parser.error(f"{BASELINE_COLUMN} is reserved for the built-in baseline")
    bundle, data = load_archive(args)
    families = sorted(bundle["tables"]["all"].family.unique()) if args.all_families else [args.held_out]
    rows, predictions, experiments = run_families(args, bundle, data, families)
    save(args, bundle, "archive", rows, extra={"experiments": experiments, "bootstrap_unit": "whole_RNA",
         "training_cap": args.max_training_nucleotides, "baseline_column": BASELINE_COLUMN},
         artifacts={"experiments.tsv": pd.DataFrame([{"held_out": e["held_out"], "status": e["status"],
                                                      "reason": e.get("reason", "")} for e in experiments]),
                    "nucleotide_predictions.tsv": pd.concat(predictions, ignore_index=True),
                    "families.tsv": bundle["tables"]["all"].family.value_counts().rename_axis("family").reset_index(name="n_rnas")})


if __name__ == "__main__":
    main()
