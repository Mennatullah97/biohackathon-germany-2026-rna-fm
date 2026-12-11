"""PDB teaching demonstration: paired-state nucleotide probes.

VL1 is the probe training set, with whole-RNA CV; TS is untouched evaluation.
This command explicitly reads teaching data, not the native sequence cache.
"""

import json
import hashlib
from pathlib import Path
import tomllib
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from diagnostics.common import arguments, read_layer, representation_variant, save, start_record
from shared.probe import ALPHAS, METRICS, RESAMPLES, score
from shared.split_hash import split_hash

# The built-in local-window baseline: computed here, from the sequence, for
# every structure/archive run (a window of two neighbours on each side). It is
# not the native local_window adapter in models/local_window, which is a model
# run through shared.embed. Its prediction column and its model name in
# results.tsv are both builtin_local_window (variant radius2), so the two never
# share a name. Runs before 2026-12-10 called it local_window in both places.
BASELINE_COLUMN = "builtin_local_window"


def gold_records(path):
    with np.load(path, allow_pickle=False) as z:
        ids, pairs, po = z["id"], z["pairs"], z["pair_offset"]
        resolved, no = z["resolved"], z["nt_offset"]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate gold structure IDs")
        for offset, size in ((po, len(pairs)), (no, len(resolved))):
            if (offset.shape != (len(ids)+1,) or offset.dtype.kind not in "iu" or
                    offset[0] != 0 or offset[-1] != size or (np.diff(offset) < 0).any()):
                raise ValueError("invalid gold structure offsets")
        if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in "iu" or resolved.dtype.kind != "b":
            raise ValueError("invalid gold pair/resolved arrays")
        return {str(id_): (pairs[po[i]:po[i+1]].copy(), resolved[no[i]:no[i+1]].copy())
                for i, id_ in enumerate(ids)}


def window_features(sequence, radius=2):
    sequence = sequence.upper().replace("U", "T")
    chars = "ACGTN-"
    padded = "-" * radius + sequence + "-" * radius
    out = np.zeros((len(sequence), (2*radius+1)*len(chars)), dtype=np.float32)
    for i in range(len(sequence)):
        for j in range(2*radius+1):
            char = padded[i+j]
            out[i, j*len(chars) + (chars.index(char) if char in chars else 4)] = 1
    return out


def select_probe(x, y, groups, max_iter=1000):
    """Use exactly the main protocol's alpha grid, grouped by RNA."""
    if len(np.unique(groups)) < 5:
        raise ValueError("need at least five training RNAs for grouped 5-fold CV")
    folds = list(GroupKFold(5).split(x, y, groups))
    scores = []
    for alpha in ALPHAS:
        values = []
        for train, val in folds:
            estimator = make_pipeline(StandardScaler(), LogisticRegression(C=1/alpha, max_iter=max_iter))
            estimator.fit(x[train], y[train])
            values.append(score("auroc", y[val], estimator.predict_proba(x[val])))
        scores.append(np.mean(values))
    alpha = ALPHAS[int(np.argmax(scores))]
    if alpha in (ALPHAS[0], ALPHAS[-1]):
        warnings.warn("chosen alpha is at the boundary of the protocol grid")
    estimator = make_pipeline(StandardScaler(), LogisticRegression(C=1/alpha, max_iter=max_iter))
    return estimator.fit(x, y), float(alpha)


def sequence_interval(y, pred, groups, metric, samples=RESAMPLES):
    """Bootstrap whole RNAs, retaining all labelled nucleotides of each draw."""
    unique = np.unique(groups)
    if len(unique) < 2:
        raise ValueError("whole-RNA intervals require at least two test RNAs")
    positions = [np.flatnonzero(groups == g) for g in unique]
    rng = np.random.default_rng(0)
    values = []
    for _ in range(samples):
        selected = np.concatenate([positions[i] for i in rng.integers(len(unique), size=len(unique))])
        if len(np.unique(y[selected])) == 2:
            values.append(score(metric, y[selected], pred[selected]))
    if len(values) < samples // 2:
        raise ValueError("too few valid whole-RNA bootstrap samples")
    return score(metric, y, pred), *np.percentile(values, [2.5, 97.5])


def load_structure(args):
    started = start_record()
    if not args.demo_root or not args.checkpoint or not args.layer or not args.out:
        raise ValueError("structure requires --demo-root, --checkpoint, --layer and --out")
    if (args.collection, args.dataset) != ("wang2026", "pdb_ss"):
        raise ValueError("this demonstration explicitly supports wang2026/pdb_ss")
    if args.max_rows:
        raise ValueError("--max-rows is not a nucleotide sampling option")
    root = args.demo_root.resolve()
    with (root / "config.toml").open("rb") as f:
        config = tomllib.load(f)
    def path(section, key):
        value = Path(config[section][key])
        return value if value.is_absolute() else root / value
    gold_path = path("data", "goldstandard") / "wang2026_pdb_ss_basepairs.npz"
    gold = gold_records(gold_path)
    sets, tables, records = {}, {}, {}
    for split in ("vl1", "ts"):
        table = pd.read_csv(path("data", "inputs") / "wang2026/pdb_ss/v1" / f"{split}.tsv.gz",
                            sep="\t", dtype={"id": str})
        if table.id.duplicated().any():
            raise ValueError("duplicate structure input IDs")
        folder = (path("precomputed_results", "precomputed_nucleotide") / args.model /
                  args.checkpoint / "wang2026/pdb_ss/v1" / split / "sequence")
        ids, vectors = read_layer(folder / "embeddings.npz", args.layer, nucleotide=True)
        with np.load(folder / "embeddings.npz") as z:
            offsets = z["offset"]
        if ids.tolist() != table.id.tolist() or not np.array_equal(
                np.diff(offsets), table.sequence.str.len()):
            raise ValueError("nucleotide IDs/offsets differ from input")
        if offsets[0] != 0 or offsets[-1] != len(vectors) or not np.isfinite(vectors).all():
            raise ValueError("invalid nucleotide embeddings")
        labels, keep, groups, local, positions = [], [], [], [], []
        for i, row in table.iterrows():
            pairs, resolved = gold[row.id]
            if len(resolved) != len(row.sequence):
                raise ValueError("gold structure length differs from sequence")
            y = np.zeros(len(resolved), dtype=int)
            if pairs.size:
                if pairs.min() < 0 or pairs.max() >= len(y):
                    raise ValueError("gold base-pair index outside sequence")
                y[np.unique(pairs)] = 1
            labels.append(y)
            keep.append(resolved)
            groups.extend([row.id] * len(y))
            local.append(window_features(row.sequence))
            positions.append(np.arange(len(y)))
        selected = np.concatenate(keep)
        sets[split] = {"x": vectors[selected], "y": np.concatenate(labels)[selected],
                       "groups": np.asarray(groups)[selected],
                       "position": np.concatenate(positions)[selected],
                       "local": np.concatenate(local)[selected]}
        tables[split] = table
        records[split] = {"folder": str(folder), "source_run": json.loads((folder / "run.json").read_text())}
    if set(tables["vl1"].id) & set(tables["ts"].id):
        raise ValueError("training and test RNAs overlap")
    bundle = {"tables": {"train": tables["vl1"], "test": tables["ts"]},
              "info": {"seq_col": ["sequence"]},
              "provenance": {"source": "teaching_nucleotide", "splits": records,
                             "gold_sha256": hashlib.sha256(gold_path.read_bytes()).hexdigest(),
                             "training_split_hash": split_hash(tables["vl1"], "sequence"),
                             "layer": args.layer, "fit_split": "vl1", "test_split": "ts",
                             "selection": "5-fold GroupKFold on training RNAs"}, **started}
    return sets, bundle


def main():
    parser = arguments(__doc__)
    args = parser.parse_args()
    if args.model == BASELINE_COLUMN:
        raise ValueError(f"{BASELINE_COLUMN} is reserved for the built-in baseline")
    sets, bundle = load_structure(args)
    rows = []
    predictions = pd.DataFrame({"id": sets["ts"]["groups"],
                                "position": sets["ts"]["position"], "paired": sets["ts"]["y"]})
    for name, key in ((args.model, "x"), (BASELINE_COLUMN, "local")):
        train, test = sets["vl1"], sets["ts"]
        with warnings.catch_warnings(record=True) as messages:
            warnings.simplefilter("always")
            estimator, alpha = select_probe(train[key], train["y"], train["groups"], args.max_iter)
        bundle["provenance"].setdefault("probe_warnings", {})[name] = sorted(set(
            f"{message.category.__name__}: {message.message}" for message in messages))
        bundle["provenance"].setdefault("probe_fit_status", {})[name] = {
            "max_iter": args.max_iter,
            "selected_fit_converged": bool(np.max(estimator.named_steps["logisticregression"].n_iter_) < args.max_iter)}
        for message in messages:
            warnings.warn(str(message.message), message.category)
        pred = estimator.predict_proba(test[key])
        predictions[name] = pred[:, 1]
        for metric in METRICS["binary"]:
            value, lo, hi = sequence_interval(test["y"], pred, test["groups"], metric)
            rows.append({"diagnostic": "structure", "collection": args.collection, "dataset": args.dataset,
                         "split_hash": split_hash(bundle["tables"]["test"], "sequence"),
                         "model": args.model if key == "x" else BASELINE_COLUMN,
                         "variant": representation_variant(args) if key == "x" else "radius2",
                         "target": "paired",
                         "quantity": "score", "metric": metric, "value": value, "ci_low": lo,
                         "ci_high": hi, "alpha": alpha, "n_train": len(train["y"]), "n_test": len(test["y"])})
    save(args, bundle, "structure", rows, extra={"bootstrap_unit": "whole_RNA", "local_radius": 2,
                                                    "baseline_column": BASELINE_COLUMN},
         artifacts={"nucleotide_predictions.tsv": predictions})


if __name__ == "__main__":
    main()
