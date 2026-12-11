"""Subgroup scores, or an explicitly held-out group, on sequence embeddings.

Subgroup mode fits each predictor once on the usual training data. Held-out
mode pools the input splits, removes one metadata group as test, and splits
the remaining GROUPS into training/validation. It is a different experiment.
"""

import warnings
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from diagnostics.common import arguments, labelled, load, save
from diagnostics.residual import evaluate
from shared.split_hash import split_hash
from shared.probe import METRICS, resamples, score


def plot_groups(scores, metric, destination, quantity="score"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    table = scores[(scores.metric == metric) & (scores.status == "ok")]
    if table.empty:
        return False
    names = sorted(table.group.unique())
    positions = {name: i for i, name in enumerate(names)}
    predictors = ["qc_features", "embedding", "joint"]
    fig, ax = plt.subplots(figsize=(9, max(3, .5*len(names))))
    for j, predictor in enumerate(predictors):
        selected = table[table.predictor == predictor]
        if selected.empty:
            continue
        y = np.array([positions[x] for x in selected.group]) + (j-1)*.18
        colour = f"C{j}"
        ax.hlines(y, selected.ci_low, selected.ci_high, color=colour)
        ax.scatter(selected.value, y, label=predictor, color=colour, s=15)
    ax.set_yticks(range(len(names)), names)
    ax.axvline(0, color="grey", linewidth=.8)
    ax.set_xlabel(metric + (" improvement over QC baseline" if quantity == "gain" else "") +
                  " (95% test-row bootstrap interval)")
    ax.invert_yaxis()
    ax.legend()
    fig.tight_layout()
    fig.savefig(destination, dpi=150)
    plt.close(fig)
    return True


def holdout(bundle, column, value):
    tables = pd.concat(bundle["tables"].values(), ignore_index=True)
    vectors = np.concatenate(list(bundle["vectors"].values()))
    if tables[column].isna().any():
        raise ValueError("held-out evaluation requires a group for every RNA")
    # A sequence must not appear on both sides of the new split. Whole groups go
    # to one side, so a sequence repeated within one group is harmless; one
    # shared by two groups could end up on both sides.
    seq_cols = bundle["info"]["seq_col"]
    shared = tables.groupby(seq_cols)[column].nunique()
    if (shared > 1).any():
        raise ValueError(f"{int((shared > 1).sum())} sequences belong to more than one "
                         f"{column} group; group/deduplicate them first")
    groups = tables[column].astype(str).to_numpy()
    test = np.flatnonzero(groups == value)
    rest = np.flatnonzero(groups != value)
    if len(test) < 2 or len(set(groups[rest])) < 2:
        raise ValueError(f"need at least two rows in the held-out group ({len(test)} found) "
                         "and at least two other groups")
    train, val = validation_groups(bundle, tables, groups, rest)
    positions = {"train": rest[train], "val": rest[val], "test": test}
    tables_out = {}
    for split, rows in positions.items():
        table = tables.iloc[rows].copy().reset_index(drop=True)
        # Source IDs may restart in each original split: qualify new identifiers.
        if "source_split" not in table:
            table["source_split"] = table["split"] if "split" in table else "unknown"
        table["source_id"] = table["id"]
        table["id"] = [f"pooled:{i}" for i in rows]
        tables_out[split] = table
    hashes = {s: split_hash(t, seq_cols) for s, t in tables_out.items()}
    provenance = {**bundle["provenance"],
                  "source_split_hashes": bundle["provenance"].get("source_split_hashes",
                      bundle["provenance"].get("original_split_hashes", {})),
                  "original_split_hashes": hashes, "used_split_hashes": hashes,
                  "evaluation": "held_out_group",
                  "group_column": column, "held_out": value,
                  "training_groups": sorted(set(groups[positions["train"]])),
                  "validation_groups": sorted(set(groups[positions["val"]]))}
    return {**bundle, "tables": tables_out,
            "vectors": {s: vectors[idx] for s, idx in positions.items()}, "provenance": provenance}


def validation_groups(bundle, tables, groups, rest, attempts=50):
    """Split the groups in rest into train and validation, about 80:20, whole
    groups to one side. For classification, every class of rest must be on both
    sides, or choosing alpha fails: draw again with the next seed, up to
    attempts times. Seeds are fixed, so the split is reproducible."""
    splitter = lambda seed: next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed)
                                 .split(rest, groups=groups[rest]))
    if bundle["info"]["task_type"] == "Regression":
        return splitter(0)
    labels = tables[bundle["info"]["label_col"]].to_numpy()[rest]
    known = pd.notna(labels)
    classes = set(labels[known])
    for seed in range(attempts):
        train, val = splitter(seed)
        if all(set(labels[part][known[part]]) == classes for part in (train, val)):
            return train, val
    raise ValueError(f"no split of the remaining groups into train and validation keeps every "
                     f"class on both sides (tried {attempts} seeds): too few groups per class")


def group_scores(bundle, results, column, min_size=20):
    """Score without refitting. Undefined metrics are explicit skipped rows."""
    groups = bundle["tables"]["test"][column].astype("string").fillna("<missing>")
    out = []
    for group in sorted(groups.unique()):
        selected = (groups == group).to_numpy()
        for name, result in results.items():
            y, pred = result["target"][selected], result["prediction"][selected]
            for metric in METRICS[result["kind"]]:
                row = {"group": group, "predictor": name, "metric": metric, "n": len(y),
                       "value": np.nan, "ci_low": np.nan, "ci_high": np.nan, "status": "ok"}
                if len(y) < min_size:
                    row["status"] = "too_few_rows"
                elif len(np.unique(y)) < 2:
                    row["status"] = "constant_target"
                elif result["kind"] in ("binary", "multiclass") and len(np.unique(y)) != pred.shape[1]:
                    row["status"] = "missing_class"
                else:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", category=RuntimeWarning)
                        value = score(metric, y, pred)
                        if np.isfinite(value):
                            values = [score(metric, y[idx], pred[idx]) for idx in resamples(result["kind"], y)]
                            values = [x for x in values if np.isfinite(x)]
                            row.update(value=value)
                            if values:
                                row.update(zip(("ci_low", "ci_high"), np.percentile(values, [2.5, 97.5])))
                        else:
                            row["status"] = "undefined_metric"
                out.append(row)
    return pd.DataFrame(out)


def main():
    parser = arguments(__doc__)
    parser.add_argument("--group", required=True, help="metadata column, e.g. library")
    parser.add_argument("--held-out", help="group value excluded from train and validation")
    parser.add_argument("--all-held-out", action="store_true", help="repeat for every group, sequentially")
    parser.add_argument("--min-size", type=int, default=20)
    args = parser.parse_args()
    if args.min_size < 2:
        parser.error("--min-size must be at least 2")
    if args.held_out is not None and args.all_held_out:
        parser.error("choose --held-out or --all-held-out")
    bundle = labelled(load(args))
    if any(args.group not in table for table in bundle["tables"].values()):
        raise ValueError(f"metadata has no group column {args.group}")
    # Retain original split membership before any pooled held-out experiment.
    for split, table in bundle["tables"].items():
        table["source_split"] = split
    if args.all_held_out:
        return all_groups(args, bundle)
    if args.held_out is not None:
        bundle = holdout(bundle, args.group, args.held_out)
    bundle, results, names = evaluate(bundle)
    scores = group_scores(bundle, results, args.group, args.min_size)
    from diagnostics.residual import predictions, rows_for
    rows = rows_for(args, bundle, results)
    # Overall scores belong to the groups experiment, not the original residual run.
    for row in rows:
        row["diagnostic"] = "groups"
    prediction_table = predictions(bundle, results)
    prediction_table[args.group] = bundle["tables"]["test"][args.group].to_numpy()
    from shared.probe import LABEL_KINDS
    metric = METRICS[LABEL_KINDS[bundle["info"]["task_type"]]][0]
    with tempfile.TemporaryDirectory() as work:
        image = Path(work)/"groups.png"
        artifacts = {"groups.tsv": scores, "predictions.tsv": prediction_table}
        if plot_groups(scores, metric, image):
            artifacts["groups.png"] = image
        save(args, bundle, "groups", rows, extra={"group_column": args.group,
             "baseline_features": names, "mode": "held_out" if args.held_out is not None else "subgroup",
             "prediction_classes": None if bundle["info"]["task_type"] == "Regression" else
                  np.unique(bundle["tables"]["train"][bundle["info"]["label_col"]]).tolist()},
             artifacts=artifacts)


def all_groups(args, original):
    from diagnostics.residual import predictions, rows_for
    from shared.probe import LABEL_KINDS
    labels = sorted(set(pd.concat(original["tables"].values())[args.group].dropna().astype(str)))
    scores, scalar, predicted, experiments = [], [], [], []
    for group in labels:
        print(f"Holding out {args.group}={group}", flush=True)
        try:
            bundle, results, _ = evaluate(holdout(original, args.group, group))
        except ValueError as error:
            experiments.append({"group": group, "status": "failed", "reason": str(error)})
            continue
        rows = rows_for(args, bundle, results)
        for row in rows:
            row.update(diagnostic="groups", target="label|held_out:"+group)
        scalar.extend(rows)
        scores.append(group_scores(bundle, results, args.group, args.min_size).assign(held_out=group))
        predicted.append(predictions(bundle, results).assign(held_out=group))
        experiments.append({"group": group, "status": "ok",
                            **{f"n_{s}": len(t) for s, t in bundle["tables"].items()},
                            "training_groups": bundle["provenance"]["training_groups"],
                            "validation_groups": bundle["provenance"]["validation_groups"],
                            "warnings": bundle["provenance"].get("probe_warnings", {})})
    if not scores:
        raise ValueError(f"no held-out experiment succeeded: {experiments}")
    table = pd.concat(scores, ignore_index=True)
    metric = METRICS[LABEL_KINDS[original["info"]["task_type"]]][0]
    with tempfile.TemporaryDirectory() as work:
        image = Path(work)/"groups.png"
        artifacts = {"groups.tsv": table, "experiments.tsv": pd.DataFrame(experiments),
                     "predictions.tsv": pd.concat(predicted, ignore_index=True)}
        if plot_groups(table, metric, image):
            artifacts["groups.png"] = image
        save(args, original, "groups", scalar, extra={"mode": "all_held_out",
             "experiments": experiments, "group_column": args.group}, artifacts=artifacts)


if __name__ == "__main__":
    main()
