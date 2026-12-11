"""Compare saved diagnostic runs, without fitting models again.

Residual predictions are paired by exact ordered test IDs and targets. Never
compare development/full scores as if they were scored on the same test set.
"""

import argparse
from itertools import combinations
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from diagnostics.common import resolve_run, save, start_record
from shared.probe import LABEL_KINDS, METRICS, difference


def read_runs(folders):
    frames, records = [], []
    for folder in folders:
        folder = resolve_run(folder)
        run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        table = pd.read_csv(folder / "results.tsv", sep="\t")
        table["source_folder"] = str(folder.resolve())
        table["representation"] = run["model"] + " / " + run["variant"]
        frames.append(table)
        records.append((folder, run))
    if len({(r["collection"], r["dataset"]) for _, r in records}) != 1:
        raise ValueError("compare one dataset at a time; differing tasks are not one ranking")
    frame = pd.concat(frames, ignore_index=True)
    # One test split per dataset: debiasing runs hold rows of two datasets (the
    # original and the cleaned one), each with its own split_hash.
    keys = [k for k in ("diagnostic", "target", "collection", "dataset") if k in frame]
    groups = frame.groupby(keys) if keys else [(None, frame)]
    if any(group.split_hash.nunique() != 1 for _, group in groups):
        raise ValueError("test split hashes differ within a diagnostic/target comparison")
    return frame, records


def prediction_column(table):
    """The prediction columns' name in a residual run's predictions.tsv:
    embedding, or qc_features for a run of the baseline alone."""
    names = {c.split(":")[0] for c in table.columns[2:]}
    return "embedding" if "embedding" in names else "qc_features"


def paired_results(records, metric):
    results = []
    runs = [(folder, record) for folder, record in records if record["diagnostic"] == "residual"]
    for (first, a), (second, b) in combinations(runs, 2):
        if a["provenance"].get("used_split_hashes") != b["provenance"].get("used_split_hashes"):
            raise ValueError("paired control runs have different training/validation/test inputs")
        left = pd.read_csv(first / "predictions.tsv", sep="\t", dtype={"id": str})
        right = pd.read_csv(second / "predictions.tsv", sep="\t", dtype={"id": str})
        if left.id.duplicated().any() or right.id.duplicated().any() or left.id.tolist() != right.id.tolist():
            raise ValueError("paired comparison requires identical unique ordered test IDs")
        target_a, target_b = left.columns[1], right.columns[1]
        if not np.array_equal(left[target_a].to_numpy(), right[target_b].to_numpy()):
            raise ValueError("paired comparison targets differ")
        task = a["settings"].get("task") or a["provenance"].get("task_type")
        if task is None:
            raise ValueError("native paired comparisons currently require task recorded in run settings")
        if task != (b["settings"].get("task") or b["provenance"].get("task_type")):
            raise ValueError("task settings differ")
        kind = LABEL_KINDS[task]
        if metric not in METRICS[kind]:
            continue
        y = left[target_a].to_numpy()
        columns = [prediction_column(left), prediction_column(right)]
        if kind == "continuous":
            predictions = [left[columns[0]].to_numpy(), right[columns[1]].to_numpy()]
        else:
            classes = a.get("prediction_classes")
            if classes != b.get("prediction_classes") or not classes:
                raise ValueError("classification classes differ or were not recorded")
            positions = {value: i for i, value in enumerate(classes)}
            y = np.array([positions[value] for value in y])
            predictions = [table[[f"{name}:class_{i}" for i in range(len(classes))]].to_numpy()
                           for table, name in ((left, columns[0]), (right, columns[1]))]
        value, lo, hi = difference(*[{"kind": kind, "target": y, "prediction": p} for p in predictions], metric)
        results.append({"first": a["model"]+" / "+a["variant"],
                        "second": b["model"]+" / "+b["variant"], "metric": metric,
                        "difference_first_minus_second": value, "ci_low": lo, "ci_high": hi,
                        "n_test": len(y)})
    return pd.DataFrame(results)


def comparison_plot(frame, metric, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    selected = frame[(frame.metric == metric) & (frame.target == "label")].copy()
    selected = selected[selected.quantity.isin(["score", "score_joint", "gain", "gain_joint"])]
    selected = selected.drop_duplicates(["diagnostic", "model", "variant", "quantity", "metric", "value"])
    if selected.empty:
        return False
    selected["caption"] = selected.model + " / " + selected.variant + " / " + selected.quantity
    fig, axes = plt.subplots(2, 1, figsize=(11, max(6, .43*len(selected))),
                             gridspec_kw={"height_ratios": [max(1, selected.quantity.isin(["score", "score_joint"]).sum()),
                                                           max(1, selected.quantity.isin(["gain", "gain_joint"]).sum())]})
    for ax, quantities, title, xlabel in (
            (axes[0], ["score", "score_joint"], "Absolute prediction scores", metric),
            (axes[1], ["gain", "gain_joint"], "Gains over the QC baseline", "Difference in "+metric)):
        part = selected[selected.quantity.isin(quantities)]
        for i, row in enumerate(part.itertuples()):
            ax.plot([row.ci_low, row.ci_high], [i, i], color="tab:blue")
            ax.plot(row.value, i, "o", color="tab:blue")
        ax.set_yticks(range(len(part)), part.caption)
        ax.axvline(0, color="grey", linewidth=.8)
        ax.set(title=title, xlabel=xlabel+" (95% test-row bootstrap interval)")
        ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(destination, dpi=150)
    plt.close(fig)
    return True


def property_plot(frame, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    selected = frame[(frame.diagnostic == "decodability") & (frame.metric == "r2")]
    if selected.empty:
        return False
    targets = sorted(selected.target.unique())
    fig, axes = plt.subplots(1, len(targets), figsize=(6*len(targets), 4), squeeze=False)
    for ax, target in zip(axes.flat, targets):
        table = selected[selected.target == target].drop_duplicates(["model", "variant", "value"])
        for i, row in enumerate(table.itertuples()):
            ax.plot([row.ci_low, row.ci_high], [i, i], color="tab:blue")
            ax.plot(row.value, i, "o", color="tab:blue")
        ax.set_yticks(range(len(table)), table.model+" / "+table.variant)
        ax.set(title=target, xlabel="Property probe R² (95% interval)")
        ax.axvline(0, color="grey", linewidth=.8)
        ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(destination, dpi=150)
    plt.close(fig)
    return True


def task_of(run):
    """The task type a saved run records, or None."""
    return run.get("settings", {}).get("task") or run.get("provenance", {}).get("task_type")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--metric", help="default: the primary metric of the runs' task "
                                         "(AUROC for classification, Spearman for regression)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    started = start_record()
    frame, records = read_runs(args.folders)
    if args.metric is None:
        tasks = {task_of(run) for _, run in records} - {None}
        if len(tasks) != 1:
            raise ValueError("cannot choose a default metric: give --metric")
        args.metric = METRICS[LABEL_KINDS[tasks.pop()]][0]
        print(f"metric: {args.metric}")
    paired = paired_results(records, args.metric)
    if paired.empty and sum(run["diagnostic"] == "residual" for _, run in records) > 1:
        print(f"no paired comparison: {args.metric} is not a metric of these runs' task")
    first = records[0][1]
    args.model, args.variant = "comparison", "saved_runs"
    args.collection, args.dataset = first["collection"], first["dataset"]
    args.demo_root = None
    args.folders = [str(p) for p in args.folders]
    bundle = {"tables": {}, "provenance": {"input_runs": [record for _, record in records]}, **started}
    with tempfile.TemporaryDirectory() as work:
        image = Path(work) / "scores.png"
        artifacts = {"comparison.tsv": frame, "paired.tsv": paired}
        if comparison_plot(frame, args.metric, image):
            artifacts["scores.png"] = image
        else:
            print(f"no score plot: no label rows with metric {args.metric}")
        image = Path(work)/"properties.png"
        if property_plot(frame, image):
            artifacts["properties.png"] = image
        # All original numeric rows retain the existing scalar format.
        from shared.probe import COLUMNS
        scalar = frame[list(COLUMNS)].drop_duplicates().astype(object)
        scalar = scalar.where(pd.notna(scalar), "")
        save(args, bundle, "compare", scalar.to_dict("records"), artifacts=artifacts)


if __name__ == "__main__":
    main()
