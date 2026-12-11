"""Paired within-library gains from saved predictions; no predictor is refitted."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from diagnostics.common import save, start_record, resolve_run
from diagnostics.groups import plot_groups
from shared.probe import LABEL_KINDS, METRICS, difference


def paired_group_gains(table, group_column, kind, classes=None, min_size=20):
    if table.id.isna().any() or table.id.duplicated().any():
        raise ValueError("prediction IDs must be unique and present")
    target_column = table.columns[1]
    if target_column == group_column or group_column not in table:
        raise ValueError("group metadata is missing or collides with the target")
    if kind == "continuous":
        target = table[target_column].to_numpy(dtype=float)
        predictions = {name: table[name].to_numpy(dtype=float)
                       for name in ("embedding", "qc_features", "joint")}
    else:
        if classes is None:
            raise ValueError("classification comparison requires recorded training class order")
        codes = {label: i for i, label in enumerate(classes)}
        target = np.array([codes[value] for value in table[target_column]])
        predictions = {name: table[[f"{name}:class_{i}" for i in range(len(classes))]].to_numpy()
                       for name in ("embedding", "qc_features", "joint")}
    if not np.isfinite(target).all() or any(not np.isfinite(p).all() for p in predictions.values()):
        raise ValueError("nonfinite targets or predictions")
    groups = table[group_column].astype("string").fillna("<missing>")
    rows = []
    for group in sorted(groups.unique()):
        mask = (groups == group).to_numpy()
        y = target[mask]
        for name, quantity in (("embedding", "gain"), ("joint", "gain_joint")):
            for metric in METRICS[kind]:
                row = {"group": group, "predictor": name, "quantity": quantity, "metric": metric,
                       "n": len(y), "value": np.nan, "ci_low": np.nan, "ci_high": np.nan, "status": "ok"}
                if len(y) < min_size:
                    row["status"] = "too_few_rows"
                elif len(np.unique(y)) < 2:
                    row["status"] = "constant_target"
                elif kind != "continuous" and len(np.unique(y)) != len(classes):
                    row["status"] = "missing_class"
                else:
                    result = difference(*[{"kind": kind, "target": y, "prediction": predictions[k][mask]}
                                          for k in (name, "qc_features")], metric)
                    if np.isfinite(result).all():
                        row.update(zip(("value", "ci_low", "ci_high"), result))
                    else:
                        row["status"] = "undefined_metric"
                rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="saved groups run with predictions.tsv")
    parser.add_argument("--min-size", type=int, default=20)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    started = start_record()
    if args.min_size < 2:
        parser.error("--min-size must be at least 2")
    args.folder = resolve_run(args.folder)
    source = json.loads((args.folder/"run.json").read_text(encoding="utf-8"))
    if source.get("diagnostic") != "groups" or source.get("mode") == "all_held_out":
        raise ValueError("use a single subgroup/held-out run; all-held-out cases have different fitted predictors")
    path = args.folder/"predictions.tsv"
    table = pd.read_csv(path, sep="\t", dtype={"id": str})
    task = source["settings"].get("task") or source["provenance"].get("task_type")
    kind = LABEL_KINDS[task]
    gains = paired_group_gains(table, source["group_column"], kind, source.get("prediction_classes"), args.min_size)
    args.model, args.variant = source["model"], source["variant"]
    args.collection, args.dataset = source["collection"], source["dataset"]
    args.demo_root = None
    args.folder = str(args.folder)
    bundle = {"tables": {"test": table}, "provenance": {"input_run": source,
              "predictions_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}, **started}
    with tempfile.TemporaryDirectory() as work:
        image = Path(work)/"gains.png"
        artifacts = {"group_gains.tsv": gains}
        if plot_groups(gains, METRICS[kind][0], image, quantity="gain"):
            artifacts["gains.png"] = image
        save(args, bundle, "group_gains", [], artifacts=artifacts)


if __name__ == "__main__":
    main()
