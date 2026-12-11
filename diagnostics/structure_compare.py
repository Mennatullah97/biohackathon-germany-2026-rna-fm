"""Compare saved structural runs with whole-RNA paired uncertainty.

It reads teaching-data structure and maps runs, and native binary
diagnostics.nucleotide runs. Each teaching structure run is compared with its
built-in local-window baseline; runs of the same kind are compared in pairs,
on the same test nucleotides and targets."""

import argparse
from itertools import combinations
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from diagnostics.common import save, start_record, resolve_run
from diagnostics.structure import BASELINE_COLUMN
from shared.probe import COLUMNS, METRICS, RESAMPLES, score


def nucleotide_difference(first, second, first_column, second_column, metric, samples=RESAMPLES):
    keys = ["id", "position"]
    if first.duplicated(keys).any() or second.duplicated(keys).any():
        raise ValueError("duplicate RNA/nucleotide keys")
    first, second = first.set_index(keys).sort_index(), second.set_index(keys).sort_index()
    if not first.index.equals(second.index) or not np.array_equal(first.paired, second.paired):
        raise ValueError("structural prediction keys/targets differ")
    y = first.paired.to_numpy()
    probabilities = [np.column_stack([1-p, p]) for p in (first[first_column].to_numpy(), second[second_column].to_numpy())]
    if not all(np.isfinite(p).all() for p in probabilities):
        raise ValueError("nonfinite structural prediction")
    groups = first.index.get_level_values("id").to_numpy()
    positions = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(0)
    def gap(idx):
        return score(metric, y[idx], probabilities[0][idx])-score(metric, y[idx], probabilities[1][idx])
    values = []
    for _ in range(samples):
        idx = np.concatenate([positions[i] for i in rng.integers(len(positions), size=len(positions))])
        if len(np.unique(y[idx])) == 2:
            values.append(gap(idx))
    if len(values) < samples//2:
        raise ValueError("too few valid whole-RNA draws")
    return gap(slice(None)), *np.percentile(values, [2.5, 97.5])


def baseline_column(run, table):
    """The built-in local-window column of a teaching structure run. Runs before
    it had its own name called it local_window, which a model of that name
    overwrote; such a run is refused."""
    if BASELINE_COLUMN in table:
        return BASELINE_COLUMN
    if "local_window" in table and run["model"] != "local_window":
        return "local_window"
    raise ValueError(f"{run['model']}: no separate built-in local-window column; rerun diagnostics.structure")


def native_predictions(run, folder):
    """The test predictions of a native binary nucleotide run, as id, position,
    paired (1 for the larger class code) and prediction (its probability)."""
    probe = run.get("grouped_probe", {})
    classes = probe.get("classes") or []
    if probe.get("kind") != "binary" or len(classes) != 2:
        raise ValueError(f"{folder}: only binary native nucleotide runs can be compared")
    table = pd.read_csv(folder/"nucleotide_predictions.tsv", sep="\t", dtype={"id": str})
    if not set(table.target) <= set(classes) or "class_1" not in table:
        raise ValueError(f"{folder}: predictions do not match the recorded classes")
    return pd.DataFrame({"id": table.id, "position": table.position,
                         "paired": (table.target == classes[1]).astype(int), "prediction": table.class_1})


def native_mismatch(a, b):
    """Why two native nucleotide runs are not comparable, or None. Their probes
    must be fitted and scored on the same splits, labels and classes."""
    for key in ("task_type", "label_column", "sequence_column", "label_format", "ignore_label", "split_hashes"):
        if a["provenance"].get(key) != b["provenance"].get(key):
            return f"native runs differ in {key}"
    if a.get("label_hashes") != b.get("label_hashes"):
        return "native runs differ in label hashes"
    if a["grouped_probe"].get("classes") != b["grouped_probe"].get("classes"):
        return "native runs differ in class codes"
    return None


def native_pairs(native, samples=RESAMPLES):
    """Paired whole-RNA differences between every two native runs, given as
    (run record, native_predictions table)."""
    pairs = []
    for (a, first), (b, second) in combinations(native, 2):
        reason = native_mismatch(a, b)
        if reason:
            raise ValueError(reason)
        for metric in METRICS["binary"]:
            value, lo, hi = nucleotide_difference(first, second, "prediction", "prediction", metric, samples)
            pairs.append({"first": a["model"]+" / "+a["variant"], "second": b["model"]+" / "+b["variant"],
                          "metric": metric, "value_first_minus_second": value, "ci_low": lo, "ci_high": hi,
                          "bootstrap_unit": "whole_RNA", "n_rnas": first.id.nunique()})
    return pairs


def map_difference(first, second, metric, samples=RESAMPLES):
    if first.id.duplicated().any() or second.id.duplicated().any():
        raise ValueError("duplicate map RNA IDs")
    a, b = first.set_index("id").sort_index(), second.set_index("id").sort_index()
    if not a.index.equals(b.index) or not np.array_equal(a[["candidate_pairs", "positive_pairs"]], b[["candidate_pairs", "positive_pairs"]]):
        raise ValueError("map candidates/gold counts differ")
    def value(table, selected):
        rows = table.iloc[selected]
        if metric == "f1_micro":
            tp, fp, fn = rows[["tp", "fp", "fn"]].sum().to_numpy()
            denominator = 2*tp+fp+fn
            return 2*tp/denominator if denominator else 0.
        if metric == "auprc_macro_rna":
            return rows.auprc.mean()
        raise ValueError("unsupported map comparison metric")
    rng = np.random.default_rng(0)
    values = []
    for _ in range(samples):
        selected = rng.integers(len(a), size=len(a))
        values.append(value(a, selected)-value(b, selected))
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if len(values) < samples//2:
        raise ValueError("too few evaluable map bootstrap draws")
    all_rows = np.arange(len(a))
    return value(a, all_rows)-value(b, all_rows), *np.percentile(values, [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    started = start_record()
    records, frames, nt, native, maps = [], [], [], [], []
    args.folders = [resolve_run(folder) for folder in args.folders]
    for folder in args.folders:
        run = json.loads((folder/"run.json").read_text(encoding="utf-8"))
        if run["diagnostic"] not in ("structure", "maps", "nucleotide"):
            raise ValueError("structural comparison supports PDB structure/maps and native nucleotide runs")
        frame = pd.read_csv(folder/"results.tsv", sep="\t")
        frames.append(frame)
        records.append(run)
        if run["diagnostic"] == "structure":
            nt.append((run, pd.read_csv(folder/"nucleotide_predictions.tsv", sep="\t", dtype={"id": str})))
        elif run["diagnostic"] == "nucleotide":
            native.append((run, native_predictions(run, folder)))
        else:
            maps.append((run, pd.read_csv(folder/"per_rna.tsv", sep="\t", dtype={"id": str})))
    if len({(run["collection"], run["dataset"]) for run in records}) != 1:
        raise ValueError("compare one structural dataset at a time")
    known_gold = {run["provenance"].get("gold_sha256") for run in records} - {None}
    if len(known_gold) > 1:
        raise ValueError("structural gold hashes differ")
    frame = pd.concat(frames, ignore_index=True).drop_duplicates()
    if frame.split_hash.nunique() != 1:
        raise ValueError("structural test split hashes differ")
    pairs = []
    for record, table in nt:
        for metric in METRICS["binary"]:
            value, lo, hi = nucleotide_difference(table, table, record["model"], baseline_column(record, table), metric)
            pairs.append({"first": record["model"]+" / "+record["variant"], "second": BASELINE_COLUMN + " / radius2",
                          "metric": metric, "value_first_minus_second": value, "ci_low": lo, "ci_high": hi,
                          "bootstrap_unit": "whole_RNA", "n_rnas": table.id.nunique()})
    for (a, first), (b, second) in combinations(nt, 2):
        if a["provenance"].get("fit_split") != b["provenance"].get("fit_split"):
            raise ValueError("nucleotide fit splits differ")
        left_hash, right_hash = (r["provenance"].get("training_split_hash") for r in (a, b))
        if left_hash is not None and right_hash is not None and left_hash != right_hash:
            raise ValueError("nucleotide training split hashes differ")
        for metric in METRICS["binary"]:
            value, lo, hi = nucleotide_difference(first, second, a["model"], b["model"], metric)
            pairs.append({"first": a["model"]+" / "+a["variant"], "second": b["model"]+" / "+b["variant"],
                          "metric": metric, "value_first_minus_second": value, "ci_low": lo, "ci_high": hi,
                          "bootstrap_unit": "whole_RNA", "n_rnas": first.id.nunique()})
    pairs.extend(native_pairs(native))
    map_pairs = []
    for (a, first), (b, second) in combinations(maps, 2):
        left_hash, right_hash = (r["provenance"].get("validation_split_hash") for r in (a, b))
        if left_hash is not None and right_hash is not None and left_hash != right_hash:
            raise ValueError("map validation split hashes differ")
        for metric in ("f1_micro", "auprc_macro_rna"):
            value, lo, hi = map_difference(first, second, metric)
            map_pairs.append({"first": a["model"]+" / "+a["variant"], "second": b["model"]+" / "+b["variant"],
                              "metric": metric, "value_first_minus_second": value,
                              "ci_low": lo, "ci_high": hi, "bootstrap_unit": "whole_RNA", "n_rnas": len(first)})
    args.folders = [str(p) for p in args.folders]
    args.model, args.variant, args.demo_root = "structural_comparison", "saved_runs", None
    args.collection, args.dataset = records[0]["collection"], records[0]["dataset"]
    with tempfile.TemporaryDirectory() as work:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        panels = list(frame.groupby(["diagnostic", "metric"], sort=False))
        fig, axes = plt.subplots(len(panels), 1, figsize=(11, max(3, 2.8*len(panels))), squeeze=False)
        for ax, ((diagnostic, metric), table) in zip(axes.flat, panels):
            for i, row in enumerate(table.itertuples()):
                ax.plot([row.ci_low, row.ci_high], [i, i], color="tab:blue")
                ax.plot(row.value, i, "o", color="tab:blue")
            ax.set_yticks(range(len(table)), table.model+" / "+table.variant)
            ax.set(title=diagnostic+" / "+metric, xlabel="Score (95% whole-RNA bootstrap interval)")
            ax.invert_yaxis()
        fig.tight_layout()
        image = Path(work)/"structural_scores.png"
        fig.savefig(image, dpi=150); plt.close(fig)
        scalar = frame[list(COLUMNS)].astype(object).where(pd.notna(frame[list(COLUMNS)]), "")
        save(args, {"tables": {}, "provenance": {"input_runs": records}, **started}, "structure_compare",
             scalar.to_dict("records"), artifacts={"comparison.tsv": frame,
             "paired_nucleotide.tsv": pd.DataFrame(pairs), "paired_maps.tsv": pd.DataFrame(map_pairs),
             "structural_scores.png": image})


if __name__ == "__main__":
    main()
