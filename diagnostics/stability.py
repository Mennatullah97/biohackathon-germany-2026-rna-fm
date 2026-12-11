"""Compare projection geometry for identical RNAs across two saved layouts.

Neighbour overlap and sampled distance-rank agreement are descriptive, not
biological validity scores. They are invariant to rigid rotations/reflections.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors

from diagnostics.common import save, start_record, resolve_run


def neighbour_sets(x, k):
    indices = NearestNeighbors(n_neighbors=k+1).fit(x).kneighbors(x, return_distance=False)
    return [set([int(j) for j in row if j != i][:k]) for i, row in enumerate(indices)]


def geometry(first, second, method, k=15, pairs=10000):
    keys = ["split", "id"]
    if first.duplicated(keys).any() or second.duplicated(keys).any():
        raise ValueError("projection keys must be unique (split, id)")
    a = first.set_index(keys).sort_index()
    b = second.set_index(keys).sort_index()
    if not a.index.equals(b.index):
        raise ValueError("layouts must contain identical RNAs; use the same --sample-seed")
    columns = [method+"_1", method+"_2"]
    x, y = a[columns].to_numpy(), b[columns].to_numpy()
    if len(x) < 4 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("need at least four RNAs with finite coordinates")
    k = min(k, len(x)-1)
    if k < 1:
        raise ValueError("k must be positive")
    left, right = neighbour_sets(x, k), neighbour_sets(y, k)
    overlap = np.mean([len(a & b)/k for a, b in zip(left, right)])
    rng = np.random.default_rng(0)
    i = rng.integers(len(x), size=pairs)
    j = (i + rng.integers(1, len(x), size=pairs)) % len(x)
    distances_x = np.linalg.norm(x[i]-x[j], axis=1)
    distances_y = np.linalg.norm(y[i]-y[j], axis=1)
    return {"method": method, "n_rnas": len(x), "k": k,
            "mean_neighbour_overlap_fraction": overlap,
            "sampled_distance_spearman": spearmanr(distances_x, distances_y).statistic,
            "sampled_pairs": pairs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--k", type=int, default=15)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    started = start_record()
    args.first, args.second = resolve_run(args.first), resolve_run(args.second)
    tables = [pd.read_csv(p/"coordinates.tsv", sep="\t", dtype={"id": str}) for p in (args.first, args.second)]
    records = [json.loads((p/"run.json").read_text(encoding="utf-8")) for p in (args.first, args.second)]
    if any(record.get("diagnostic") != "visualize" for record in records):
        raise ValueError("stability inputs must be visualization runs")
    # Metadata/target differences should not be hidden behind matching IDs.
    for field in ("collection", "dataset", "model", "variant"):
        if records[0][field] != records[1][field]:
            raise ValueError(f"stability inputs differ in {field}")
    if records[0]["provenance"].get("used_split_hashes") != records[1]["provenance"].get("used_split_hashes"):
        raise ValueError("underlying sequence splits differ")
    results = [geometry(*tables, method, args.k) for method in ("pca", "umap")
               if all(method+"_1" in table for table in tables)]
    args.first, args.second = str(args.first), str(args.second)
    args.model, args.variant = records[0]["model"], records[0]["variant"]
    args.collection, args.dataset = records[0]["collection"], records[0]["dataset"]
    args.demo_root = None
    save(args, {"tables": {}, "provenance": {"input_runs": records}, **started}, "stability", [],
         artifacts={"stability.tsv": pd.DataFrame(results)})


if __name__ == "__main__":
    main()
