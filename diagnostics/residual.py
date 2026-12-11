"""Compare a label probe on embeddings, sequence features, and both together.

With qc_features as the model (native inputs, variant default), it fits the
QC-feature baseline alone, without embeddings.
"""

import numpy as np
import pandas as pd

from diagnostics.common import (arguments, identity, labelled, load, probe_inputs, run_probe,
                                sample_splits, save, start_record)
from shared.probe import LABEL_KINDS, difference, result_rows
from shared.qc_features import feature_names, qc_features
from shared.split_hash import split_hash

BASELINE = "qc_features"


def evaluate(bundle):
    """All three predictors share exactly the same ordered labelled rows."""
    bundle = labelled(bundle)
    tables, vectors, info = bundle["tables"], bundle["vectors"], bundle["info"]
    features = qc_features(tables, info["seq_col"])
    matrices = {"embedding": vectors,
                "qc_features": features,
                "joint": {s: np.hstack([vectors[s], features[s]]) for s in tables}}
    kind = LABEL_KINDS[info["task_type"]]
    results = {name: run_probe(kind, probe_inputs(bundle, x), **bundle.get("probe_options", {}))
               for name, x in matrices.items()}
    bundle["provenance"]["probe_warnings"] = {name: r["warnings"] for name, r in results.items()}
    bundle["provenance"]["probe_fit_status"] = {
        name: {key: result[key] for key in ("max_iter", "selected_fit_converged")}
        for name, result in results.items()}
    return bundle, results, feature_names(tables, info["seq_col"])


def rows_for(args, bundle, results):
    base = identity(args, bundle, "residual")
    rows = []
    for name, quantity in (("embedding", "score"), ("qc_features", "score"), ("joint", "score_joint")):
        columns = {**base, "quantity": quantity}
        if name == "qc_features":
            columns.update(model="qc_features", variant="default")
        rows += result_rows(results[name], **columns)
    for name, quantity in (("embedding", "gain"), ("joint", "gain_joint")):
        for metric in results[name]["scores"]:
            value, lo, hi = difference(results[name], results["qc_features"], metric)
            rows.append({**base, "quantity": quantity, "metric": metric, "value": value,
                         "ci_low": lo, "ci_high": hi, "n_train": results[name]["n_train"],
                         "n_test": results[name]["n_test"]})
    return rows


def predictions(bundle, results):
    table = bundle["tables"]["test"][["id", bundle["info"]["label_col"]]].copy()
    for name, result in results.items():
        pred = result["prediction"]
        if pred.ndim == 1:
            table[name] = pred
        else:
            for i in range(pred.shape[1]):
                table[f"{name}:class_{i}"] = pred[:, i]
    return table


def label_probe(model, variant, collection, dataset):
    """Compatibility entry point, now returning all residual comparisons."""
    from argparse import Namespace
    args = Namespace(model=model, variant=variant, collection=collection, dataset=dataset,
                     demo_root=None, checkpoint=None, layer=None, task=None, max_rows=None)
    bundle, results, _ = evaluate(load(args))
    return rows_for(args, bundle, results)


def baseline_only(args):
    """The label probe on the QC features alone, from the dataset's splits, for
    `residual qc_features <collection> <dataset>`. Needs no embeddings."""
    from shared.data import get_dataset_info, load_dataset
    if args.demo_root or args.variant != "default":
        raise ValueError(f"{BASELINE} alone runs on native inputs, with variant default")
    started = start_record()
    info = get_dataset_info(args.collection, args.dataset)
    if not {"train", "test"} <= set(info["splits"]):
        raise ValueError("this workflow requires splits ['train', 'test']")
    seq_cols = [info["seq_col"]] if isinstance(info["seq_col"], str) else list(info["seq_col"])
    info = {**info, "seq_col": seq_cols}
    tables = {s: load_dataset(args.collection, args.dataset, s)
              for s in ("train", "val", "test") if s in info["splits"]}
    hashes = {s: split_hash(t, seq_cols) for s, t in tables.items()}
    vectors = {s: np.zeros((len(t), 0)) for s, t in tables.items()}
    tables, vectors = sample_splits(tables, vectors, args.max_rows)
    used_hashes = {s: split_hash(t, seq_cols) for s, t in tables.items()}
    bundle = labelled({"tables": tables, "info": info, "vectors": vectors,
                       "provenance": {"source": "dataset_splits_only",
                                      "original_split_hashes": hashes,
                                      "max_rows_per_split": args.max_rows,
                                      "sampled": args.max_rows is not None,
                                      "used_split_hashes": used_hashes,
                                      "task_type": info["task_type"]}, **started})
    features = qc_features(bundle["tables"], seq_cols)
    result = run_probe(LABEL_KINDS[info["task_type"]], probe_inputs(bundle, features),
                       max_iter=getattr(args, "max_iter", 1000))
    bundle["provenance"]["probe_warnings"] = {BASELINE: result["warnings"]}
    rows = result_rows(result, **identity(args, bundle, "residual"), quantity="score")
    return bundle, {BASELINE: result}, rows, feature_names(bundle["tables"], seq_cols)


def main():
    parser = arguments(__doc__)
    args = parser.parse_args()
    if args.model == BASELINE:
        bundle, results, rows, names = baseline_only(args)
    else:
        bundle, results, names = evaluate(load(args))
        rows = rows_for(args, bundle, results)
    classes = None
    if bundle["info"]["task_type"] != "Regression":
        classes = np.unique(bundle["tables"]["train"][bundle["info"]["label_col"]]).tolist()
    save(args, bundle, "residual", rows,
         extra={"baseline_features": names, "prediction_classes": classes},
         artifacts={"predictions.tsv": predictions(bundle, results)})


if __name__ == "__main__":
    main()
