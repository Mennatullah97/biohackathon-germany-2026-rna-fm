"""Score existing probes with/without an externally validated leakage mask.

--leaked-ids is TSV with id and split_hash. The hash must describe the full
test input, before sampling/label filtering. Convert positional MMseqs hits
to IDs only against the exact report input; raw positions are not accepted.
"""

import numpy as np
import pandas as pd
import json
from pathlib import Path

from diagnostics.common import arguments, identity, load, save, resolve_run
from diagnostics.residual import evaluate, rows_for
from shared.probe import resamples, score


def leakage_cost(result, keep, metric):
    target, prediction, kind = result["target"], result["prediction"], result["kind"]
    needed = prediction.shape[1] if kind in ("binary", "multiclass") else 2
    if keep.sum() < 2 or len(np.unique(target[keep])) < needed:
        raise ValueError("unflagged test subset has too few targets/classes for evaluation")
    whole, clean, gaps = [], [], []
    for selected in resamples(kind, target):
        unflagged = selected[keep[selected]]
        if len(unflagged) < 2 or len(np.unique(target[unflagged])) < needed:
            continue
        a = score(metric, target[selected], prediction[selected])
        b = score(metric, target[unflagged], prediction[unflagged])
        if np.isfinite(a) and np.isfinite(b):
            whole.append(a)
            clean.append(b)
            gaps.append(a-b)
    if len(gaps) < 100:
        raise ValueError("too few valid paired resamples; unflagged subset is too small")
    original = score(metric, target, prediction)
    unleaked = score(metric, target[keep], prediction[keep])
    return ((unleaked, *np.percentile(clean, [2.5, 97.5])),
            (original-unleaked, *np.percentile(gaps, [2.5, 97.5])), len(gaps))


def main():
    parser = arguments(__doc__)
    parser.add_argument("--leaked-ids", type=str, required=True)
    parser.add_argument("--mapping-run", type=Path, help="verified converter run.json; required for a zero-hit mask")
    args = parser.parse_args()
    if args.max_rows is not None:
        parser.error("leakage evaluation requires the complete test split; omit --max-rows")
    raw = load(args)
    args.leaked_ids = str(resolve_run(args.leaked_ids))
    if args.mapping_run:
        args.mapping_run = resolve_run(args.mapping_run)
    flags = pd.read_csv(args.leaked_ids, sep="\t", dtype=str)
    if not {"id", "split_hash"} <= set(flags):
        raise ValueError("leakage TSV requires id and split_hash columns")
    expected = raw["provenance"]["original_split_hashes"]["test"]
    if flags.id.isna().any() or flags.id.duplicated().any():
        raise ValueError("provide unique flagged IDs with their test split hash")
    mapping = None
    if args.mapping_run:
        mapping = json.loads(args.mapping_run.read_text(encoding="utf-8"))
        if (mapping.get("diagnostic") != "leakage_ids" or mapping.get("test_hash") != expected or
                mapping.get("n_flagged") != len(flags) or
                Path(args.leaked_ids).resolve() != (args.mapping_run.parent/"leaked_ids.tsv").resolve()):
            raise ValueError("mapping record does not match this leakage-ID table and test input")
    if flags.empty and mapping is None:
        raise ValueError("zero flagged IDs require a verified --mapping-run")
    if not flags.empty and set(flags.split_hash) != {expected}:
        raise ValueError("leakage report is not for this exact full test split")
    if args.max_rows is None and not set(flags.id) <= set(raw["tables"]["test"].id):
        raise ValueError("flagged IDs are absent from this test split")
    bundle, results, _ = evaluate(raw)
    keep = ~bundle["tables"]["test"].id.isin(flags.id).to_numpy()
    rows = rows_for(args, bundle, results)
    for row in rows:
        row["diagnostic"] = "leakage"
    counts = {}
    for name, result in results.items():
        for metric in result["scores"]:
            unflagged, cost, n = leakage_cost(result, keep, metric)
            counts[name + ":" + metric] = n
            base = identity(args, bundle, "leakage")
            if name == "qc_features":
                base.update(model="qc_features", variant="default")
            suffix = "_joint" if name == "joint" else ""
            for quantity, values in (("score_unleaked"+suffix, unflagged), ("cost"+suffix, cost)):
                value, lo, hi = values
                rows.append({**base, "quantity": quantity, "metric": metric, "value": value,
                             "ci_low": lo, "ci_high": hi, "n_train": result["n_train"],
                             "n_test": int(keep.sum())})
    mask = bundle["tables"]["test"][["id"]].assign(unflagged=keep)
    save(args, bundle, "leakage", rows, extra={"n_flagged_labelled_test": int((~keep).sum()),
         "valid_paired_resamples": counts, "mapping_record": mapping}, artifacts={"test_mask.tsv": mask})


if __name__ == "__main__":
    main()
