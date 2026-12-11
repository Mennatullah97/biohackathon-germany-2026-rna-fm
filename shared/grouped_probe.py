"""Frozen linear probes with whole-RNA folds and whole-RNA bootstrap intervals."""

import warnings

import numpy as np
from sklearn.model_selection import GroupKFold

from shared.probe import ALPHAS, CLASSIFICATION, FOLDS, METRICS, RESAMPLES, SEED, codes, fit, predict, score, standardise


def working_bytes(train, val, test):
    """Approximate peak memory of grouped_probe, in bytes.

It counts the feature arrays as given (float16 for native caches), plus the
float64 copies standardise() makes (8 bytes a value): the training rows and
the scored rows (validation or test; a CV fold is smaller), each with one
temporary. That is about 8-10 times the float16 training array alone."""
    splits = [train, test]+([] if val is None else [val])
    held = sum(np.asarray(x).nbytes for x, _, _ in splits)
    width = np.asarray(train[0]).shape[1] if np.ndim(train[0]) == 2 else 1
    scored = max(len(test[0]), 0 if val is None else len(val[0]))
    return int(held + 2*8*width*(len(train[0])+scored))


def grouped_probe(kind, train, val, test, *, max_iter=1000, max_bytes=None):
    """Each split is (features, numeric target, RNA identifiers). max_bytes
    refuses the fit before any float64 copy if working_bytes() exceeds it."""
    x_train, y_train, train_groups = train
    x_test, y_test, test_groups = test
    if max_bytes is not None:
        needed = working_bytes(train, val, test)
        if needed > max_bytes:
            raise MemoryError(f"the grouped probe needs about {needed} bytes (float16 inputs plus "
                              f"float64 standardised copies), above limit {max_bytes}")
    if kind not in METRICS or max_iter < 1:
        raise ValueError("unsupported target kind or invalid iteration cap")
    for x, y, groups in [train, test]+([] if val is None else [val]):
        if len(x) != len(y) or len(y) != len(groups) or len(y) < 2:
            raise ValueError("feature/target/group dimensions differ or split is too small")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("grouped probe requires finite labelled rows")
    if set(train_groups) & set(test_groups) or (val is not None and
            ((set(val[2]) & set(train_groups)) or (set(val[2]) & set(test_groups)))):
        raise ValueError("an RNA appears in more than one evaluation split")
    classes = None
    if kind in CLASSIFICATION:
        classes, y_train = np.unique(y_train, return_inverse=True)
        if len(classes) < 2 or (kind == "binary" and len(classes) != 2):
            raise ValueError("classification requires the declared number of training classes")
        y_test = codes(classes, y_test)
        if val is not None:
            val = (val[0], codes(classes, val[1]), val[2])
        if len(np.unique(y_test)) != len(classes):
            raise ValueError("test data lacks a trained class required for AUROC")
    elif len(np.unique(y_test)) < 2:
        raise ValueError("continuous test target is constant")
    if len(np.unique(test_groups)) < 2:
        raise ValueError("whole-RNA intervals require at least two test RNAs")
    primary = METRICS[kind][0]
    curve = np.zeros(len(ALPHAS))
    folds_record = []
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always")
        if val is not None:
            a, b = standardise(x_train, val[0])
            for i, alpha in enumerate(ALPHAS):
                curve[i] = score(primary, val[1], predict(kind, fit(kind, a, y_train, alpha, max_iter=max_iter), b))
        else:
            if len(np.unique(train_groups)) < FOLDS:
                raise ValueError(f"need at least {FOLDS} training RNAs for grouped CV")
            for a_rows, b_rows in GroupKFold(FOLDS).split(x_train, y_train, train_groups):
                if kind in CLASSIFICATION and (len(np.unique(y_train[a_rows])) != len(classes) or
                                               len(np.unique(y_train[b_rows])) != len(classes)):
                    raise ValueError("a whole-RNA CV fold lacks a training class; supply a suitable RNA-disjoint validation split")
                a, b = standardise(x_train[a_rows], x_train[b_rows])
                folds_record.append({"fit_rnas": sorted(set(train_groups[a_rows].tolist())),
                                     "validation_rnas": sorted(set(train_groups[b_rows].tolist()))})
                for i, alpha in enumerate(ALPHAS):
                    curve[i] += score(primary, y_train[b_rows], predict(kind,
                        fit(kind, a, y_train[a_rows], alpha, max_iter=max_iter), b))/FOLDS
        alpha = float(ALPHAS[int(np.nanargmax(curve))])
        if alpha in (ALPHAS[0], ALPHAS[-1]):
            warnings.warn("selected alpha is at the protocol-grid boundary; inspect validation sensitivity")
        a, b = standardise(x_train, x_test)
        estimator = fit(kind, a, y_train, alpha, max_iter=max_iter)
        prediction = predict(kind, estimator, b)
    for message in messages:
        warnings.warn(str(message.message), message.category)
    positions = [np.flatnonzero(test_groups == group) for group in np.unique(test_groups)]
    rng = np.random.default_rng(SEED)
    values_by_metric = {metric: [] for metric in METRICS[kind]}
    drawn = 0
    attempts = 0
    needed = len(classes) if classes is not None else 2
    while drawn < RESAMPLES and attempts < RESAMPLES*20:
        idx = np.concatenate([positions[i] for i in rng.integers(len(positions), size=len(positions))])
        attempts += 1
        if len(np.unique(y_test[idx])) >= needed:
            for metric in METRICS[kind]:
                values_by_metric[metric].append(score(metric, y_test[idx], prediction[idx]))
            drawn += 1
    if drawn != RESAMPLES:
        raise ValueError("too few valid whole-RNA bootstrap draws")
    scores, status = {}, {}
    for metric in METRICS[kind]:
        point = score(metric, y_test, prediction)
        values = np.asarray(values_by_metric[metric])
        values = values[np.isfinite(values)]
        if np.isfinite(point) and len(values) >= RESAMPLES//2:
            scores[metric] = (point, *np.percentile(values, [2.5, 97.5]))
            status[metric] = "ok"
        else:
            scores[metric] = (point, np.nan, np.nan)
            status[metric] = "undefined_metric_or_interval"
    return {"kind": kind, "alpha": alpha, "scores": scores, "target": y_test, "prediction": prediction,
            "classes": classes.tolist() if classes is not None else None,
            "n_train": len(y_train), "n_test": len(y_test), "n_train_rnas": len(np.unique(train_groups)),
            "n_test_rnas": len(positions), "folds": folds_record, "metric_status": status,
            "selection": "validation" if val is not None else "whole_RNA_cv",
            "alpha_curve": [{"alpha": float(a), "selection_score": float(s)} for a, s in zip(ALPHAS, curve)],
            "warnings": sorted(set(f"{m.category.__name__}: {m.message}" for m in messages)),
            "selected_fit_converged": bool(kind not in CLASSIFICATION or np.max(estimator.n_iter_) < max_iter)}
