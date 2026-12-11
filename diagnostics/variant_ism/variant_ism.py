"""Variant perturbation sensitivity and per-base In Silico Mutagenesis (ISM).

Supports both sequence-level and nucleotide-level cached embeddings via
shared.cache, using exon-grouped block bootstrap 95% CIs (Issue #103).
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from shared.cache import entry_path, resolve_layer
from shared.data import ROOT, data_root, get_dataset_info, load_dataset
from shared.split_hash import split_hash


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def git_provenance() -> dict:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=True
            ).stdout.strip()
        )
        return {"commit": commit, "uncommitted_changes": dirty}
    except Exception:
        return {"commit": "unknown", "uncommitted_changes": True}


def group_bootstrap_ci(
    x: np.ndarray, y: np.ndarray, groups: np.ndarray, stat_fn, n_boot: int = 1000, seed: int = 42
) -> tuple[float, float, float]:
    val = float(stat_fn(x, y)[0])
    unique_groups = np.unique(groups)
    group_indices = [np.where(groups == g)[0] for g in unique_groups]
    n_groups = len(group_indices)

    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sampled = rng.integers(0, n_groups, size=n_groups)
        idx = np.concatenate([group_indices[g] for g in sampled])
        boots[b] = stat_fn(x[idx], y[idx])[0]

    boots = boots[~np.isnan(boots)]
    if len(boots) == 0:
        return val, float("nan"), float("nan")
    return val, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def cosine_distance(u: np.ndarray, v: np.ndarray) -> float:
    denom = float(np.linalg.norm(u) * np.linalg.norm(v))
    if denom == 0.0:
        return 0.0
    return float(1.0 - np.dot(u, v) / denom)


def row_cosine_distances(U: np.ndarray, V: np.ndarray) -> np.ndarray:
    u_norm = np.linalg.norm(U, axis=1)
    v_norm = np.linalg.norm(V, axis=1)
    denom = u_norm * v_norm
    dots = np.sum(U * V, axis=1)
    out = np.zeros(len(U), dtype=np.float64)
    valid = denom > 0
    out[valid] = 1.0 - (dots[valid] / denom[valid])
    return out


def augment_with_wt_column(
    test_df: pd.DataFrame, ids: list[str], embs: np.ndarray, offsets: np.ndarray | None,
    model: str, variant: str, level: str, device: str, seq_col: str, label_col: str, wt_col: str | None = None
):
    wcol = wt_col or next((c for c in ["wt_sequence", "wt_seq", "reference_sequence"] if c in test_df.columns), None)
    if wcol is None:
        return test_df, ids, embs, offsets, False
    group_col = next((c for c in ["exon", "exon_id", "group", "gene_exon", "assay", "dms_id"] if c in test_df.columns), None)
    if group_col is None:
        return test_df, ids, embs, offsets, False
    has_ref = ("construct_type" in test_df.columns and "reference" in test_df["construct_type"].values) or test_df["id"].astype(str).str.contains("ref|wt", case=False).any()
    if has_ref:
        return test_df, ids, embs, offsets, False

    wt_per_grp = test_df.groupby(group_col, sort=False)[wcol].first()
    ref_rows = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        in_tsv, out_dir = tmp_p / "wt_in.tsv", tmp_p / "wt_out"
        out_dir.mkdir()
        with open(in_tsv, "w") as fh:
            fh.write("id\tsequence\n")
            for grp, wseq in wt_per_grp.items():
                rid = f"__wt_ref__{grp}"
                fh.write(f"{rid}\t{wseq}\n")
                ref_rows.append({"id": rid, seq_col: wseq, label_col: 0.0, group_col: grp, "construct_type": "reference"})
        env = os.environ.copy()
        env.update({"ADAPTER_INPUT": str(in_tsv), "ADAPTER_OUT": str(out_dir), "ADAPTER_VARIANT": variant, "ADAPTER_LEVEL": level, "ADAPTER_DEVICE": device})
        env.pop("VIRTUAL_ENV", None)
        if subprocess.run(["uv", "run", "--project", f"models/{model}", "python", f"models/{model}/adapter.py"], cwd=ROOT, env=env, check=False).returncode != 0:
            sys.exit(f"Adapter {model} failed while embedding unique {wcol} references.")
        with np.load(out_dir / "embeddings.npz") as npz:
            wt_ids = npz["id"].tolist()
            wt_embs = npz["embedding"]
            if level == "nucleotide":
                wt_off = npz["offset"] + len(embs)
                offsets = np.concatenate([offsets, wt_off[1:]])
            ids = ids + wt_ids
            embs = np.concatenate([embs, wt_embs], axis=0)

    var_df = test_df.copy()
    var_df["construct_type"] = "variant"
    aug_df = pd.concat([pd.DataFrame(ref_rows), var_df], ignore_index=True)
    return aug_df, ids, embs, offsets, True


def get_refs_and_variants(test_df: pd.DataFrame):
    group_col = next((c for c in ["exon", "exon_id", "group", "gene_exon", "assay", "dms_id"] if c in test_df.columns), None)
    if group_col is None:
        sys.exit("Dataset test split lacks a grouping column ('exon', 'exon_id', or 'group').")
    if "construct_type" in test_df.columns:
        refs = test_df[test_df["construct_type"] == "reference"].set_index(group_col)
        variants = test_df[test_df["construct_type"] == "variant"].copy()
    else:
        refs = test_df[test_df["id"].astype(str).str.contains("ref|wt", case=False)].set_index(group_col)
        variants = test_df[~test_df["id"].astype(str).str.contains("ref|wt|cons|mut_ss", case=False)].copy()
    return group_col, refs, variants


def pair_sequence_level(test_df: pd.DataFrame, ids: list[str], embs: np.ndarray, label_col: str) -> dict:
    id_to_idx = {seq_id: i for i, seq_id in enumerate(ids)}
    group_col, refs, variants = get_refs_and_variants(test_df)

    wt_vecs, mut_vecs, l2_shifts, cos_shifts, exp_deltas, var_ids, exon_groups = [], [], [], [], [], [], []
    for _, row in variants.iterrows():
        grp = row[group_col]
        if grp not in refs.index:
            continue
        ref_row = refs.loc[grp].iloc[0] if isinstance(refs.loc[grp], pd.DataFrame) else refs.loc[grp]

        wt_v = embs[id_to_idx[ref_row["id"]]].astype(np.float32)
        mut_v = embs[id_to_idx[row["id"]]].astype(np.float32)

        wt_vecs.append(wt_v)
        mut_vecs.append(mut_v)
        l2_shifts.append(float(np.linalg.norm(mut_v - wt_v)))
        cos_shifts.append(cosine_distance(mut_v, wt_v))
        exp_deltas.append(float(row[label_col] - ref_row[label_col]))
        var_ids.append(row["id"])
        exon_groups.append(str(grp))

    return {
        "refs": refs,
        "variant_ids": np.array(var_ids, dtype=str),
        "exon_groups": np.array(exon_groups, dtype=str),
        "wt_embeddings": np.vstack(wt_vecs) if wt_vecs else np.zeros((0, embs.shape[1]), dtype=np.float32),
        "mut_embeddings": np.vstack(mut_vecs) if mut_vecs else np.zeros((0, embs.shape[1]), dtype=np.float32),
        "metrics_arrays": {
            "zero_shot_l2_shift": np.array(l2_shifts, dtype=np.float64),
            "zero_shot_cosine_shift": np.array(cos_shifts, dtype=np.float64),
        },
        "exp_deltas": np.array(exp_deltas, dtype=np.float64),
    }


def pair_nucleotide_level(
    test_df: pd.DataFrame, ids: list[str], embs: np.ndarray, offsets: np.ndarray, seq_col: str, label_col: str
) -> dict:
    id_to_idx = {seq_id: i for i, seq_id in enumerate(ids)}
    group_col, refs, variants = get_refs_and_variants(test_df)

    var_ids, exon_groups, exp_deltas = [], [], []
    mut_pos_l2, mut_pos_cos = [], []
    ctx_l2, ctx_cos = [], []
    all_l2, all_cos = [], []

    for _, row in variants.iterrows():
        grp = row[group_col]
        if grp not in refs.index:
            continue
        ref_row = refs.loc[grp].iloc[0] if isinstance(refs.loc[grp], pd.DataFrame) else refs.loc[grp]

        wt_seq = str(ref_row[seq_col]).upper().replace("U", "T")
        mut_seq = str(row[seq_col]).upper().replace("U", "T")
        if len(wt_seq) != len(mut_seq):
            continue

        mut_positions = [p for p, (a, b) in enumerate(zip(wt_seq, mut_seq)) if a != b]
        if not mut_positions:
            continue

        wt_i = id_to_idx[ref_row["id"]]
        mut_i = id_to_idx[row["id"]]
        wt_mat = embs[offsets[wt_i] : offsets[wt_i + 1]].astype(np.float32)
        mut_mat = embs[offsets[mut_i] : offsets[mut_i + 1]].astype(np.float32)

        pos_l2 = np.linalg.norm(mut_mat - wt_mat, axis=1)
        pos_cos = row_cosine_distances(mut_mat, wt_mat)

        mask_mut = np.zeros(len(wt_seq), dtype=bool)
        mask_mut[mut_positions] = True

        mut_pos_l2.append(float(np.mean(pos_l2[mask_mut])))
        mut_pos_cos.append(float(np.mean(pos_cos[mask_mut])))
        ctx_l2.append(float(np.mean(pos_l2[~mask_mut])) if np.any(~mask_mut) else 0.0)
        ctx_cos.append(float(np.mean(pos_cos[~mask_mut])) if np.any(~mask_mut) else 0.0)
        all_l2.append(float(np.mean(pos_l2)))
        all_cos.append(float(np.mean(pos_cos)))

        var_ids.append(row["id"])
        exon_groups.append(str(grp))
        exp_deltas.append(float(row[label_col] - ref_row[label_col]))

    return {
        "refs": refs,
        "variant_ids": np.array(var_ids, dtype=str),
        "exon_groups": np.array(exon_groups, dtype=str),
        "wt_embeddings": np.zeros((0, embs.shape[1]), dtype=np.float32),
        "mut_embeddings": np.zeros((0, embs.shape[1]), dtype=np.float32),
        "metrics_arrays": {
            "nt_mutated_pos_l2": np.array(mut_pos_l2, dtype=np.float64),
            "nt_mutated_pos_cosine": np.array(mut_pos_cos, dtype=np.float64),
            "nt_flanking_context_l2": np.array(ctx_l2, dtype=np.float64),
            "nt_flanking_context_cosine": np.array(ctx_cos, dtype=np.float64),
            "nt_all_positions_l2": np.array(all_l2, dtype=np.float64),
            "nt_all_positions_cosine": np.array(all_cos, dtype=np.float64),
        },
        "exp_deltas": np.array(exp_deltas, dtype=np.float64),
    }


def run_adapter_sequences(model: str, variant: str, device: str, records: list[tuple[str, str]]) -> dict[str, np.ndarray]:
    with tempfile.TemporaryDirectory(prefix=".variant_ism.") as tmp:
        work = Path(tmp)
        in_tsv = work / "input.tsv"
        out_dir = work / "out"
        out_dir.mkdir()
        pd.DataFrame(records, columns=["id", "sequence"]).to_csv(in_tsv, sep="\t", index=False)

        env = {
            **os.environ,
            "ADAPTER_INPUT": str(in_tsv),
            "ADAPTER_OUT": str(out_dir),
            "ADAPTER_VARIANT": variant,
            "ADAPTER_LEVEL": "sequence",
            "ADAPTER_DEVICE": device,
        }
        env.pop("VIRTUAL_ENV", None)
        cmd = ["uv", "run", "--project", f"models/{model}", "python", f"models/{model}/adapter.py"]
        if subprocess.run(cmd, cwd=ROOT, env=env, check=False).returncode != 0:
            sys.exit(f"Adapter {model} failed during per-base ISM extraction.")

        with np.load(out_dir / "embeddings.npz") as npz:
            return {seq_id: vec for seq_id, vec in zip(npz["id"].tolist(), npz["embedding"])}


def compute_ism_profiles(
    model: str, variant: str, device: str, refs_df: pd.DataFrame, seq_col: str, max_refs: int
) -> dict[str, np.ndarray]:
    if max_refs <= 0 or len(refs_df) == 0:
        return {}
    sample = refs_df.reset_index().iloc[:max_refs]
    group_col = sample.columns[0]
    records = []
    for _, row in sample.iterrows():
        key = str(row[group_col])
        seq = str(row[seq_col]).upper().replace("U", "T")
        records.append((f"{key}__WT", seq))
        for pos, ref_base in enumerate(seq):
            for alt in ("A", "C", "G", "T"):
                if alt != ref_base:
                    records.append((f"{key}__{pos}__{alt}", seq[:pos] + alt + seq[pos + 1 :]))

    emb_map = run_adapter_sequences(model, variant, device, records)
    profiles = {}
    for _, row in sample.iterrows():
        key = str(row[group_col])
        seq = str(row[seq_col]).upper().replace("U", "T")
        wt_v = emb_map[f"{key}__WT"]
        prof = np.zeros(len(seq), dtype=np.float32)
        for pos, ref_base in enumerate(seq):
            shifts = [
                float(np.linalg.norm(emb_map[f"{key}__{pos}__{alt}"] - wt_v))
                for alt in ("A", "C", "G", "T")
                if alt != ref_base
            ]
            prof[pos] = np.mean(shifts) if shifts else 0.0
        profiles[key] = prof
    return profiles


def main():
    parser = argparse.ArgumentParser(description="Zero-shot WT vs. mutant shift and per-base ISM diagnostic.")
    parser.add_argument("model", help="Adapter name in models/")
    parser.add_argument("collection", help="Dataset collection name (e.g., denbi-rna-fm)")
    parser.add_argument("dataset", help="Dataset name (e.g., vexseq_psi, vexseq_nmd)")
    parser.add_argument("--variant", default="default")
    parser.add_argument("--level", default="sequence", choices=("sequence", "nucleotide"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--ism-refs", type=int, default=0, help="Reference sequences for 3*L ISM (0 to skip)")
    parser.add_argument("--export-csv", default=None, help="Optional path to also write a .csv copy of results")
    args = parser.parse_args()

    started = now()
    info = get_dataset_info(args.collection, args.dataset)
    seq_col = info["seq_col"][0]
    label_col = info["label_col"]
    test_df = load_dataset(args.collection, args.dataset, "test")

    layer = resolve_layer(args.model, args.variant, -1)
    cache_dir = entry_path(
        args.model, args.variant, args.level, layer, args.collection, args.dataset, info["major_version"], "test", seq_col
    )
    if not (cache_dir / "embeddings.npz").is_file():
        sys.exit(f"{cache_dir}: no cached {args.level} test embeddings found. Run shared.embed first.")

    with np.load(cache_dir / "embeddings.npz") as npz:
        cached_ids = npz["id"].tolist()
        cached_embs = npz["embedding"]
        offsets = npz["offset"] if args.level == "nucleotide" else None

    test_df, cached_ids, cached_embs, offsets, _ = augment_with_wt_column(
        test_df, cached_ids, cached_embs, offsets, args.model, args.variant, args.level, args.device, seq_col, label_col, getattr(args, "wt_col", None)
    )
    if args.level == "sequence":
        paired = pair_sequence_level(test_df, cached_ids, cached_embs, label_col)
    else:
        paired = pair_nucleotide_level(test_df, cached_ids, cached_embs, offsets, seq_col, label_col)

    abs_exp = np.abs(paired["exp_deltas"])
    groups = paired["exon_groups"]
    n_pairs = len(abs_exp)
    s_hash = split_hash(test_df, info["seq_col"])

    rows = []
    for quantity, scores in paired["metrics_arrays"].items():
        for metric_name, stat_fn in [("spearman", spearmanr), ("pearson", pearsonr)]:
            val, lo, hi = group_bootstrap_ci(scores, abs_exp, groups, stat_fn)
            rows.append({
                "diagnostic": f"variant_ism_{args.level}",
                "collection": args.collection,
                "dataset": args.dataset,
                "split_hash": s_hash,
                "model": args.model,
                "variant": args.variant,
                "target": f"abs_delta_{label_col}",
                "quantity": quantity,
                "metric": metric_name,
                "value": val,
                "ci_low": lo,
                "ci_high": hi,
                "alpha": float("nan"),
                "n_train": 0,
                "n_test": n_pairs,
            })

    ism_profiles = compute_ism_profiles(
        args.model, args.variant, args.device, paired["refs"], seq_col, args.ism_refs
    )

    out_dir = (
        data_root() / "results" / f"variant_ism_{args.level}" / args.model / args.variant / args.collection / args.dataset
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    res_df = pd.DataFrame(rows)
    res_df.to_csv(out_dir / "results.tsv", sep="\t", index=False)
    res_df.to_csv(out_dir / "results.csv", index=False)

    paired_df = pd.DataFrame({
        "variant_id": paired["variant_ids"],
        "exon": groups,
        **paired["metrics_arrays"],
        "exp_delta_label": paired["exp_deltas"],
    })
    paired_df.to_csv(out_dir / "paired_wt_vs_mut.csv", index=False)

    if args.export_csv:
        Path(args.export_csv).parent.mkdir(parents=True, exist_ok=True)
        res_df.to_csv(args.export_csv, index=False)

    np.savez(
        out_dir / "wt_mut_ism.npz",
        variant_ids=paired["variant_ids"],
        exon_groups=groups,
        wt_embeddings=paired["wt_embeddings"],
        mut_embeddings=paired["mut_embeddings"],
        **paired["metrics_arrays"],
        exp_deltas=paired["exp_deltas"],
        **{f"ism_{k}": v for k, v in ism_profiles.items()},
    )
    run_meta = {
        "diagnostic": f"variant_ism_{args.level}",
        "level": args.level,
        "model": args.model,
        "variant": args.variant,
        "collection": args.collection,
        "dataset": args.dataset,
        "n_paired_variants": n_pairs,
        "n_unique_exons": int(len(np.unique(groups))),
        "ism_refs_computed": len(ism_profiles),
        **git_provenance(),
        "started": started,
        "ended": now(),
    }
    (out_dir / "run.json").write_text(json.dumps(run_meta, indent=2) + "\n")
    print(f"wrote {out_dir / 'results.tsv'} ({args.level}, n_pairs={n_pairs}, exons={len(np.unique(groups))})")


if __name__ == "__main__":
    main()
