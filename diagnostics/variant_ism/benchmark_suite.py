"""End-to-end multi-model WP3 benchmark and visualization CLI.

Given any list of --models and --datasets:
  1. Ensures sequence & nucleotide embeddings are cached via shared.embed.
  2. Runs diagnostics.variant_ism at sequence & nucleotide levels.
  3. Trains a TopK Sparse Autoencoder (SAE) per neural model on cached
     nucleotide vectors and scores biological motif enrichment (3' AG splice
     acceptors, 5' GT splice donors, and TAA/TAG/TGA stop codons).
  4. Generates standardized cross-model comparison plots and CSV summaries.

Usage:
    uv run --with torch --with matplotlib python -m diagnostics.benchmark_suite \
        --models rnaelectra rna_fm structrfm kmer \
        --datasets vexseq_psi vexseq_nmd \
        --out-dir benchmark_exports
"""

import argparse
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from shared.data import data_root, load_dataset

PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]

def run_cmd(cmd: list[str]):
    print(f"\n>>> {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

class TopKSAE(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, k: int = 32):
        super().__init__()
        self.k = k
        self.encoder = nn.Linear(d_in, d_hidden)
        self.decoder = nn.Linear(d_hidden, d_in, bias=True)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = torch.relu(self.encoder(x))
        vals, idx = torch.topk(pre, self.k, dim=-1)
        z = torch.zeros_like(pre)
        return z.scatter_(-1, idx, vals)

    def forward(self, x: torch.Tensor):
        z = self.encode(x)
        return self.decoder(z), z

def train_and_score_sae(
    model: str, collection: str, datasets: list[str], out_dir: Path, acceptor_pos: int | None = None, donor_offset: int | None = None, epochs: int = 8, k: int = 32
) -> dict | None:
    torch.manual_seed(42)
    train_chunks = []
    for ds in datasets:
        p = data_root() / "cache" / model / "default" / "nucleotide" / collection / ds / "v1" / "train" / "sequence" / "embeddings.npz"
        if p.is_file():
            with np.load(p) as d:
                train_chunks.append(d["embedding"].astype(np.float32))
    if not train_chunks:
        return None

    X_train = np.vstack(train_chunks)
    d_in = X_train.shape[1]
    d_hidden = d_in * 4
    mean_v = X_train.mean(axis=0, keepdims=True)
    std_v = X_train.std(axis=0, keepdims=True) + 1e-6
    X_norm = (X_train - mean_v) / std_v

    sae = TopKSAE(d_in=d_in, d_hidden=d_hidden, k=k)
    opt = torch.optim.Adam(sae.parameters(), lr=1e-3)
    loader = DataLoader(TensorDataset(torch.from_numpy(X_norm)), batch_size=2048, shuffle=True)

    for _ in range(epochs):
        for (batch,) in loader:
            recon, _ = sae(batch)
            loss = nn.functional.mse_loss(recon, batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                sae.decoder.weight.div_(sae.decoder.weight.norm(dim=0, keepdim=True) + 1e-8)

    torch.save({"state_dict": sae.state_dict(), "mean": mean_v, "std": std_v, "d_in": d_in}, out_dir / f"{model}_sae.pt")

    summary = {"model": model, "embedding_dim": d_in, "sae_hidden_dim": d_hidden}
    for ds in datasets:
        test_p = data_root() / "cache" / model / "default" / "nucleotide" / collection / ds / "v1" / "test" / "sequence" / "embeddings.npz"
        if not test_p.is_file():
            continue
        test_df = load_dataset(collection, ds, "test")
        with np.load(test_p) as d:
            Z = sae.encode(torch.from_numpy((d["embedding"].astype(np.float32) - mean_v) / std_v)).detach().numpy()
            offsets = d["offset"]

        m3, m5, m_ptc = np.zeros(len(Z), dtype=bool), np.zeros(len(Z), dtype=bool), np.zeros(len(Z), dtype=bool)
        for i, seq in enumerate(test_df["sequence"]):
            s, e = offsets[i], offsets[i + 1]
            L = e - s
            if acceptor_pos is not None and 0 <= acceptor_pos <= L - 2:
                m3[s + acceptor_pos : s + acceptor_pos + 2] = True
            if donor_offset is not None and 0 <= L + donor_offset <= L - 2:
                m5[s + L + donor_offset : s + L + donor_offset + 2] = True
            clean = str(seq).upper().replace("U", "T")
            for pos in range(len(clean) - 2):
                if clean[pos : pos + 3] in ("TAA", "TAG", "TGA"):
                    m_ptc[s + pos : s + pos + 3] = True

        if np.any(m3):
            enr_3 = Z[m3].mean(axis=0) / (Z[~m3].mean(axis=0) + 1e-6)
            summary[f"{ds}_3prime_AG_max_enr"] = round(float(np.max(enr_3)), 2)
        if np.any(m5):
            enr_5 = Z[m5].mean(axis=0) / (Z[~m5].mean(axis=0) + 1e-6)
            summary[f"{ds}_5prime_GT_max_enr"] = round(float(np.max(enr_5)), 2)
        if np.any(m_ptc):
            enr_ptc = Z[m_ptc].mean(axis=0) / (Z[~m_ptc].mean(axis=0) + 1e-6)
            summary[f"{ds}_stop_codon_max_enr"] = round(float(np.max(enr_ptc)), 2)

    return summary

def generate_plots(models: list[str], datasets: list[str], out_dir: Path):
    # 1. Sequence-level comparison plot (L2 vs Cosine with exon-grouped 95% CIs)
    seq_frames = [
        pd.read_csv(p, sep="\t")
        for p in sorted((data_root() / "results" / "variant_ism_sequence").glob("**/results.tsv"))
    ]
    if seq_frames:
        seq_df = pd.concat(seq_frames, ignore_index=True)
        sub = seq_df[(seq_df["metric"] == "spearman") & (seq_df["model"].isin(models)) & (seq_df["dataset"].isin(datasets))]
        if not sub.empty:
            fig, axes = plt.subplots(1, len(datasets), figsize=(6.2 * len(datasets), 4.8), dpi=300, sharey=True)
            if len(datasets) == 1:
                axes = [axes]
            x = np.arange(len(models))
            width = 0.36
            for ax, ds in zip(axes, datasets):
                ds_df = sub[sub["dataset"] == ds]
                for idx, (q_key, q_lbl) in enumerate([("zero_shot_l2_shift", "L2 Shift"), ("zero_shot_cosine_shift", "Cosine Shift")]):
                    q_df = ds_df[ds_df["quantity"] == q_key].set_index("model")
                    vals = [float(q_df.loc[m, "value"]) if m in q_df.index else np.nan for m in models]
                    lo = [float(q_df.loc[m, "value"] - q_df.loc[m, "ci_low"]) if m in q_df.index else 0.0 for m in models]
                    hi = [float(q_df.loc[m, "ci_high"] - q_df.loc[m, "value"]) if m in q_df.index else 0.0 for m in models]
                    bars = ax.bar(x + (idx - 0.5) * width, vals, width, yerr=[lo, hi], capsize=4, label=q_lbl, color=PALETTE[idx], alpha=0.88)
                    for bar, v in zip(bars, vals):
                        if not np.isnan(v):
                            ax.text(bar.get_x() + bar.get_width() / 2, v + (0.012 if v >= 0 else -0.022), f"{v:.3f}", ha="center", va="bottom", fontsize=8)
                ax.axhline(0, color="black", linewidth=1, linestyle="--")
                ax.set_xticks(x)
                ax.set_xticklabels(models, fontsize=10, fontweight="bold")
                ax.set_title(f"{ds} (Sequence-Level Shift)", fontsize=11, fontweight="bold")
                ax.grid(True, axis="y", linestyle=":", alpha=0.4)
                ax.legend(frameon=True, fontsize=9)
            axes[0].set_ylabel("Spearman ρ (Exon-Grouped 95% CI)", fontsize=10)
            plt.tight_layout()
            plt.savefig(out_dir / "fig1_multimodel_sequence_shifts.png")
            plt.close()

    # 2. Nucleotide spatial decomposition plot (Mutated Base vs Flanking Context vs All Positions)
    nt_frames = [
        pd.read_csv(p, sep="\t")
        for p in sorted((data_root() / "results" / "variant_ism_nucleotide").glob("**/results.tsv"))
    ]
    if nt_frames:
        nt_df = pd.concat(nt_frames, ignore_index=True)
        nt_models = [m for m in models if m in nt_df["model"].unique()]
        sub = nt_df[(nt_df["metric"] == "spearman") & (nt_df["model"].isin(nt_models)) & (nt_df["dataset"].isin(datasets))]
        if not sub.empty and nt_models:
            fig, axes = plt.subplots(1, len(datasets), figsize=(6.5 * len(datasets), 4.8), dpi=300, sharey=True)
            if len(datasets) == 1:
                axes = [axes]
            x = np.arange(len(nt_models))
            width = 0.25
            regions = [
                ("nt_mutated_pos_l2", "Mutated Base (L2)"),
                ("nt_flanking_context_l2", "Flanking Context (L2)"),
                ("nt_all_positions_l2", "All Positions (L2)"),
            ]
            for ax, ds in zip(axes, datasets):
                ds_df = sub[sub["dataset"] == ds]
                for idx, (r_key, r_lbl) in enumerate(regions):
                    r_df = ds_df[ds_df["quantity"] == r_key].set_index("model")
                    vals = [float(r_df.loc[m, "value"]) if m in r_df.index else np.nan for m in nt_models]
                    lo = [float(r_df.loc[m, "value"] - r_df.loc[m, "ci_low"]) if m in r_df.index else 0.0 for m in nt_models]
                    hi = [float(r_df.loc[m, "ci_high"] - r_df.loc[m, "value"]) if m in r_df.index else 0.0 for m in nt_models]
                    bars = ax.bar(x + (idx - 1.0) * width, vals, width, yerr=[lo, hi], capsize=3, label=r_lbl, color=PALETTE[idx + 2], alpha=0.88)
                    for bar, v in zip(bars, vals):
                        if not np.isnan(v):
                            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
                ax.axhline(0, color="black", linewidth=1, linestyle="--")
                ax.set_xticks(x)
                ax.set_xticklabels(nt_models, fontsize=10, fontweight="bold")
                ax.set_title(f"{ds} (Nucleotide Spatial Decomposition)", fontsize=11, fontweight="bold")
                ax.grid(True, axis="y", linestyle=":", alpha=0.4)
                ax.legend(frameon=True, fontsize=8.5)
            axes[0].set_ylabel("Spearman ρ (Exon-Grouped 95% CI)", fontsize=10)
            plt.tight_layout()
            plt.savefig(out_dir / "fig2_multimodel_nucleotide_regions.png")
            plt.close()

    # 3. Multi-model WT vs Mutant scatter + decile trend grid
    csv_files = [
        data_root() / "results" / "variant_ism_sequence" / m / "default" / "denbi-rna-fm" / ds / "paired_wt_vs_mut.csv"
        for m in models for ds in datasets
        if (data_root() / "results" / "variant_ism_sequence" / m / "default" / "denbi-rna-fm" / ds / "paired_wt_vs_mut.csv").is_file()
    ]
    if csv_files:
        cols = min(3, len(csv_files))
        rows = int(np.ceil(len(csv_files) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.3 * rows), dpi=300)
        axes_flat = np.array(axes).reshape(-1) if len(csv_files) > 1 else [axes]
        for idx, (ax, p) in enumerate(zip(axes_flat, csv_files)):
            m_name, d_name = p.parts[-5], p.parts[-2]
            df = pd.read_csv(p)
            x, y = df["zero_shot_l2_shift"].values, np.abs(df["exp_delta_label"].values)
            rho, _ = spearmanr(x, y)
            ax.scatter(x, y, alpha=0.3, s=14, color=PALETTE[idx % len(PALETTE)], edgecolors="none")
            df["bin"] = pd.qcut(df["zero_shot_l2_shift"], q=10, duplicates="drop")
            binned = df.groupby("bin", observed=False).agg(
                x_med=("zero_shot_l2_shift", "median"),
                y_med=("exp_delta_label", lambda s: np.median(np.abs(s))),
            )
            ax.plot(binned["x_med"], binned["y_med"], color="black", marker="o", linewidth=1.8, label="Decile median")
            ax.set_title(f"{m_name} | {d_name}\nSpearman ρ = {rho:.4f} (n = {len(df)})", fontsize=10, fontweight="bold")
            ax.set_xlabel("Zero-Shot L2 Shift  ||h(mut) - h(wt)||₂", fontsize=9)
            ax.set_ylabel("Experimental |Δ Label|", fontsize=9)
            ax.grid(True, linestyle="--", alpha=0.3)
            ax.legend(fontsize=8)
        for extra_ax in axes_flat[len(csv_files):]:
            extra_ax.axis("off")
        plt.tight_layout()
        plt.savefig(out_dir / "fig3_wt_vs_mut_scatter_grid.png")
        plt.close()

def main():
    parser = argparse.ArgumentParser(description="Standardized multi-model WP3 benchmark, SAE, and plotting suite.")
    parser.add_argument("--models", nargs="+", required=True, help="Model adapter names (e.g. rnaelectra rna_fm structrfm kmer)")
    parser.add_argument("--datasets", nargs="+", required=True, help="Dataset names (e.g. vexseq_psi vexseq_nmd)")
    parser.add_argument("--collection", default="denbi-rna-fm", help="Dataset collection name")
    parser.add_argument("--device", default="cpu", help="Compute device (cpu or cuda)")
    parser.add_argument("--ism-refs", type=int, default=0, help="Number of reference exons for 3xL ISM (0 to skip)")
    parser.add_argument("--acceptor-pos", type=int, default=None, help="0-based 3' AG start index (e.g. 48 for Vex-seq; omit to skip)")
    parser.add_argument("--donor-offset", type=int, default=None, help="Negative 5' GT offset from 3' end (e.g. -20 for Vex-seq; omit to skip)")
    parser.add_argument("--skip-sae", action="store_true", help="Skip TopK SAE training and motif enrichment")
    parser.add_argument("--out-dir", default="benchmark_exports", help="Output folder for CSV tables, SAE weights, and PNG plots")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    active_models = [m for m in args.models if Path(f"models/{m}").is_dir()]
    if not active_models:
        raise SystemExit(f"None of {args.models} exist in models/")

    # 1. Embed & run diagnostics.variant_ism for every requested model & dataset
    for model in active_models:
        levels = ["sequence"] if model == "kmer" else ["sequence", "nucleotide"]
        for ds in args.datasets:
            for lvl in levels:
                cache_npz = data_root() / "cache" / model / "default" / lvl / args.collection / ds / "v1" / "test" / "sequence" / "embeddings.npz"
                if not cache_npz.is_file():
                    run_cmd(["uv", "run", "python", "-m", "shared.embed", model, args.collection, ds, "--variant", "default", "--level", lvl, "--device", args.device])
                run_cmd(["uv", "run", "python", "-m", "diagnostics.variant_ism", model, args.collection, ds, "--level", lvl, "--ism-refs", str(args.ism_refs)])

    # 2. Export combined variant_ism CSV
    run_cmd(["uv", "run", "python", "-m", "shared.report"])
    rep = pd.read_csv(data_root() / "report" / "results.tsv", sep="\t")
    vism = rep[(rep["diagnostic"].str.startswith("variant_ism")) & (rep["model"].isin(active_models)) & (rep["dataset"].isin(args.datasets))]
    vism.to_csv(out_dir / "multimodel_variant_ism_comparison.csv", index=False)

    # 3. Train TopK SAE per neural model & export motif enrichment table
    if not args.skip_sae:
        sae_rows = []
        for model in active_models:
            if model == "kmer":
                continue
            res = train_and_score_sae(model, args.collection, args.datasets, out_dir, args.acceptor_pos, args.donor_offset)
            if res:
                sae_rows.append(res)
        if sae_rows:
            sae_df = pd.DataFrame(sae_rows)
            sae_df.to_csv(out_dir / "multimodel_sae_enrichment.csv", index=False)
            print("\n=== MULTI-MODEL SAE MOTIF ENRICHMENT ===")
            print(sae_df.to_string(index=False))

    # 4. Generate standardized cross-model comparison plots
    generate_plots(active_models, args.datasets, out_dir)
    print(f"\nAll benchmark tables, SAE checkpoints, and PNG plots saved to {out_dir}/")

if __name__ == "__main__":
    main()
