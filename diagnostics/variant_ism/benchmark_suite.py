"""End-to-end multi-model WP3 benchmark, SAE motif attribution, and plotting CLI."""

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
from shared.cache import entry_path, resolve_layer
from shared.data import data_root, get_dataset_info, load_dataset

PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]

def run_cmd(cmd: list[str]):
    print(f"\n>>> {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

def get_cache_npz(model: str, level: str, collection: str, dataset: str, split: str) -> Path:
    info = get_dataset_info(collection, dataset)
    seq_col = info["seq_col"][0]
    layer = resolve_layer(model, "default", -1)
    return entry_path(model, "default", level, layer, collection, dataset, info["major_version"], split, seq_col) / "embeddings.npz"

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
    model: str, collection: str, datasets: list[str], out_dir: Path,
    acceptor_pos: int | None = None, donor_offset: int | None = None, epochs: int = 8, k: int = 32
) -> tuple[dict | None, dict]:
    torch.manual_seed(42)
    train_chunks = []
    for ds in datasets:
        p = get_cache_npz(model, "nucleotide", collection, ds, "train")
        if p.is_file():
            with np.load(p) as d:
                train_chunks.append(d["embedding"].astype(np.float32))
    if not train_chunks:
        return None, {}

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
    metagene = {}
    for ds in datasets:
        test_p = get_cache_npz(model, "nucleotide", collection, ds, "test")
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
            top3 = int(np.argmax(enr_3))
            summary[f"{ds}_3prime_AG_max_enr"] = round(float(enr_3[top3]), 2)
            if acceptor_pos is not None and "construct_type" in test_df.columns:
                wins = [
                    Z[offsets[i] + acceptor_pos - 15 : offsets[i] + acceptor_pos + 15, top3]
                    for i in test_df.index[test_df["construct_type"] == "reference"]
                    if (offsets[i + 1] - offsets[i]) > acceptor_pos + 20
                ]
                if wins:
                    arr = np.mean(wins, axis=0)
                    metagene[f"{ds}_3prime"] = arr / (arr.max() + 1e-8)

        if np.any(m5):
            enr_5 = Z[m5].mean(axis=0) / (Z[~m5].mean(axis=0) + 1e-6)
            top5 = int(np.argmax(enr_5))
            summary[f"{ds}_5prime_GT_max_enr"] = round(float(enr_5[top5]), 2)
            if donor_offset is not None and "construct_type" in test_df.columns:
                wins = [
                    Z[offsets[i + 1] + donor_offset - 15 : offsets[i + 1] + donor_offset + 15, top5]
                    for i in test_df.index[test_df["construct_type"] == "reference"]
                    if (offsets[i + 1] - offsets[i]) > abs(donor_offset) + 20
                ]
                if wins:
                    arr = np.mean(wins, axis=0)
                    metagene[f"{ds}_5prime"] = arr / (arr.max() + 1e-8)

        if np.any(m_ptc):
            enr_ptc = Z[m_ptc].mean(axis=0) / (Z[~m_ptc].mean(axis=0) + 1e-6)
            summary[f"{ds}_stop_codon_max_enr"] = round(float(np.max(enr_ptc)), 2)

    return summary, metagene

def generate_sae_plots(metagene_by_model: dict[str, dict], datasets: list[str], out_dir: Path):
    x_win = np.arange(-15, 15)
    for ds in datasets:
        valid = [m for m, d in metagene_by_model.items() if f"{ds}_3prime" in d or f"{ds}_5prime" in d]
        if not valid:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=300, sharey=True)
        markers = ["o", "s", "^", "D", "v", "P"]
        styles = ["-", "--", "-.", ":", "-", "--"]
        for idx, m in enumerate(valid):
            color = PALETTE[idx % len(PALETTE)]
            kw = dict(label=m, color=color, lw=2, ls=styles[idx % len(styles)], marker=markers[idx % len(markers)], markersize=4.5, alpha=0.82)
            if f"{ds}_3prime" in metagene_by_model[m]:
                axes[0].plot(x_win, metagene_by_model[m][f"{ds}_3prime"], **kw)
            if f"{ds}_5prime" in metagene_by_model[m]:
                axes[1].plot(x_win, metagene_by_model[m][f"{ds}_5prime"], **kw)
        for ax, title in zip(axes, [f"{ds} — 3' AG Acceptor (-15..+15 nt)", f"{ds} — 5' GT Donor (-15..+15 nt)"]):
            ax.axvline(0, color="black", ls="--", lw=1)
            ax.set_title(title, fontsize=10.5, fontweight="bold")
            ax.set_xlabel("Offset from Splice Motif (nt)")
            ax.grid(True, ls=":", alpha=0.4)
            ax.legend(fontsize=8.5)
        axes[0].set_ylabel("Normalized SAE Feature Activation")
        plt.tight_layout()
        plt.savefig(out_dir / f"fig4_sae_splice_tracks_{ds}.png")
        plt.close()

def generate_plots(models: list[str], collection: str, datasets: list[str], out_dir: Path):
    seq_frames = [pd.read_csv(p, sep="\t") for p in sorted((data_root() / "results" / "variant_ism_sequence").glob("**/results.tsv"))]
    if seq_frames:
        seq_df = pd.concat(seq_frames, ignore_index=True)
        sub = seq_df[(seq_df["metric"] == "spearman") & (seq_df["model"].isin(models)) & (seq_df["dataset"].isin(datasets))]
        if not sub.empty:
            fig, axes = plt.subplots(1, len(datasets), figsize=(max(6.8, 1.35 * len(models)) * len(datasets), 5.0), dpi=300, sharey=True)
            axes = [axes] if len(datasets) == 1 else list(axes)
            x, width = np.arange(len(models)), 0.36
            for ax, ds in zip(axes, datasets):
                ds_df = sub[sub["dataset"] == ds]
                for idx, (qk, ql) in enumerate([("zero_shot_l2_shift", "L2 Shift"), ("zero_shot_cosine_shift", "Cosine Shift")]):
                    q_df = ds_df[ds_df["quantity"] == qk].set_index("model")
                    vals = [float(q_df.loc[m, "value"]) if m in q_df.index else np.nan for m in models]
                    lo = [float(q_df.loc[m, "value"] - q_df.loc[m, "ci_low"]) if m in q_df.index else 0.0 for m in models]
                    hi = [float(q_df.loc[m, "ci_high"] - q_df.loc[m, "value"]) if m in q_df.index else 0.0 for m in models]
                    bars = ax.bar(x + (idx - 0.5) * width, vals, width, yerr=[lo, hi], capsize=4, label=ql, color=PALETTE[idx], alpha=0.88)
                    for bar, v, l, h in zip(bars, vals, lo, hi):
                        if not np.isnan(v):
                            y_pos = (v + h + 0.008) if v >= 0 else (v - l - 0.014)
                            ax.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{v:.3f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.5)
                ax.axhline(0, color="black", lw=1, ls="--")
                ax.set_xticks(x)
                ax.set_xticklabels(models, fontsize=9.5, fontweight="bold", rotation=22, ha="right")
                ax.set_title(f"{ds} (Sequence-Level Shift)", fontsize=11, fontweight="bold")
                ax.grid(True, axis="y", ls=":", alpha=0.4)
                ax.legend(frameon=True, fontsize=9)
            axes[0].set_ylabel("Spearman ρ (Exon-Grouped 95% CI)", fontsize=10)
            plt.tight_layout()
            plt.savefig(out_dir / "fig1_multimodel_sequence_shifts.png")
            plt.close()

    nt_frames = [pd.read_csv(p, sep="\t") for p in sorted((data_root() / "results" / "variant_ism_nucleotide").glob("**/results.tsv"))]
    if nt_frames:
        nt_df = pd.concat(nt_frames, ignore_index=True)
        nt_models = [m for m in models if m in nt_df["model"].unique()]
        sub = nt_df[(nt_df["metric"] == "spearman") & (nt_df["model"].isin(nt_models)) & (nt_df["dataset"].isin(datasets))]
        if not sub.empty and nt_models:
            fig, axes = plt.subplots(1, len(datasets), figsize=(max(7.0, 1.45 * len(nt_models)) * len(datasets), 5.0), dpi=300, sharey=True)
            axes = [axes] if len(datasets) == 1 else list(axes)
            x, width = np.arange(len(nt_models)), 0.25
            regions = [("nt_mutated_pos_l2", "Mutated Base (L2)"), ("nt_flanking_context_l2", "Flanking Context (L2)"), ("nt_all_positions_l2", "All Positions (L2)")]
            for ax, ds in zip(axes, datasets):
                ds_df = sub[sub["dataset"] == ds]
                for idx, (rk, rl) in enumerate(regions):
                    r_df = ds_df[ds_df["quantity"] == rk].set_index("model")
                    vals = [float(r_df.loc[m, "value"]) if m in r_df.index else np.nan for m in nt_models]
                    lo = [float(r_df.loc[m, "value"] - r_df.loc[m, "ci_low"]) if m in r_df.index else 0.0 for m in nt_models]
                    hi = [float(r_df.loc[m, "ci_high"] - r_df.loc[m, "value"]) if m in r_df.index else 0.0 for m in nt_models]
                    bars = ax.bar(x + (idx - 1.0) * width, vals, width, yerr=[lo, hi], capsize=3, label=rl, color=PALETTE[idx + 2], alpha=0.88)
                    for bar, v, l, h in zip(bars, vals, lo, hi):
                        if not np.isnan(v):
                            y_pos = (v + h + 0.008) if v >= 0 else (v - l - 0.014)
                            ax.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{v:.3f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7)
                ax.axhline(0, color="black", lw=1, ls="--")
                ax.set_xticks(x)
                ax.set_xticklabels(nt_models, fontsize=9.5, fontweight="bold", rotation=22, ha="right")
                ax.set_title(f"{ds} (Nucleotide Spatial Decomposition)", fontsize=11, fontweight="bold")
                ax.grid(True, axis="y", ls=":", alpha=0.4)
                ax.legend(frameon=True, fontsize=8.5)
            axes[0].set_ylabel("Spearman ρ (Exon-Grouped 95% CI)", fontsize=10)
            plt.tight_layout()
            plt.savefig(out_dir / "fig2_multimodel_nucleotide_regions.png")
            plt.close()

    csv_files = [
        data_root() / "results" / "variant_ism_sequence" / m / "default" / collection / ds / "paired_wt_vs_mut.csv"
        for m in models for ds in datasets
        if (data_root() / "results" / "variant_ism_sequence" / m / "default" / collection / ds / "paired_wt_vs_mut.csv").is_file()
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
            binned = df.groupby("bin", observed=False).agg(x_med=("zero_shot_l2_shift", "median"), y_med=("exp_delta_label", lambda s: np.median(np.abs(s))))
            ax.plot(binned["x_med"], binned["y_med"], color="black", marker="o", lw=1.8, label="Decile median")
            ax.set_title(f"{m_name} | {d_name}\nSpearman ρ = {rho:.4f} (n = {len(df)})", fontsize=10, fontweight="bold")
            ax.set_xlabel("Zero-Shot L2 Shift  ||h(mut) - h(wt)||₂", fontsize=9)
            ax.set_ylabel("Experimental |Δ Label|", fontsize=9)
            ax.grid(True, ls="--", alpha=0.3)
            ax.legend(fontsize=8)
        for extra_ax in axes_flat[len(csv_files):]:
            extra_ax.axis("off")
        plt.tight_layout()
        plt.savefig(out_dir / "fig3_wt_vs_mut_scatter_grid.png")
        plt.close()

def main():
    epilog = """
Usage Examples:
  1. Run Vex-seq splicing & NMD benchmarks with splice-site SAE motif tracks:
     uv run python -m diagnostics.variant_ism.benchmark_suite --models rna-fm rinalmo --datasets vexseq_psi vexseq_nmd --acceptor-pos 60 --donor-offset -40 --device cuda:0

  2. Run RNAGym DMS fitness benchmark across multiple models (skipping SAE):
     uv run python -m diagnostics.variant_ism.benchmark_suite --models rna-fm evo2 kmer --datasets rnagym --collection rnagym --skip-sae --device cuda:0

  3. Run with per-base In Silico Mutagenesis (3*L ISM) on 5 reference sequences:
     uv run python -m diagnostics.variant_ism.benchmark_suite --models rna-fm --datasets vexseq_psi --ism-refs 5 --out-dir results/vexseq_ism
"""

    epilog = """
Usage Examples:
  1. Run Vex-seq splicing & NMD benchmarks with splice-site SAE motif tracks:
     uv run python -m diagnostics.variant_ism.benchmark_suite --models rna-fm rinalmo --datasets vexseq_psi vexseq_nmd --acceptor-pos 60 --donor-offset -40 --device cuda:0

  2. Run RNAGym DMS fitness benchmark across multiple models (skipping SAE):
     uv run python -m diagnostics.variant_ism.benchmark_suite --models rna-fm evo2 kmer --datasets rnagym --collection rnagym --skip-sae --device cuda:0

  3. Run with per-base In Silico Mutagenesis (3*L ISM) on 5 reference sequences:
     uv run python -m diagnostics.variant_ism.benchmark_suite --models rna-fm --datasets vexseq_psi --ism-refs 5 --out-dir results/vexseq_ism
"""

    p = argparse.ArgumentParser(
        description=(
            "End-to-end multi-model WP3 benchmark, TopK SAE motif attribution, and plotting CLI "
            "The suite is compatible with datasets like: Vex-seq (splicing/NMD) and RNAGym (DMS fitness) datasets."
        ),
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="Model adapter names inside models/ to evaluate (e.g., rna-fm, rinalmo, evo2, kmer).",
    )
    p.add_argument(
        "--datasets",
        nargs="+",
        required=True,
        help="Dataset names within --collection to benchmark (e.g., vexseq_psi, vexseq_nmd, rnagym).",
    )
    p.add_argument(
        "--collection",
        default="denbi-rna-fm",
        help="Dataset collection name in shared.data (default: denbi-rna-fm).",
    )
    p.add_argument(
        "--device",
        default="cpu",
        help="Compute device passed to embedding extraction, e.g., 'cuda:0' or 'cpu' (default: cpu).",
    )
    p.add_argument(
        "--ism-refs",
        type=int,
        default=0,
        help="Number of reference sequences to run full 3*L per-base ISM on; 0 skips ISM (default: 0).",
    )
    p.add_argument(
        "--acceptor-pos",
        type=int,
        default=None,
        help="0-based index of the 3' AG splice acceptor site for SAE enrichment & metagene plots (default: None).",
    )
    p.add_argument(
        "--donor-offset",
        type=int,
        default=None,
        help="Negative offset from sequence end for the 5' GT splice donor site in SAE plots (default: None).",
    )
    p.add_argument(
        "--skip-sae",
        action="store_true",
        help="Skip TopK Sparse Autoencoder (SAE) training, motif enrichment, and Fig 4 splice track plotting.",
    )
    p.add_argument(
        "--out-dir",
        default="benchmark_exports",
        help="Output directory for summary CSV tables, SAE weights, and figures (default: benchmark_exports).",
    )
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    active = [m for m in args.models if Path(f"models/{m}").is_dir()]
    if not active:
        raise SystemExit(f"None of {args.models} exist in models/")

    for m in active:
        levels = ["sequence"] if m == "kmer" else ["sequence", "nucleotide"]
        for ds in args.datasets:
            for lvl in levels:
                if not get_cache_npz(m, lvl, args.collection, ds, "test").is_file():
                    run_cmd(["uv", "run", "python", "-m", "shared.embed", m, args.collection, ds, "--variant", "default", "--level", lvl, "--device", args.device])
                run_cmd(["uv", "run", "python", "-m", "diagnostics.variant_ism.variant_ism", m, args.collection, ds, "--level", lvl, "--ism-refs", str(args.ism_refs)])

    run_cmd(["uv", "run", "python", "-m", "shared.report"])
    rep = pd.read_csv(data_root() / "report" / "results.tsv", sep="\t")
    vism = rep[rep["diagnostic"].str.startswith("variant_ism") & rep["model"].isin(active) & rep["dataset"].isin(args.datasets)]
    vism.to_csv(out_dir / "multimodel_variant_ism_comparison.csv", index=False)

    all_mg = {}
    if not args.skip_sae:
        rows = []
        for m in active:
            if m == "kmer":
                continue
            res, mg = train_and_score_sae(m, args.collection, args.datasets, out_dir, args.acceptor_pos, args.donor_offset)
            if res:
                rows.append(res)
            if mg:
                all_mg[m] = mg
        if rows:
            pd.DataFrame(rows).to_csv(out_dir / "multimodel_sae_enrichment.csv", index=False)

    generate_plots(active, args.collection, args.datasets, out_dir)
    if all_mg:
        generate_sae_plots(all_mg, args.datasets, out_dir)

if __name__ == "__main__":
    main()
