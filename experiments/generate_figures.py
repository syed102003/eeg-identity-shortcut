import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

MODE_LABELS = {
    "mae": "SSL-MAE",
    "infonce_cross": "InfoNCE-Cross",
    "infonce_within": "InfoNCE-Within",
    "erase": "SSL-Erase (GRL)",
    "quarantine": "SSL-Quarantine",
}
MODE_COLORS = {
    "mae": "#4C72B0",
    "infonce_cross": "#DD8452",
    "infonce_within": "#937860",
    "erase": "#C44E52",
    "quarantine": "#2CA02C",
}


def plot_shortcut_dynamics(dyn_csv: Path, out_path: Path) -> None:
    df = pd.read_csv(dyn_csv)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3))
    panels = [
        ("unseen_verif_auc", "Unseen Biometric Verif. AUC (↓)", 0.5),
        ("task_bal_acc", "Cross-Subj. Task Bal. Acc. (↑)", 0.5),
        ("r2_erd_c3_c4", "C3-C4 mu/beta ERD R² (↑)", 0.0),
    ]
    for ax, (col, title, ref) in zip(axes, panels):
        for mode in ("mae", "infonce_cross", "infonce_within", "erase", "quarantine"):
            sub = df[df["mode"] == mode]
            if sub.empty or col not in sub.columns:
                continue
            grp = sub.groupby("epoch")[col].agg(["mean", "std"]).reset_index()
            ax.plot(grp["epoch"], grp["mean"], marker="o", ms=3.5, lw=1.8, color=MODE_COLORS[mode], label=MODE_LABELS[mode])
            if grp["std"].notna().any():
                sd = grp["std"].fillna(0.0)
                ax.fill_between(grp["epoch"], grp["mean"] - sd, grp["mean"] + sd, color=MODE_COLORS[mode], alpha=0.14)
        ax.axhline(ref, color="gray", ls="--", lw=0.9, alpha=0.7)
        ax.set_title(title)
        ax.set_xlabel("SSL Epoch")
        ax.grid(True, alpha=0.25)
    axes[0].legend(frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_main_comparison(main_csv: Path, base_csv: Path, out_path: Path) -> None:
    df_m = pd.read_csv(main_csv)
    fig, axes = plt.subplots(1, 4, figsize=(12.2, 3.2))
    metrics = [
        ("cs_bal_acc", "Cross-Subj. Bal. Acc. (↑)", 0.5),
        ("within_bal_acc", "Within-Subj. Bal. Acc. (↑)", 0.5),
        ("unseen_verif_auc", "Unseen Verif. AUC (↓)", 0.5),
        ("r2_erd_c3_c4", "C3-C4 mu/beta ERD R² (↑)", 0.0),
    ]
    modes = [m for m in ("mae", "infonce_cross", "infonce_within", "erase", "quarantine") if m in df_m["mode"].unique()]
    x = np.arange(len(modes))
    for ax, (col, title, ref) in zip(axes, metrics):
        means = [df_m[df_m["mode"] == m][col].mean() for m in modes]
        sds = [df_m[df_m["mode"] == m][col].std(ddof=1) if len(df_m[df_m["mode"] == m]) > 1 else 0.0 for m in modes]
        colors = [MODE_COLORS[m] for m in modes]
        ax.bar(x, means, yerr=sds, capsize=3, color=colors, edgecolor="black", linewidth=0.5, alpha=0.88)
        if col == "cs_bal_acc" and base_csv.exists():
            df_b = pd.read_csv(base_csv)
            for meth, ls, lc in [("Riemannian+LR", ":", "#333333"), ("EEGNet", "-.", "#7F7F7F")]:
                sub = df_b[df_b["method"] == meth]
                if not sub.empty:
                    ax.axhline(sub["bal_acc"].mean(), color=lc, ls=ls, lw=1.1, label=meth)
            ax.set_ylim(0.0, 0.79)
            ax.legend(frameon=False, fontsize=7, loc="upper left", ncol=2)
        ax.axhline(ref, color="gray", ls="--", lw=0.8, alpha=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels([MODE_LABELS[m].replace(" (GRL)", "") for m in modes], rotation=28, ha="right", fontsize=7.5)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_pareto_frontier(abl_csv: Path, out_path: Path) -> None:
    df = pd.read_csv(abl_csv)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    for mode, color, marker, label in [
        ("erase", MODE_COLORS["erase"], "s", "SSL-Erase (GRL only)"),
        ("quarantine", MODE_COLORS["quarantine"], "o", "SSL-Quarantine (z_inv ⊥ z_id)"),
    ]:
        sub = df[(df["mode"] == mode) & (df["use_spatial_dropout"] == 1) & (df["use_spectral"] == 1)]
        if sub.empty:
            continue
        grp = sub.groupby("lambda_adv", as_index=False)[["unseen_verif_auc", "cs_bal_acc", "within_bal_acc", "r2_erd_c3_c4"]].mean().sort_values("lambda_adv")
        axes[0].plot(grp["unseen_verif_auc"], grp["cs_bal_acc"], marker=marker, color=color, lw=1.8, ms=6, label=label)
        axes[1].plot(grp["lambda_adv"], grp["r2_erd_c3_c4"], marker=marker, color=color, lw=1.8, ms=6, label=f"{label} ERD R²")
        axes[1].plot(grp["lambda_adv"], grp["within_bal_acc"], marker=marker, color=color, ls="--", lw=1.3, ms=4, alpha=0.8, label=f"{label} Within Acc")
        for _, r in grp.iterrows():
            dx, dy = 4, 3
            if mode == "erase" and r["lambda_adv"] == 0.25:
                dx, dy = -26, -9
            elif mode == "erase" and r["lambda_adv"] == 1.5:
                dx, dy = 5, -7
            elif mode == "erase" and r["lambda_adv"] == 0.0:
                dx, dy = 5, -2
            elif mode == "quarantine" and r["lambda_adv"] == 0.0:
                dx, dy = -24, 3
            elif mode == "quarantine" and r["lambda_adv"] == 0.05:
                dx, dy = 4, -8
            axes[0].annotate(f"λ={r['lambda_adv']:.2g}", (r["unseen_verif_auc"], r["cs_bal_acc"]), fontsize=6.8, xytext=(dx, dy), textcoords="offset points")
    axes[0].set_xlim(0.797, 0.876)
    axes[0].set_ylim(0.503, 0.538)
    axes[0].set_xlabel("Unseen Task-Matched Verification AUC (↓ Better Invariance)")
    axes[0].set_ylabel("Cross-Subject Task Balanced Acc. (↑)")
    axes[0].set_title("A. Invariance-Task Pareto Frontier")
    axes[0].legend(frameon=False, loc="best")
    axes[0].grid(True, alpha=0.25)

    axes[1].set_xlabel("Adversarial Strength λ_adv")
    axes[1].set_ylabel("Score / R²")
    axes[1].set_title("B. Information Preservation vs. λ_adv")
    axes[1].legend(frameon=False, fontsize=7, loc="best")
    axes[1].grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_subspace_leakage_and_geometry(main_csv: Path, out_path: Path) -> None:
    df = pd.read_csv(main_csv)
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.3))

    q = df[df["mode"] == "quarantine"]
    if not q.empty and "zid_cs_bal_acc" in q.columns:
        cats = ["z_inv", "z_id", "[z_inv, z_id]"]
        t_vals = [q["cs_bal_acc"].mean(), q["zid_cs_bal_acc"].mean(), q["concat_cs_bal_acc"].mean()]
        t_err = [q["cs_bal_acc"].std(ddof=1) if len(q) > 1 else 0.0, q["zid_cs_bal_acc"].std(ddof=1) if len(q) > 1 else 0.0, q["concat_cs_bal_acc"].std(ddof=1) if len(q) > 1 else 0.0]
        id_vals = [q["unseen_verif_auc"].mean(), q["zid_unseen_verif_auc"].mean(), float("nan")]
        xx = np.arange(3)
        axes[0].bar(xx - 0.18, t_vals, yerr=t_err, width=0.35, color="#2CA02C", edgecolor="black", lw=0.5, label="Task Bal. Acc.")
        axes[0].bar(xx[:2] + 0.18, id_vals[:2], width=0.35, color="#C44E52", edgecolor="black", lw=0.5, label="Unseen Verif. AUC")
        axes[0].axhline(0.5, color="gray", ls="--", lw=0.8)
        axes[0].set_xticks(xx)
        axes[0].set_xticklabels(cats)
        axes[0].set_ylim(0.0, 1.07)
        axes[0].set_title("A. Quarantine Subspace Audit")
        axes[0].legend(frameon=False, fontsize=7.5, loc="upper center", ncol=2)
        axes[0].grid(axis="y", alpha=0.25)

    modes = [m for m in ("mae", "infonce_cross", "infonce_within", "erase", "quarantine") if m in df["mode"].unique()]
    xx = np.arange(len(modes))
    lin_v = [df[df["mode"] == m]["unseen_verif_auc"].mean() for m in modes]
    mlp_v = [df[df["mode"] == m]["mlp_verif_auc"].mean() for m in modes]
    axes[1].bar(xx - 0.18, lin_v, width=0.35, color="#4C72B0", edgecolor="black", lw=0.5, label="Cosine Verif. AUC")
    axes[1].bar(xx + 0.18, mlp_v, width=0.35, color="#DD8452", edgecolor="black", lw=0.5, label="MLP Verif. AUC")
    axes[1].axhline(0.5, color="gray", ls="--", lw=0.8)
    axes[1].set_ylim(0.0, 1.07)
    axes[1].set_xticks(xx)
    axes[1].set_xticklabels([MODE_LABELS[m].replace(" (GRL)", "") for m in modes], rotation=28, ha="right", fontsize=7.5)
    axes[1].set_title("B. Linear vs. Nonlinear ID Leakage")
    axes[1].legend(frameon=False, fontsize=7.5, loc="upper center", ncol=2)
    axes[1].grid(axis="y", alpha=0.25)

    er_m = [df[df["mode"] == m]["eff_rank"].mean() for m in modes]
    axes[2].bar(xx, er_m, color=[MODE_COLORS[m] for m in modes], edgecolor="black", lw=0.5, alpha=0.88)
    axes[2].set_xticks(xx)
    axes[2].set_xticklabels([MODE_LABELS[m].replace(" (GRL)", "") for m in modes], rotation=28, ha="right", fontsize=7.5)
    axes[2].set_title("C. Representation Effective Rank")
    axes[2].set_ylabel("Effective Rank (of 96)")
    axes[2].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_cross_dataset_and_ea(main_noea: Path, main_ea: Path, out_path: Path) -> None:
    df_n = pd.read_csv(main_noea)
    has_ea = main_ea.exists()
    df_e = pd.read_csv(main_ea) if has_ea else None
    modes = [m for m in ("mae", "infonce_cross", "infonce_within", "erase", "quarantine") if m in df_n["mode"].unique()]
    xx = np.arange(len(modes))

    cols = []
    if "bnci_zeroshot_bal_acc" in df_n.columns:
        cols.append(("bnci_zeroshot_bal_acc", "BNCI2014-001 Zero-Shot L/R"))
        cols.append(("bnci_crossday_bal_acc", "BNCI2014-001 Day 1->2 L/R"))
    if "lee_zeroshot_bal_acc" in df_n.columns:
        cols.append(("lee_zeroshot_bal_acc", "Lee2019-MI Zero-Shot L/R"))
        cols.append(("lee_crossday_bal_acc", "Lee2019-MI Day 1->2 L/R"))
    if not cols:
        return
    fig, axes = plt.subplots(1, len(cols), figsize=(3.4 * len(cols) + 0.8, 3.3), sharey=True)
    if len(cols) == 1:
        axes = [axes]
    for ax, (col, title) in zip(axes, cols):
        vn = [df_n[df_n["mode"] == m][col].mean() for m in modes]
        if df_e is not None and col in df_e.columns:
            ve = [df_e[df_e["mode"] == m][col].mean() for m in modes]
            ax.bar(xx - 0.18, vn, width=0.35, color="#4C72B0", edgecolor="black", lw=0.5, label="No EA (CAR+z)")
            ax.bar(xx + 0.18, ve, width=0.35, color="#2CA02C", edgecolor="black", lw=0.5, label="With Per-Session EA")
            ax.legend(frameon=False, fontsize=7, loc="upper left")
        else:
            ax.bar(xx, vn, color=[MODE_COLORS[m] for m in modes], edgecolor="black", lw=0.5, alpha=0.88)
        ax.axhline(0.5, color="gray", ls="--", lw=0.8)
        ax.set_ylim(0.0, 0.74)
        ax.set_xticks(xx)
        ax.set_xticklabels([MODE_LABELS[m].replace(" (GRL)", "") for m in modes], rotation=28, ha="right", fontsize=7.5)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Balanced Accuracy")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_ablations(abl_csv: Path, main_csv: Path, out_path: Path) -> None:
    df = pd.read_csv(abl_csv)
    keep = ["mae", "mae_no_spatial_drop", "mae_no_spectral", "quar_lam_0.25", "quar_no_spatial_drop", "quar_no_spectral"]
    frames = [df[df["exp_name"].isin(keep)][["exp_name", "cs_bal_acc", "unseen_verif_auc"]]]
    if main_csv.exists():
        dm = pd.read_csv(main_csv)
        mae_rows = dm[(dm["mode"] == "mae") & (dm["fold"].isin(df["fold"].unique()))].copy()
        if not mae_rows.empty:
            mae_rows["exp_name"] = "mae"
            frames.append(mae_rows[["exp_name", "cs_bal_acc", "unseen_verif_auc"]])
    sub = pd.concat(frames, ignore_index=True)
    if sub.empty:
        return
    names = [k for k in keep if k in sub["exp_name"].unique()]
    xx = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3))
    for ax, col, title in [
        (axes[0], "cs_bal_acc", "Cross-Subj. Task Bal. Acc. (↑)"),
        (axes[1], "unseen_verif_auc", "Unseen Biometric Verif. AUC (↓)"),
    ]:
        vals = [sub[sub["exp_name"] == n][col].mean() for n in names]
        errs = [sub[sub["exp_name"] == n][col].std(ddof=1) if len(sub[sub["exp_name"] == n]) > 1 else 0.0 for n in names]
        ax.bar(xx, vals, yerr=errs, capsize=3, color="#55A868", edgecolor="black", lw=0.5, alpha=0.86)
        ax.axhline(0.5, color="gray", ls="--", lw=0.8)
        ax.set_xticks(xx)
        ax.set_xticklabels(names, rotation=28, ha="right", fontsize=7.5)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=str, default="results/raw")
    parser.add_argument("--fig-dir", type=str, default="figures")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    if (raw_dir / "ssl_dynamics_noea.csv").exists():
        plot_shortcut_dynamics(raw_dir / "ssl_dynamics_noea.csv", fig_dir / "fig1_shortcut_dynamics.png")
    if (raw_dir / "ssl_main_noea.csv").exists():
        plot_main_comparison(raw_dir / "ssl_main_noea.csv", raw_dir / "baselines_noea.csv", fig_dir / "fig2_main_comparison.png")
        plot_subspace_leakage_and_geometry(raw_dir / "ssl_main_noea.csv", fig_dir / "fig4_subspace_and_geometry.png")
        plot_cross_dataset_and_ea(raw_dir / "ssl_main_noea.csv", raw_dir / "ssl_main_ea.csv", fig_dir / "fig5_cross_dataset_ea.png")
    if (raw_dir / "ssl_pareto_ablations_noea.csv").exists():
        plot_pareto_frontier(raw_dir / "ssl_pareto_ablations_noea.csv", fig_dir / "fig3_pareto_frontier.png")
        plot_ablations(raw_dir / "ssl_pareto_ablations_noea.csv", raw_dir / "ssl_main_noea.csv", fig_dir / "fig6_ablations.png")
    print("Generated available figures in", fig_dir)


if __name__ == "__main__":
    main()
