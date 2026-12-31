import argparse
import json
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def mean_ci95(vals: np.ndarray) -> Dict[str, float]:
    vals = vals[np.isfinite(vals)]
    n = len(vals)
    if n == 0:
        return {"mean": float("nan"), "sd": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0.0}
    mean = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1)) if n > 1 else 0.0
    half = 1.96 * sd / np.sqrt(n) if n > 1 else 0.0
    return {"mean": mean, "sd": sd, "ci_low": mean - half, "ci_high": mean + half, "n": float(n)}


def paired_test(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    valid = np.isfinite(a) & np.isfinite(b)
    av, bv = a[valid], b[valid]
    if len(av) < 3:
        return {"delta": float(np.mean(av - bv)) if len(av) else float("nan"), "dz": float("nan"), "p_wilcoxon": float("nan")}
    diff = av - bv
    sd = float(np.std(diff, ddof=1))
    dz = float(np.mean(diff) / sd) if sd > 1e-12 else 0.0
    if np.allclose(diff, 0.0):
        pval = 1.0
    else:
        pval = float(wilcoxon(diff).pvalue)
    return {"delta": float(np.mean(diff)), "dz": dz, "p_wilcoxon": pval}


def summarize_table(df: pd.DataFrame, group_col: str, metrics: List[str]) -> pd.DataFrame:
    rows: List[Dict] = []
    for name, grp in df.groupby(group_col, sort=False):
        rec: Dict = {group_col: name, "n_runs": int(len(grp))}
        for m in metrics:
            if m in grp.columns:
                st = mean_ci95(grp[m].to_numpy(dtype=np.float64))
                rec[f"{m}_mean"] = round(st["mean"], 4)
                rec[f"{m}_sd"] = round(st["sd"], 4)
                rec[f"{m}_ci_low"] = round(st["ci_low"], 4)
                rec[f"{m}_ci_high"] = round(st["ci_high"], 4)
        rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=str, default="results/raw")
    parser.add_argument("--out-dir", type=str, default="results/processed")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = [
        "cs_bal_acc", "cs_macro_f1", "cs_auroc", "cs_ece", "cs_mlp_bal_acc",
        "within_bal_acc", "seen_id_acc", "unseen_verif_auc", "unseen_verif_eer",
        "unseen_rank1", "mlp_verif_auc", "r2_subj_total", "r2_task_total",
        "r2_subj_partial", "r2_task_partial", "eff_rank", "mmd_cross_subj",
        "cka_run4_run12", "r2_erd_c3_c4", "r2_slope_1f",
        "zid_cs_bal_acc", "concat_cs_bal_acc", "zid_unseen_verif_auc",
        "zid_r2_erd_c3_c4", "zid_r2_slope_1f",
        "bnci_zeroshot_bal_acc", "bnci_zeroshot_auroc", "bnci_crossday_bal_acc",
        "bnci_day_verif_auc", "bnci_day_rank1",
        "lee_zeroshot_bal_acc", "lee_zeroshot_auroc", "lee_crossday_bal_acc",
        "lee_day_verif_auc", "lee_day_rank1",
    ]

    for tag in ("noea", "ea"):
        base_path = raw_dir / f"baselines_{tag}.csv"
        if base_path.exists():
            df_b = pd.read_csv(base_path)
            sum_b = summarize_table(df_b, "method", ["bal_acc", "macro_f1", "auroc"])
            sum_b.to_csv(out_dir / f"summary_baselines_{tag}.csv", index=False)
            print(f"Saved summary_baselines_{tag}.csv")

        main_path = raw_dir / f"ssl_main_{tag}.csv"
        if main_path.exists():
            df_m = pd.read_csv(main_path)
            sum_m = summarize_table(df_m, "mode", metrics)
            sum_m.to_csv(out_dir / f"summary_ssl_main_{tag}.csv", index=False)
            print(f"Saved summary_ssl_main_{tag}.csv")

            comp_rows: List[Dict] = []
            piv = df_m.set_index(["mode", "fold", "seed"])
            pairs = [
                ("quarantine", "erase"),
                ("quarantine", "mae"),
                ("erase", "mae"),
                ("infonce_within", "infonce_cross"),
                ("quarantine", "infonce_cross"),
            ]
            test_metrics = [
                "cs_bal_acc", "within_bal_acc", "unseen_verif_auc",
                "mlp_verif_auc", "r2_erd_c3_c4", "r2_slope_1f",
                "bnci_zeroshot_bal_acc", "bnci_crossday_bal_acc",
                "lee_zeroshot_bal_acc", "lee_crossday_bal_acc",
            ]
            for m1, m2 in pairs:
                if m1 not in piv.index.get_level_values(0) or m2 not in piv.index.get_level_values(0):
                    continue
                idx1 = set(piv.loc[m1].index.tolist())
                idx2 = set(piv.loc[m2].index.tolist())
                common = sorted(idx1 & idx2)
                if not common:
                    continue
                for tm in test_metrics:
                    if tm not in df_m.columns:
                        continue
                    a = np.array([float(piv.loc[(m1, f, s), tm]) for f, s in common])
                    b = np.array([float(piv.loc[(m2, f, s), tm]) for f, s in common])
                    pt = paired_test(a, b)
                    comp_rows.append({
                        "tag": tag,
                        "comparison": f"{m1}_vs_{m2}",
                        "metric": tm,
                        "n_pairs": len(common),
                        "delta": round(pt["delta"], 4),
                        "cohen_dz": round(pt["dz"], 3),
                        "p_wilcoxon": round(pt["p_wilcoxon"], 6),
                    })
            if comp_rows:
                pd.DataFrame(comp_rows).to_csv(out_dir / f"paired_tests_{tag}.csv", index=False)
                print(f"Saved paired_tests_{tag}.csv")

        abl_path = raw_dir / f"ssl_pareto_ablations_{tag}.csv"
        if abl_path.exists():
            df_a = pd.read_csv(abl_path)
            sum_a = summarize_table(df_a, "exp_name", metrics)
            sum_a.to_csv(out_dir / f"summary_ablations_{tag}.csv", index=False)
            print(f"Saved summary_ablations_{tag}.csv")

        dyn_path = raw_dir / f"ssl_dynamics_{tag}.csv"
        if dyn_path.exists():
            df_d = pd.read_csv(dyn_path)
            d_metrics = [c for c in ["task_bal_acc", "within_bal_acc", "seen_id_acc", "unseen_verif_auc", "eff_rank", "r2_erd_c3_c4", "r2_slope_1f", "mmd_cross_subj"] if c in df_d.columns]
            sum_d = df_d.groupby(["mode", "epoch"], as_index=False)[d_metrics].agg(["mean", "std"])
            sum_d.columns = ["_".join([c for c in col if c]).rstrip("_") for col in sum_d.columns.values]
            sum_d.to_csv(out_dir / f"summary_dynamics_{tag}.csv", index=False)
            print(f"Saved summary_dynamics_{tag}.csv")

    env_path = out_dir / "analysis_status.json"
    env_path.write_text(json.dumps({"completed": True}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
