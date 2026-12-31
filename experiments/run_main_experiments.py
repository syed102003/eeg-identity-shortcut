import argparse
import json
import time
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd
import torch
from src.data.preprocessing import apply_euclidean_alignment
from src.data.splits import build_subject_folds, verify_no_subject_leakage
from src.evaluation.classical import run_fbcsp_lda, run_riemannian_lr
from src.evaluation.metrics import (
    cross_subject_mean_mmd,
    dsp_biomarker_r2,
    effective_rank,
    linear_cka,
    linear_probe_task,
    nonlinear_probe_task,
    nonlinear_verification_probe,
    seen_subject_id_probe,
    unseen_rank1_retrieval,
    unseen_task_matched_verification,
    variance_partition_subj_task,
)
from src.models.baselines import EEGNet, ShallowConvNet
from src.training.trainer import extract_embeddings, train_ssl_model, train_supervised_baseline


def apply_ea_per_group(x: np.ndarray, group_ids: np.ndarray) -> np.ndarray:
    out = np.empty_like(x)
    for g in np.unique(group_ids):
        mask = group_ids == g
        out[mask] = apply_euclidean_alignment(x[mask])
    return out


def make_eval_bundle(
    x_all: np.ndarray,
    y_all: np.ndarray,
    subj_all: np.ndarray,
    run_all: np.ndarray,
    is_lr: np.ndarray,
    erd_all: np.ndarray,
    slope_all: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> Dict[str, np.ndarray]:
    tr_lr = train_idx[is_lr[train_idx] == 1]
    te_lr = test_idx[is_lr[test_idx] == 1]
    verify_no_subject_leakage(subj_all[tr_lr], subj_all[te_lr])
    return {
        "x_tr_lr": x_all[tr_lr],
        "y_tr_lr": y_all[tr_lr],
        "subj_tr_lr": subj_all[tr_lr],
        "run_tr_lr": run_all[tr_lr],
        "x_te_lr": x_all[te_lr],
        "y_te_lr": y_all[te_lr],
        "subj_te_lr": subj_all[te_lr],
        "run_te_lr": run_all[te_lr],
        "erd_te_lr": erd_all[te_lr],
        "slope_te_lr": slope_all[te_lr],
    }


def evaluate_full_model(
    model: torch.nn.Module,
    eval_bundle: Dict[str, np.ndarray],
    device: torch.device,
    seed: int,
    bnci_data: Dict[str, np.ndarray] | None = None,
    lee_data: Dict[str, np.ndarray] | None = None,
    use_ea: bool = False,
) -> Dict[str, float]:
    z_tr, zd_tr = extract_embeddings(model, eval_bundle["x_tr_lr"], device)
    z_te, zd_te = extract_embeddings(model, eval_bundle["x_te_lr"], device)

    res_lin = linear_probe_task(z_tr, eval_bundle["y_tr_lr"], z_te, eval_bundle["y_te_lr"], seed=seed)
    res_mlp = nonlinear_probe_task(z_tr, eval_bundle["y_tr_lr"], z_te, eval_bundle["y_te_lr"], seed=seed)

    tr_r = eval_bundle["run_tr_lr"]
    r_early = np.isin(tr_r, [4, 8])
    r_late = tr_r == 12
    within_res = linear_probe_task(
        z_tr[r_early], eval_bundle["y_tr_lr"][r_early],
        z_tr[r_late], eval_bundle["y_tr_lr"][r_late],
        seed=seed,
    )
    seen_id = seen_subject_id_probe(
        z_tr[r_early], eval_bundle["subj_tr_lr"][r_early],
        z_tr[r_late], eval_bundle["subj_tr_lr"][r_late],
        seed=seed,
    )

    verif = unseen_task_matched_verification(
        z_te, eval_bundle["subj_te_lr"], eval_bundle["run_te_lr"], eval_bundle["y_te_lr"],
        max_pairs=3000, seed=seed,
    )
    te_r = eval_bundle["run_te_lr"]
    g_mask = np.isin(te_r, [4, 8])
    q_mask = te_r == 12
    r1 = unseen_rank1_retrieval(
        z_te[g_mask], eval_bundle["subj_te_lr"][g_mask],
        z_te[q_mask], eval_bundle["subj_te_lr"][q_mask],
    )
    mlp_verif = nonlinear_verification_probe(
        z_tr, eval_bundle["subj_tr_lr"], eval_bundle["run_tr_lr"],
        z_te, eval_bundle["subj_te_lr"], eval_bundle["run_te_lr"], eval_bundle["y_te_lr"],
        seed=seed,
    )
    vp = variance_partition_subj_task(z_te, eval_bundle["subj_te_lr"], eval_bundle["y_te_lr"])
    eff_r = effective_rank(z_te)
    mmd = cross_subject_mean_mmd(z_te, eval_bundle["subj_te_lr"], max_pairs=25, seed=seed)
    dsp = dsp_biomarker_r2(z_te, eval_bundle["erd_te_lr"], eval_bundle["slope_te_lr"], seed=seed)
    cka_run = linear_cka(
        z_te[te_r == 4][: min(np.sum(te_r == 4), np.sum(te_r == 12))],
        z_te[te_r == 12][: min(np.sum(te_r == 4), np.sum(te_r == 12))],
    )

    out: Dict[str, float] = {
        "cs_bal_acc": res_lin["bal_acc"],
        "cs_macro_f1": res_lin["macro_f1"],
        "cs_auroc": res_lin["auroc"],
        "cs_ece": res_lin["ece"],
        "cs_mlp_bal_acc": res_mlp["mlp_bal_acc"],
        "cs_mlp_auroc": res_mlp["mlp_auroc"],
        "within_bal_acc": within_res["bal_acc"],
        "seen_id_acc": seen_id["seen_id_acc"],
        "unseen_verif_auc": verif["verif_auc"],
        "unseen_verif_eer": verif["verif_eer"],
        "unseen_rank1": r1["rank1"],
        "unseen_rank1_chance": r1["rank1_chance"],
        "mlp_verif_auc": mlp_verif["mlp_verif_auc"],
        "mlp_verif_eer": mlp_verif["mlp_verif_eer"],
        "r2_subj_total": vp["r2_subj_total"],
        "r2_task_total": vp["r2_task_total"],
        "r2_subj_partial": vp["r2_subj_partial"],
        "r2_task_partial": vp["r2_task_partial"],
        "eff_rank": eff_r,
        "mmd_cross_subj": mmd,
        "cka_run4_run12": cka_run,
        "r2_erd_c3_c4": dsp["r2_erd_c3_c4"],
        "r2_slope_1f": dsp["r2_slope_1f"],
    }

    if zd_tr is not None and zd_te is not None:
        zid_task = linear_probe_task(zd_tr, eval_bundle["y_tr_lr"], zd_te, eval_bundle["y_te_lr"], seed=seed)
        concat_task = linear_probe_task(
            np.concatenate([z_tr, zd_tr], axis=1), eval_bundle["y_tr_lr"],
            np.concatenate([z_te, zd_te], axis=1), eval_bundle["y_te_lr"],
            seed=seed,
        )
        zid_verif = unseen_task_matched_verification(
            zd_te, eval_bundle["subj_te_lr"], eval_bundle["run_te_lr"], eval_bundle["y_te_lr"],
            max_pairs=3000, seed=seed,
        )
        zid_dsp = dsp_biomarker_r2(zd_te, eval_bundle["erd_te_lr"], eval_bundle["slope_te_lr"], seed=seed)
        out["zid_cs_bal_acc"] = zid_task["bal_acc"]
        out["concat_cs_bal_acc"] = concat_task["bal_acc"]
        out["zid_unseen_verif_auc"] = zid_verif["verif_auc"]
        out["zid_r2_erd_c3_c4"] = zid_dsp["r2_erd_c3_c4"]
        out["zid_r2_slope_1f"] = zid_dsp["r2_slope_1f"]

    for name, ext in (("bnci", bnci_data), ("lee", lee_data)):
        if ext is None:
            continue
        x_ext = ext["X_ea"] if use_ea else ext["X"]
        z_ext, _ = extract_embeddings(model, x_ext, device)
        sess_ext = ext["session_id"]
        y_ext = ext["y_lr"]
        s_ext = ext["subject_id"]
        d1 = sess_ext == 0
        d2 = sess_ext == 1
        zs_res = linear_probe_task(z_tr, eval_bundle["y_tr_lr"], z_ext[d2], y_ext[d2], seed=seed)
        xd_res = linear_probe_task(z_ext[d1], y_ext[d1], z_ext[d2], y_ext[d2], seed=seed)
        ext_verif = unseen_task_matched_verification(z_ext, s_ext, sess_ext, y_ext, max_pairs=2000, seed=seed)
        ext_r1 = unseen_rank1_retrieval(z_ext[d1], s_ext[d1], z_ext[d2], s_ext[d2])
        out[f"{name}_zeroshot_bal_acc"] = zs_res["bal_acc"]
        out[f"{name}_zeroshot_auroc"] = zs_res["auroc"]
        out[f"{name}_crossday_bal_acc"] = xd_res["bal_acc"]
        out[f"{name}_crossday_auroc"] = xd_res["auroc"]
        out[f"{name}_day_verif_auc"] = ext_verif["verif_auc"]
        out[f"{name}_day_verif_eer"] = ext_verif["verif_eer"]
        out[f"{name}_day_rank1"] = ext_r1["rank1"]

    return out


def load_external_dataset(npz_path: Path) -> Dict[str, np.ndarray] | None:
    if not npz_path.exists():
        return None
    d = np.load(npz_path)
    x = d["X"].astype(np.float32)
    sess = d["session_id"].astype(np.int64)
    subj = d["subject_id"].astype(np.int64)
    group_key = subj * 10 + sess
    x_ea = apply_ea_per_group(x, group_key)
    return {
        "X": x,
        "X_ea": x_ea,
        "y_lr": d["y_lr"].astype(np.int64),
        "subject_id": subj,
        "session_id": sess,
        "erd_c3_c4": d["erd_c3_c4"].astype(np.float32),
        "slope_1f": d["slope_1f"].astype(np.float32),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/experiment_config.json")
    parser.add_argument("--data-dir", type=str, default="data/processed")
    parser.add_argument("--out-dir", type=str, default="results/raw")
    parser.add_argument("--stage", type=str, choices=["baselines", "ssl_main", "pareto_ablations", "all"], default="all")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261229, 20261230])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--sup-epochs", type=int, default=15)
    parser.add_argument("--use-ea", action="store_true")
    parser.add_argument("--tag", type=str, default="noea")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device={device}, threads={torch.get_num_threads()}, tag={args.tag}")

    raw_eeg = np.load(data_dir / "eegmmidb_processed.npz")
    x_raw = raw_eeg["X"].astype(np.float32)
    y_all = raw_eeg["y_lr"].astype(np.int64)
    subj_all = raw_eeg["subject_id"].astype(np.int64)
    run_all = raw_eeg["run_id"].astype(np.int64)
    is_lr = raw_eeg["is_lr_mi"].astype(np.int64)
    erd_all = raw_eeg["erd_c3_c4"].astype(np.float32)
    slope_all = raw_eeg["slope_1f"].astype(np.float32)

    if args.use_ea:
        group_key = subj_all * 100 + run_all
        x_all = apply_ea_per_group(x_raw, group_key)
    else:
        x_all = x_raw

    bnci_data = load_external_dataset(data_dir / "bnci2014_processed.npz")
    lee_data = load_external_dataset(data_dir / "lee2019_processed.npz")
    folds = build_subject_folds(subj_all, n_folds=cfg["training"]["n_folds"], seed=cfg["seed_base"])

    if args.stage in ("baselines", "all"):
        rows: List[Dict] = []
        base_csv = out_dir / f"baselines_{args.tag}.csv"
        for f_idx in args.folds:
            f = folds[f_idx]
            bundle = make_eval_bundle(x_all, y_all, subj_all, run_all, is_lr, erd_all, slope_all, f["train_idx"], f["test_idx"])
            fbcsp = run_fbcsp_lda(bundle["x_tr_lr"], bundle["y_tr_lr"], bundle["x_te_lr"], bundle["y_te_lr"])
            riem = run_riemannian_lr(bundle["x_tr_lr"], bundle["y_tr_lr"], bundle["x_te_lr"], bundle["y_te_lr"], seed=cfg["seed_base"])
            print(f"[classical] fold={f_idx} tag={args.tag} FB={fbcsp['bal_acc']:.3f} RM={riem['bal_acc']:.3f}", flush=True)
            rows.append({"method": "FBCSP+LDA", "fold": f_idx, "seed": cfg["seed_base"], "tag": args.tag, **fbcsp})
            rows.append({"method": "Riemannian+LR", "fold": f_idx, "seed": cfg["seed_base"], "tag": args.tag, **riem})
            pd.DataFrame(rows).to_csv(base_csv, index=False)
            for seed in args.seeds:
                eegnet = EEGNet(22, x_all.shape[2], 2)
                shallow = ShallowConvNet(22, x_all.shape[2], 2)
                t0 = time.time()
                r_en = train_supervised_baseline(
                    eegnet, bundle["x_tr_lr"], bundle["y_tr_lr"], bundle["x_te_lr"], bundle["y_te_lr"],
                    epochs=args.sup_epochs, batch_size=256, lr=2e-3, seed=seed, device=device,
                )
                r_sh = train_supervised_baseline(
                    shallow, bundle["x_tr_lr"], bundle["y_tr_lr"], bundle["x_te_lr"], bundle["y_te_lr"],
                    epochs=args.sup_epochs, batch_size=256, lr=2e-3, seed=seed, device=device,
                )
                rows.append({"method": "EEGNet", "fold": f_idx, "seed": seed, "tag": args.tag, **r_en})
                rows.append({"method": "ShallowConvNet", "fold": f_idx, "seed": seed, "tag": args.tag, **r_sh})
                pd.DataFrame(rows).to_csv(base_csv, index=False)
                print(f"[baselines] fold={f_idx} seed={seed} EN={r_en['bal_acc']:.3f} SH={r_sh['bal_acc']:.3f} t={time.time()-t0:.1f}s", flush=True)
        pd.DataFrame(rows).to_csv(base_csv, index=False)

    if args.stage in ("ssl_main", "all"):
        modes = ["mae", "infonce_cross", "infonce_within", "erase", "quarantine"]
        main_csv = out_dir / f"ssl_main_{args.tag}.csv"
        dyn_csv = out_dir / f"ssl_dynamics_{args.tag}.csv"
        done_keys = set()
        main_rows: List[Dict] = []
        dyn_rows: List[Dict] = []
        if main_csv.exists():
            prev = pd.read_csv(main_csv)
            main_rows = prev.to_dict("records")
            for _, r in prev.iterrows():
                done_keys.add((str(r["mode"]), int(r["fold"]), int(r["seed"])))
        if dyn_csv.exists():
            dyn_rows = pd.read_csv(dyn_csv).to_dict("records")

        for f_idx in args.folds:
            f = folds[f_idx]
            tr_idx = f["train_idx"]
            bundle = make_eval_bundle(x_all, y_all, subj_all, run_all, is_lr, erd_all, slope_all, tr_idx, f["test_idx"])
            for mode in modes:
                for seed in args.seeds:
                    key = (mode, f_idx, seed)
                    if key in done_keys:
                        print(f"[ssl_main] skipping cached {key}")
                        continue
                    t0 = time.time()
                    model, history = train_ssl_model(
                        mode=mode,
                        x_train_ssl=x_all[tr_idx],
                        subj_train_ssl=subj_all[tr_idx],
                        eval_bundle=bundle,
                        cfg=cfg,
                        seed=seed,
                        device=device,
                        epochs_override=args.epochs,
                        probe_every_override=max(1, args.epochs // 4),
                    )
                    metrics = evaluate_full_model(model, bundle, device, seed, bnci_data=bnci_data, lee_data=lee_data, use_ea=args.use_ea)
                    dt = time.time() - t0
                    rec = {
                        "mode": mode,
                        "fold": f_idx,
                        "seed": seed,
                        "tag": args.tag,
                        "epochs": args.epochs,
                        "lambda_adv": cfg["loss_weights"]["default_lambda_adv"] if mode in ("erase", "quarantine") else 0.0,
                        "runtime_sec": round(dt, 2),
                        **metrics,
                    }
                    main_rows.append(rec)
                    for h in history:
                        dyn_rows.append({"mode": mode, "fold": f_idx, "seed": seed, "tag": args.tag, **h})
                    pd.DataFrame(main_rows).to_csv(main_csv, index=False)
                    pd.DataFrame(dyn_rows).to_csv(dyn_csv, index=False)
                    print(
                        f"[ssl_main] {mode:14s} f={f_idx} s={seed} "
                        f"cs={metrics['cs_bal_acc']:.3f} within={metrics['within_bal_acc']:.3f} "
                        f"vAUC={metrics['unseen_verif_auc']:.3f} erdR2={metrics['r2_erd_c3_c4']:.3f} "
                        f"t={dt:.1f}s"
                    )

    if args.stage in ("pareto_ablations", "all"):
        abl_csv = out_dir / f"ssl_pareto_ablations_{args.tag}.csv"
        abl_rows: List[Dict] = []
        done_abl = set()
        if abl_csv.exists():
            prev = pd.read_csv(abl_csv)
            abl_rows = prev.to_dict("records")
            for _, r in prev.iterrows():
                done_abl.add((str(r["exp_name"]), int(r["fold"]), int(r["seed"])))

        configs = [
            ("erase_lam_0.0", "erase", 0.0, True, True),
            ("erase_lam_0.05", "erase", 0.05, True, True),
            ("erase_lam_0.25", "erase", 0.25, True, True),
            ("erase_lam_0.75", "erase", 0.75, True, True),
            ("erase_lam_1.5", "erase", 1.5, True, True),
            ("quar_lam_0.0", "quarantine", 0.0, True, True),
            ("quar_lam_0.05", "quarantine", 0.05, True, True),
            ("quar_lam_0.25", "quarantine", 0.25, True, True),
            ("quar_lam_0.75", "quarantine", 0.75, True, True),
            ("quar_lam_1.5", "quarantine", 1.5, True, True),
            ("quar_no_spatial_drop", "quarantine", 0.25, False, True),
            ("quar_no_spectral", "quarantine", 0.25, True, False),
            ("mae_no_spatial_drop", "mae", 0.0, False, True),
            ("mae_no_spectral", "mae", 0.0, True, False),
        ]
        abl_folds = args.folds[:2] if len(args.folds) >= 2 else args.folds
        abl_seeds = args.seeds[:1]
        for f_idx in abl_folds:
            f = folds[f_idx]
            tr_idx = f["train_idx"]
            bundle = make_eval_bundle(x_all, y_all, subj_all, run_all, is_lr, erd_all, slope_all, tr_idx, f["test_idx"])
            for exp_name, mode, lam, sp_drop, use_spec in configs:
                for seed in abl_seeds:
                    key = (exp_name, f_idx, seed)
                    if key in done_abl:
                        print(f"[ablation] skipping cached {key}")
                        continue
                    t0 = time.time()
                    model, _ = train_ssl_model(
                        mode=mode,
                        x_train_ssl=x_all[tr_idx],
                        subj_train_ssl=subj_all[tr_idx],
                        eval_bundle=bundle,
                        cfg=cfg,
                        seed=seed,
                        device=device,
                        lambda_adv=lam,
                        use_spatial_dropout=sp_drop,
                        use_spectral=use_spec,
                        epochs_override=args.epochs,
                        probe_every_override=args.epochs,
                    )
                    metrics = evaluate_full_model(model, bundle, device, seed, bnci_data=bnci_data, lee_data=lee_data, use_ea=args.use_ea)
                    dt = time.time() - t0
                    abl_rows.append({
                        "exp_name": exp_name,
                        "mode": mode,
                        "lambda_adv": lam,
                        "use_spatial_dropout": int(sp_drop),
                        "use_spectral": int(use_spec),
                        "fold": f_idx,
                        "seed": seed,
                        "tag": args.tag,
                        "runtime_sec": round(dt, 2),
                        **metrics,
                    })
                    pd.DataFrame(abl_rows).to_csv(abl_csv, index=False)
                    print(
                        f"[ablation] {exp_name:22s} f={f_idx} "
                        f"cs={metrics['cs_bal_acc']:.3f} within={metrics['within_bal_acc']:.3f} "
                        f"vAUC={metrics['unseen_verif_auc']:.3f} erdR2={metrics['r2_erd_c3_c4']:.3f} "
                        f"t={dt:.1f}s"
                    )


if __name__ == "__main__":
    main()
