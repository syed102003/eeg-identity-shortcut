import math
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from src.evaluation.metrics import (
    cross_subject_mean_mmd,
    dsp_biomarker_r2,
    effective_rank,
    linear_probe_task,
    seen_subject_id_probe,
    unseen_task_matched_verification,
)
from src.models.encoder import (
    DualSubspaceSSLModel,
    apply_eeg_augmentations,
    cross_subspace_orthogonality_loss,
    infonce_loss,
    masked_time_patch,
    vicreg_var_cov_loss,
)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def extract_embeddings(
    model: DualSubspaceSSLModel,
    x_np: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    model.eval()
    z_inv_list: List[np.ndarray] = []
    z_id_list: List[np.ndarray] = []
    for start in range(0, len(x_np), batch_size):
        xb = torch.tensor(x_np[start : start + batch_size], dtype=torch.float32, device=device)
        zi, zd = model.encode(xb)
        z_inv_list.append(zi.cpu().numpy())
        if zd is not None:
            z_id_list.append(zd.cpu().numpy())
    z_inv_all = np.concatenate(z_inv_list, axis=0)
    z_id_all = np.concatenate(z_id_list, axis=0) if z_id_list else None
    return z_inv_all, z_id_all


def grl_schedule(epoch: int, total_epochs: int, target_lambda: float) -> float:
    p = epoch / max(total_epochs - 1, 1)
    factor = 2.0 / (1.0 + math.exp(-5.0 * p)) - 1.0
    return float(target_lambda * factor)


def train_ssl_model(
    mode: str,
    x_train_ssl: np.ndarray,
    subj_train_ssl: np.ndarray,
    eval_bundle: Dict[str, np.ndarray],
    cfg: Dict,
    seed: int,
    device: torch.device,
    lambda_adv: Optional[float] = None,
    use_spatial_dropout: bool = True,
    use_spectral: bool = True,
    epochs_override: Optional[int] = None,
    probe_every_override: Optional[int] = None,
) -> Tuple[DualSubspaceSSLModel, List[Dict[str, float]]]:
    set_seed(seed)
    unique_subjs = np.unique(subj_train_ssl)
    subj_to_idx = {int(s): i for i, s in enumerate(unique_subjs)}
    y_subj_idx = np.array([subj_to_idx[int(s)] for s in subj_train_ssl], dtype=np.int64)

    model_cfg = cfg["model"]
    loss_cfg = cfg["loss_weights"]
    train_cfg = cfg["training"]
    target_lambda = float(loss_cfg["default_lambda_adv"] if lambda_adv is None else lambda_adv)
    n_epochs = int(train_cfg["ssl_epochs"] if epochs_override is None else epochs_override)
    probe_every = int(train_cfg["probe_every_epochs"] if probe_every_override is None else probe_every_override)

    model = DualSubspaceSSLModel(
        mode=mode,
        n_train_subjects=len(unique_subjs),
        n_channels=x_train_ssl.shape[1],
        n_samples=x_train_ssl.shape[2],
        hidden_dim=int(model_cfg["hidden_dim"]),
        z_inv_dim=int(model_cfg["z_inv_dim"]),
        z_id_dim=int(model_cfg["z_id_dim"]),
        patch_size=int(model_cfg["patch_size"]),
        dropout=float(model_cfg["dropout"]),
        use_spectral=use_spectral,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(n_epochs, 1))

    ds = TensorDataset(
        torch.tensor(x_train_ssl, dtype=torch.float32),
        torch.tensor(y_subj_idx, dtype=torch.long),
    )
    loader = DataLoader(ds, batch_size=int(train_cfg["batch_size"]), shuffle=True, drop_last=False)

    history: List[Dict[str, float]] = []

    def _run_probe(ep: int, mean_loss: float) -> Dict[str, float]:
        z_tr_lr, zd_tr_lr = extract_embeddings(model, eval_bundle["x_tr_lr"], device)
        z_te_lr, zd_te_lr = extract_embeddings(model, eval_bundle["x_te_lr"], device)
        task_res = linear_probe_task(z_tr_lr, eval_bundle["y_tr_lr"], z_te_lr, eval_bundle["y_te_lr"], seed=seed)
        tr_r = eval_bundle["run_tr_lr"]
        r_early = np.isin(tr_r, [4, 8])
        r_late = tr_r == 12
        if np.any(r_early) and np.any(r_late):
            within_res = linear_probe_task(
                z_tr_lr[r_early], eval_bundle["y_tr_lr"][r_early],
                z_tr_lr[r_late], eval_bundle["y_tr_lr"][r_late],
                seed=seed,
            )
            seen_id = seen_subject_id_probe(
                z_tr_lr[r_early], eval_bundle["subj_tr_lr"][r_early],
                z_tr_lr[r_late], eval_bundle["subj_tr_lr"][r_late],
                seed=seed,
            )
            acc_within = within_res["bal_acc"]
            seen_acc = seen_id["seen_id_acc"]
        else:
            acc_within = float("nan")
            seen_acc = float("nan")

        verif = unseen_task_matched_verification(
            z_te_lr,
            eval_bundle["subj_te_lr"],
            eval_bundle["run_te_lr"],
            eval_bundle["y_te_lr"],
            max_pairs=2000,
            seed=seed,
        )
        eff_r = effective_rank(z_te_lr)
        dsp = dsp_biomarker_r2(z_te_lr, eval_bundle["erd_te_lr"], eval_bundle["slope_te_lr"], seed=seed)
        mmd = cross_subject_mean_mmd(z_te_lr, eval_bundle["subj_te_lr"], max_pairs=15, seed=seed)

        row: Dict[str, float] = {
            "epoch": float(ep),
            "loss": float(mean_loss),
            "task_bal_acc": task_res["bal_acc"],
            "task_auroc": task_res["auroc"],
            "task_ece": task_res["ece"],
            "within_bal_acc": acc_within,
            "seen_id_acc": seen_acc,
            "unseen_verif_auc": verif["verif_auc"],
            "unseen_verif_eer": verif["verif_eer"],
            "eff_rank": eff_r,
            "r2_erd_c3_c4": dsp["r2_erd_c3_c4"],
            "r2_slope_1f": dsp["r2_slope_1f"],
            "mmd_cross_subj": mmd,
        }
        if zd_tr_lr is not None and zd_te_lr is not None:
            zid_task = linear_probe_task(zd_tr_lr, eval_bundle["y_tr_lr"], zd_te_lr, eval_bundle["y_te_lr"], seed=seed)
            zid_verif = unseen_task_matched_verification(
                zd_te_lr,
                eval_bundle["subj_te_lr"],
                eval_bundle["run_te_lr"],
                eval_bundle["y_te_lr"],
                max_pairs=2000,
                seed=seed,
            )
            row["zid_task_bal_acc"] = zid_task["bal_acc"]
            row["zid_unseen_verif_auc"] = zid_verif["verif_auc"]
        return row

    history.append(_run_probe(0, float("nan")))

    for epoch in range(1, n_epochs + 1):
        model.train()
        if model.has_grl and model.grl is not None:
            model.grl.set_lambda(grl_schedule(epoch - 1, n_epochs, target_lambda))
        epoch_losses: List[float] = []
        for xb, sb in loader:
            xb = xb.to(device)
            sb = sb.to(device)
            optimizer.zero_grad()

            if mode in ("infonce_cross", "infonce_within"):
                x1 = apply_eeg_augmentations(
                    xb,
                    spatial_dropout_prob=float(model_cfg["spatial_dropout_prob"]),
                    freq_mask_prob=float(model_cfg["freq_mask_prob"]),
                    noise_std=float(model_cfg["noise_std"]),
                    use_spatial_dropout=use_spatial_dropout,
                )
                x2 = apply_eeg_augmentations(
                    xb,
                    spatial_dropout_prob=float(model_cfg["spatial_dropout_prob"]),
                    freq_mask_prob=float(model_cfg["freq_mask_prob"]),
                    noise_std=float(model_cfg["noise_std"]),
                    use_spatial_dropout=use_spatial_dropout,
                )
                z1, z2 = model.forward_contrastive(x1, x2)
                loss = infonce_loss(
                    z1, z2, sb,
                    temperature=float(model_cfg["temperature"]),
                    within_subject_only=(mode == "infonce_within"),
                )
            else:
                x_aug = apply_eeg_augmentations(
                    xb,
                    spatial_dropout_prob=float(model_cfg["spatial_dropout_prob"]),
                    freq_mask_prob=float(model_cfg["freq_mask_prob"]),
                    noise_std=float(model_cfg["noise_std"]),
                    use_spatial_dropout=use_spatial_dropout,
                )
                x_masked, mask = masked_time_patch(
                    x_aug,
                    patch_size=int(model_cfg["patch_size"]),
                    mask_ratio=float(model_cfg["mask_ratio"]),
                )
                out = model.forward_mae(x_masked)
                recon = out["recon"]
                target_spec = model.compute_pooled_spec_target(xb)
                loss_rec = F.mse_loss(recon, target_spec)
                loss = loss_rec
                z_inv = out["z_inv"]
                if mode in ("erase", "quarantine"):
                    var_l, cov_l = vicreg_var_cov_loss(z_inv)
                    loss = loss + float(loss_cfg["lambda_var"]) * var_l + float(loss_cfg["lambda_cov"]) * cov_l
                    if out["adv_logits"] is not None:
                        loss = loss + F.cross_entropy(out["adv_logits"], sb)
                if mode == "quarantine":
                    z_id = out["z_id"]
                    if out["id_logits"] is not None:
                        loss = loss + float(loss_cfg["lambda_id"]) * F.cross_entropy(out["id_logits"], sb)
                    if z_id is not None:
                        loss = loss + float(loss_cfg["lambda_orth"]) * cross_subspace_orthogonality_loss(z_inv, z_id)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            epoch_losses.append(float(loss.item()))

        scheduler.step()
        mean_l = float(np.mean(epoch_losses))
        if epoch % probe_every == 0 or epoch == n_epochs:
            history.append(_run_probe(epoch, mean_l))

    return model, history


def train_supervised_baseline(
    model: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
) -> Dict[str, float]:
    from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

    set_seed(seed)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    ds = TensorDataset(
        torch.tensor(x_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(x_test, dtype=torch.float32, device=device))
        probs = F.softmax(logits, dim=-1).cpu().numpy()
    preds = np.argmax(probs, axis=1)
    return {
        "bal_acc": float(balanced_accuracy_score(y_test, preds)),
        "macro_f1": float(f1_score(y_test, preds, average="macro")),
        "auroc": float(roc_auc_score(y_test, probs[:, 1])),
    }
