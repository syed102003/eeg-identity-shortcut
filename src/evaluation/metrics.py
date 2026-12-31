from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    acc = (preds == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        mask = (conf > bins[b]) & (conf <= bins[b + 1]) if b > 0 else (conf >= bins[b]) & (conf <= bins[b + 1])
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(np.mean(acc[mask]) - np.mean(conf[mask]))
    return float(ece)


def linear_probe_task(
    z_train: np.ndarray,
    y_train: np.ndarray,
    z_test: np.ndarray,
    y_test: np.ndarray,
    seed: int = 20261229,
) -> Dict[str, float]:
    scaler = StandardScaler()
    x_tr = scaler.fit_transform(z_train)
    x_te = scaler.transform(z_test)
    clf = LogisticRegression(C=0.5, max_iter=1000, random_state=seed, class_weight="balanced")
    clf.fit(x_tr, y_train)
    preds = clf.predict(x_te)
    probs = clf.predict_proba(x_te)
    bal_acc = float(balanced_accuracy_score(y_test, preds))
    f1 = float(f1_score(y_test, preds, average="macro"))
    auroc = float(roc_auc_score(y_test, probs[:, 1])) if len(np.unique(y_test)) == 2 else float("nan")
    ece = compute_ece(probs, y_test)
    return {
        "bal_acc": bal_acc,
        "macro_f1": f1,
        "auroc": auroc,
        "ece": ece,
    }


def nonlinear_probe_task(
    z_train: np.ndarray,
    y_train: np.ndarray,
    z_test: np.ndarray,
    y_test: np.ndarray,
    seed: int = 20261229,
    epochs: int = 60,
) -> Dict[str, float]:
    torch.manual_seed(seed)
    scaler = StandardScaler()
    x_tr = torch.tensor(scaler.fit_transform(z_train), dtype=torch.float32)
    x_te = torch.tensor(scaler.transform(z_test), dtype=torch.float32)
    y_tr = torch.tensor(y_train, dtype=torch.long)
    dim = x_tr.shape[1]
    model = nn.Sequential(
        nn.Linear(dim, 64),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(64, 2),
    )
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-3)
    for _ in range(epochs):
        opt.zero_grad()
        logits = model(x_tr)
        loss = F.cross_entropy(logits, y_tr)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        probs = F.softmax(model(x_te), dim=-1).numpy()
    preds = np.argmax(probs, axis=1)
    return {
        "mlp_bal_acc": float(balanced_accuracy_score(y_test, preds)),
        "mlp_auroc": float(roc_auc_score(y_test, probs[:, 1])) if len(np.unique(y_test)) == 2 else float("nan"),
    }


def seen_subject_id_probe(
    z_tr_runs: np.ndarray,
    subj_tr_runs: np.ndarray,
    z_holdout_run: np.ndarray,
    subj_holdout_run: np.ndarray,
    seed: int = 20261229,
) -> Dict[str, float]:
    scaler = StandardScaler()
    x_tr = scaler.fit_transform(z_tr_runs)
    x_te = scaler.transform(z_holdout_run)
    clf = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
    clf.fit(x_tr, subj_tr_runs)
    preds = clf.predict(x_te)
    acc = float(np.mean(preds == subj_holdout_run))
    n_classes = len(np.unique(subj_tr_runs))
    chance = 1.0 / max(n_classes, 1)
    return {
        "seen_id_acc": acc,
        "seen_id_chance": float(chance),
    }


def _l2_normalize(z: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    return z / np.maximum(norms, 1e-8)


def _compute_eer(labels: np.ndarray, scores: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1.0 - tpr
    idx = int(np.argmin(np.abs(fpr - fnr)))
    return float(0.5 * (fpr[idx] + fnr[idx]))


def unseen_task_matched_verification(
    z: np.ndarray,
    subject_ids: np.ndarray,
    session_or_run_ids: np.ndarray,
    task_labels: np.ndarray,
    max_pairs: int = 4000,
    seed: int = 20261229,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    z_n = _l2_normalize(z - np.mean(z, axis=0, keepdims=True))
    pos_scores: List[float] = []
    neg_scores: List[float] = []
    unique_tasks = np.unique(task_labels)

    for task in unique_tasks:
        t_mask = task_labels == task
        idx_t = np.where(t_mask)[0]
        subj_t = subject_ids[idx_t]
        run_t = session_or_run_ids[idx_t]
        unique_s = np.unique(subj_t)
        if len(unique_s) < 2:
            continue
        by_s_r: Dict[Tuple[int, int], np.ndarray] = {}
        for s in unique_s:
            for r in np.unique(run_t[subj_t == s]):
                sel = idx_t[(subj_t == s) & (run_t == r)]
                if len(sel) > 0:
                    by_s_r[(int(s), int(r))] = sel
        pos_budget = max_pairs // (2 * max(len(unique_tasks), 1))
        for _ in range(pos_budget):
            s = int(rng.choice(unique_s))
            runs_s = [r for (su, r) in by_s_r if su == s]
            if len(runs_s) < 2:
                continue
            r1, r2 = rng.choice(runs_s, size=2, replace=False)
            i1 = int(rng.choice(by_s_r[(s, int(r1))]))
            i2 = int(rng.choice(by_s_r[(s, int(r2))]))
            pos_scores.append(float(np.dot(z_n[i1], z_n[i2])))
        for _ in range(pos_budget):
            s1, s2 = rng.choice(unique_s, size=2, replace=False)
            r1s = [r for (su, r) in by_s_r if su == int(s1)]
            r2s = [r for (su, r) in by_s_r if su == int(s2)]
            if not r1s or not r2s:
                continue
            r1 = int(rng.choice(r1s))
            r2 = int(rng.choice(r2s))
            i1 = int(rng.choice(by_s_r[(int(s1), r1)]))
            i2 = int(rng.choice(by_s_r[(int(s2), r2)]))
            neg_scores.append(float(np.dot(z_n[i1], z_n[i2])))

    if len(pos_scores) < 10 or len(neg_scores) < 10:
        return {"verif_auc": float("nan"), "verif_eer": float("nan"), "n_pos": 0.0, "n_neg": 0.0}
    labels = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    scores = np.array(pos_scores + neg_scores, dtype=np.float64)
    return {
        "verif_auc": float(roc_auc_score(labels, scores)),
        "verif_eer": _compute_eer(labels, scores),
        "n_pos": float(len(pos_scores)),
        "n_neg": float(len(neg_scores)),
    }


def unseen_rank1_retrieval(
    z_gallery: np.ndarray,
    subj_gallery: np.ndarray,
    z_query: np.ndarray,
    subj_query: np.ndarray,
) -> Dict[str, float]:
    mean_g = np.mean(z_gallery, axis=0, keepdims=True)
    g_n = _l2_normalize(z_gallery - mean_g)
    q_n = _l2_normalize(z_query - mean_g)
    unique_s = np.unique(subj_gallery)
    centroids = np.stack([np.mean(g_n[subj_gallery == s], axis=0) for s in unique_s], axis=0)
    centroids = _l2_normalize(centroids)
    sims = q_n @ centroids.T
    pred_idx = np.argmax(sims, axis=1)
    pred_s = unique_s[pred_idx]
    valid = np.isin(subj_query, unique_s)
    if not np.any(valid):
        return {"rank1": float("nan"), "rank1_chance": float("nan")}
    return {
        "rank1": float(np.mean(pred_s[valid] == subj_query[valid])),
        "rank1_chance": float(1.0 / len(unique_s)),
    }


def nonlinear_verification_probe(
    z_train_seen: np.ndarray,
    subj_train_seen: np.ndarray,
    run_train_seen: np.ndarray,
    z_test_unseen: np.ndarray,
    subj_test_unseen: np.ndarray,
    run_test_unseen: np.ndarray,
    task_test_unseen: np.ndarray,
    seed: int = 20261229,
) -> Dict[str, float]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    scaler = StandardScaler()
    z_tr = torch.tensor(scaler.fit_transform(z_train_seen), dtype=torch.float32)
    z_te = scaler.transform(z_test_unseen)
    dim = z_tr.shape[1]

    net = nn.Sequential(
        nn.Linear(dim, 64),
        nn.ReLU(),
        nn.Linear(64, 32),
    )
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
    unique_s = np.unique(subj_train_seen)
    if len(unique_s) < 2:
        return {"mlp_verif_auc": float("nan"), "mlp_verif_eer": float("nan")}
    s_to_runs: Dict[int, Dict[int, np.ndarray]] = {}
    for s in unique_s:
        idx_s = np.where(subj_train_seen == s)[0]
        r_map: Dict[int, np.ndarray] = {}
        for r in np.unique(run_train_seen[idx_s]):
            r_map[int(r)] = idx_s[run_train_seen[idx_s] == r]
        if len(r_map) >= 2:
            s_to_runs[int(s)] = r_map
    valid_s = list(s_to_runs.keys())
    if len(valid_s) < 2:
        return {"mlp_verif_auc": float("nan"), "mlp_verif_eer": float("nan")}

    for _ in range(120):
        anchors, positives, negatives = [], [], []
        for _ in range(64):
            s = int(rng.choice(valid_s))
            r1, r2 = rng.choice(list(s_to_runs[s].keys()), size=2, replace=False)
            s_neg = int(rng.choice([x for x in valid_s if x != s]))
            rn = int(rng.choice(list(s_to_runs[s_neg].keys())))
            anchors.append(int(rng.choice(s_to_runs[s][int(r1)])))
            positives.append(int(rng.choice(s_to_runs[s][int(r2)])))
            negatives.append(int(rng.choice(s_to_runs[s_neg][rn])))
        ea = F.normalize(net(z_tr[anchors]), dim=-1)
        ep = F.normalize(net(z_tr[positives]), dim=-1)
        en = F.normalize(net(z_tr[negatives]), dim=-1)
        pos_sim = (ea * ep).sum(dim=-1)
        neg_sim = (ea * en).sum(dim=-1)
        loss = F.relu(0.3 - pos_sim + neg_sim).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    net.eval()
    with torch.no_grad():
        proj_te = net(torch.tensor(z_te, dtype=torch.float32)).numpy()
    res = unseen_task_matched_verification(proj_te, subj_test_unseen, run_test_unseen, task_test_unseen, seed=seed)
    return {
        "mlp_verif_auc": res["verif_auc"],
        "mlp_verif_eer": res["verif_eer"],
    }


def variance_partition_subj_task(
    z: np.ndarray,
    subject_ids: np.ndarray,
    task_labels: np.ndarray,
) -> Dict[str, float]:
    zc = z - np.mean(z, axis=0, keepdims=True)
    tot_var = float(np.sum(zc ** 2))
    if tot_var < 1e-12:
        return {"r2_subj": 0.0, "r2_task": 0.0, "r2_shared_or_inter": 0.0}
    unique_s = np.unique(subject_ids)
    unique_t = np.unique(task_labels)
    x_s = np.zeros((len(z), len(unique_s)), dtype=np.float64)
    for i, s in enumerate(unique_s):
        x_s[subject_ids == s, i] = 1.0
    x_t = np.zeros((len(z), len(unique_t)), dtype=np.float64)
    for i, t in enumerate(unique_t):
        x_t[task_labels == t, i] = 1.0
    x_st = np.concatenate([x_s, x_t], axis=1)

    def _r2(design: np.ndarray) -> float:
        coef, _, _, _ = np.linalg.lstsq(design, zc, rcond=None)
        resid = zc - design @ coef
        return float(max(0.0, 1.0 - np.sum(resid ** 2) / tot_var))

    r2_s = _r2(x_s)
    r2_t = _r2(x_t)
    r2_st = _r2(x_st)
    partial_s = max(0.0, r2_st - r2_t)
    partial_t = max(0.0, r2_st - r2_s)
    return {
        "r2_subj_total": r2_s,
        "r2_task_total": r2_t,
        "r2_subj_partial": partial_s,
        "r2_task_partial": partial_t,
        "r2_joint": r2_st,
    }


def effective_rank(z: np.ndarray) -> float:
    zc = z - np.mean(z, axis=0, keepdims=True)
    _, svals, _ = np.linalg.svd(zc, full_matrices=False)
    p = svals / (np.sum(svals) + 1e-12)
    p = p[p > 1e-12]
    entropy = -np.sum(p * np.log(p))
    return float(np.exp(entropy))


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    xc = x - np.mean(x, axis=0, keepdims=True)
    yc = y - np.mean(y, axis=0, keepdims=True)
    num = np.linalg.norm(xc.T @ yc, ord="fro") ** 2
    den = np.linalg.norm(xc.T @ xc, ord="fro") * np.linalg.norm(yc.T @ yc, ord="fro")
    if den < 1e-12:
        return 0.0
    return float(num / den)


def rbf_mmd(x: np.ndarray, y: np.ndarray, max_samples: int = 400, seed: int = 20261229) -> float:
    rng = np.random.default_rng(seed)
    if len(x) > max_samples:
        x = x[rng.choice(len(x), max_samples, replace=False)]
    if len(y) > max_samples:
        y = y[rng.choice(len(y), max_samples, replace=False)]
    combined = np.concatenate([x, y], axis=0)
    dists_sq = np.sum((combined[:, None, :] - combined[None, :, :]) ** 2, axis=-1)
    med = float(np.median(dists_sq[dists_sq > 0]))
    if med < 1e-12:
        return 0.0
    gamma = 1.0 / (2.0 * med)
    k_xx = np.exp(-gamma * np.sum((x[:, None, :] - x[None, :, :]) ** 2, axis=-1))
    k_yy = np.exp(-gamma * np.sum((y[:, None, :] - y[None, :, :]) ** 2, axis=-1))
    k_xy = np.exp(-gamma * np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=-1))
    mmd_sq = float(np.mean(k_xx) + np.mean(k_yy) - 2.0 * np.mean(k_xy))
    return float(max(0.0, mmd_sq))


def cross_subject_mean_mmd(z: np.ndarray, subject_ids: np.ndarray, max_pairs: int = 25, seed: int = 20261229) -> float:
    rng = np.random.default_rng(seed)
    unique_s = np.unique(subject_ids)
    if len(unique_s) < 2:
        return float("nan")
    vals: List[float] = []
    for _ in range(max_pairs):
        s1, s2 = rng.choice(unique_s, size=2, replace=False)
        x1 = z[subject_ids == s1]
        x2 = z[subject_ids == s2]
        if len(x1) >= 4 and len(x2) >= 4:
            vals.append(rbf_mmd(x1, x2, max_samples=120, seed=int(rng.integers(0, 1_000_000))))
    return float(np.mean(vals)) if vals else float("nan")


def dsp_biomarker_r2(z: np.ndarray, erd_c3_c4: np.ndarray, slope_1f: np.ndarray, seed: int = 20261229) -> Dict[str, float]:
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    r2_erd_list: List[float] = []
    r2_slope_list: List[float] = []
    for tr, te in kf.split(z):
        sc = StandardScaler()
        x_tr = sc.fit_transform(z[tr])
        x_te = sc.transform(z[te])
        reg_e = Ridge(alpha=10.0).fit(x_tr, erd_c3_c4[tr])
        reg_s = Ridge(alpha=10.0).fit(x_tr, slope_1f[tr])
        r2_erd_list.append(float(reg_e.score(x_te, erd_c3_c4[te])))
        r2_slope_list.append(float(reg_s.score(x_te, slope_1f[te])))
    return {
        "r2_erd_c3_c4": float(np.mean(r2_erd_list)),
        "r2_slope_1f": float(np.mean(r2_slope_list)),
    }
