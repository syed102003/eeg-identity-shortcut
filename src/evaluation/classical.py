import numpy as np
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from scipy.signal import butter, sosfiltfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _bandpass_batch(x: np.ndarray, sfreq: float, low: float, high: float) -> np.ndarray:
    nyq = 0.5 * sfreq
    sos = butter(4, [low / nyq, high / nyq], btype="bandpass", output="sos")
    return sosfiltfilt(sos, x, axis=-1).astype(np.float64)


def _fit_csp_filters(x: np.ndarray, y: np.ndarray, n_components: int = 4) -> np.ndarray:
    c0 = np.mean([np.cov(xi) for xi in x[y == 0]], axis=0)
    c1 = np.mean([np.cov(xi) for xi in x[y == 1]], axis=0)
    reg = 1e-5 * np.trace(c0 + c1) / x.shape[1] * np.eye(x.shape[1])
    c0 += reg
    c1 += reg
    cc = c0 + c1
    eigvals, eigvecs = np.linalg.eigh(cc)
    eigvals = np.maximum(eigvals, 1e-8)
    whitening = (eigvecs * (1.0 / np.sqrt(eigvals))[None, :]) @ eigvecs.T
    s0 = whitening @ c0 @ whitening.T
    vals, vecs = np.linalg.eigh(s0)
    order = np.argsort(np.abs(vals - 0.5))[::-1]
    selected = vecs[:, order[:n_components]]
    return (selected.T @ whitening).astype(np.float64)


def _csp_features(x: np.ndarray, filters: np.ndarray) -> np.ndarray:
    proj = np.einsum("kc,nct->nkt", filters, x)
    var = np.var(proj, axis=-1)
    var = var / (np.sum(var, axis=-1, keepdims=True) + 1e-12)
    return np.log(np.maximum(var, 1e-12))


def run_fbcsp_lda(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    sfreq: float = 160.0,
) -> dict:
    bands = [(8.0, 12.0), (12.0, 16.0), (16.0, 22.0), (22.0, 30.0)]
    tr_feats = []
    te_feats = []
    for low, high in bands:
        xtr_b = _bandpass_batch(x_train, sfreq, low, high)
        xte_b = _bandpass_batch(x_test, sfreq, low, high)
        w = _fit_csp_filters(xtr_b, y_train, n_components=4)
        tr_feats.append(_csp_features(xtr_b, w))
        te_feats.append(_csp_features(xte_b, w))
    f_tr = np.concatenate(tr_feats, axis=1)
    f_te = np.concatenate(te_feats, axis=1)
    k = min(10, f_tr.shape[1])
    pipe = make_pipeline(SelectKBest(f_classif, k=k), StandardScaler(), LinearDiscriminantAnalysis())
    pipe.fit(f_tr, y_train)
    preds = pipe.predict(f_te)
    probs = pipe.predict_proba(f_te)
    return {
        "bal_acc": float(balanced_accuracy_score(y_test, preds)),
        "macro_f1": float(f1_score(y_test, preds, average="macro")),
        "auroc": float(roc_auc_score(y_test, probs[:, 1])),
    }


def run_riemannian_lr(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    sfreq: float = 160.0,
    seed: int = 20261229,
) -> dict:
    xtr_b = _bandpass_batch(x_train, sfreq, 8.0, 30.0)
    xte_b = _bandpass_batch(x_test, sfreq, 8.0, 30.0)
    cov_est = Covariances(estimator="lwf")
    cov_tr = cov_est.fit_transform(xtr_b)
    cov_te = cov_est.transform(xte_b)
    ts = TangentSpace(metric="riemann")
    t_tr = ts.fit_transform(cov_tr)
    t_te = ts.transform(cov_te)
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000, random_state=seed, class_weight="balanced"))
    clf.fit(t_tr, y_train)
    preds = clf.predict(t_te)
    probs = clf.predict_proba(t_te)
    return {
        "bal_acc": float(balanced_accuracy_score(y_test, preds)),
        "macro_f1": float(f1_score(y_test, preds, average="macro")),
        "auroc": float(roc_auc_score(y_test, probs[:, 1])),
    }
