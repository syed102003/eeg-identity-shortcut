from typing import Dict, List, Sequence, Tuple
import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt, welch


def normalize_channel_name(name: str) -> str:
    cleaned = name.strip().replace(".", "").replace(" ", "").upper()
    return cleaned


def match_channel_indices(source_channels: Sequence[str], target_channels: Sequence[str]) -> List[int]:
    lookup: Dict[str, int] = {}
    for idx, ch in enumerate(source_channels):
        norm = normalize_channel_name(ch)
        if norm not in lookup:
            lookup[norm] = idx
    indices: List[int] = []
    missing: List[str] = []
    for target in target_channels:
        norm_t = normalize_channel_name(target)
        if norm_t in lookup:
            indices.append(lookup[norm_t])
        else:
            missing.append(target)
    if missing:
        raise ValueError(f"Missing required channels: {missing}")
    return indices


def apply_bandpass(signal: np.ndarray, sfreq: float, low: float = 0.5, high: float = 45.0, order: int = 4) -> np.ndarray:
    nyquist = 0.5 * sfreq
    sos = butter(order, [low / nyquist, high / nyquist], btype="bandpass", output="sos")
    return sosfiltfilt(sos, signal, axis=-1).astype(np.float32)


def apply_common_average_reference(signal: np.ndarray) -> np.ndarray:
    mean_ref = np.mean(signal, axis=-2, keepdims=True)
    return (signal - mean_ref).astype(np.float32)


def resample_signal(signal: np.ndarray, orig_sfreq: float, target_sfreq: float) -> np.ndarray:
    orig_i = int(round(orig_sfreq))
    targ_i = int(round(target_sfreq))
    if orig_i == targ_i:
        return signal.astype(np.float32)
    gcd_val = int(np.gcd(orig_i, targ_i))
    up = targ_i // gcd_val
    down = orig_i // gcd_val
    return resample_poly(signal, up, down, axis=-1).astype(np.float32)


def robust_zscore_run(signal: np.ndarray, clip_sigma: float = 8.0) -> np.ndarray:
    med = np.median(signal, axis=-1, keepdims=True)
    q75 = np.percentile(signal, 75, axis=-1, keepdims=True)
    q25 = np.percentile(signal, 25, axis=-1, keepdims=True)
    iqr = q75 - q25
    scale = iqr / 1.3489795
    std_fallback = np.std(signal, axis=-1, keepdims=True)
    scale = np.where(scale < 1e-6, np.where(std_fallback < 1e-6, 1.0, std_fallback), scale)
    normed = (signal - med) / scale
    return np.clip(normed, -clip_sigma, clip_sigma).astype(np.float32)


def robust_zscore_trials(trials: np.ndarray, clip_sigma: float = 8.0) -> np.ndarray:
    flat = np.transpose(trials, (1, 0, 2)).reshape(trials.shape[1], -1)
    med = np.median(flat, axis=-1, keepdims=True)
    q75 = np.percentile(flat, 75, axis=-1, keepdims=True)
    q25 = np.percentile(flat, 25, axis=-1, keepdims=True)
    scale = (q75 - q25) / 1.3489795
    std_fallback = np.std(flat, axis=-1, keepdims=True)
    scale = np.where(scale < 1e-6, np.where(std_fallback < 1e-6, 1.0, std_fallback), scale)
    normed = (trials - med[None, :, :]) / scale[None, :, :]
    return np.clip(normed, -clip_sigma, clip_sigma).astype(np.float32)


def apply_euclidean_alignment(trials: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    n_trials, n_ch, n_time = trials.shape
    if n_trials == 0:
        return trials.astype(np.float32)
    cov_sum = np.zeros((n_ch, n_ch), dtype=np.float64)
    for i in range(n_trials):
        x = trials[i].astype(np.float64)
        x = x - np.mean(x, axis=-1, keepdims=True)
        cov_sum += (x @ x.T) / max(n_time - 1, 1)
    ref_cov = cov_sum / n_trials
    ref_cov += eps * np.trace(ref_cov) / n_ch * np.eye(n_ch)
    eigvals, eigvecs = np.linalg.eigh(ref_cov)
    eigvals = np.maximum(eigvals, eps)
    inv_sqrt = (eigvecs * (1.0 / np.sqrt(eigvals))[None, :]) @ eigvecs.T
    aligned = np.einsum("ij,njt->nit", inv_sqrt, trials.astype(np.float64))
    return aligned.astype(np.float32)


def compute_dsp_biomarkers(
    trials: np.ndarray,
    channels: Sequence[str],
    sfreq: float = 160.0,
) -> Tuple[np.ndarray, np.ndarray]:
    norm_ch = [normalize_channel_name(c) for c in channels]
    c3_idx = norm_ch.index("C3")
    c4_idx = norm_ch.index("C4")
    n_trials = trials.shape[0]
    erd_asym = np.zeros(n_trials, dtype=np.float32)
    slope_1f = np.zeros(n_trials, dtype=np.float32)
    nperseg = min(256, trials.shape[-1])
    for i in range(n_trials):
        freqs, psd = welch(trials[i], fs=sfreq, nperseg=nperseg, axis=-1)
        mu_beta = (freqs >= 8.0) & (freqs <= 30.0)
        p_c3 = np.mean(psd[c3_idx, mu_beta]) + 1e-12
        p_c4 = np.mean(psd[c4_idx, mu_beta]) + 1e-12
        erd_asym[i] = float(np.log(p_c3) - np.log(p_c4))
        aperiodic = (freqs >= 2.0) & (freqs <= 40.0)
        log_f = np.log10(freqs[aperiodic])
        mean_psd = np.mean(psd[:, aperiodic], axis=0) + 1e-12
        log_p = np.log10(mean_psd)
        slope = np.polyfit(log_f, log_p, 1)[0]
        slope_1f[i] = float(slope)
    return erd_asym, slope_1f
