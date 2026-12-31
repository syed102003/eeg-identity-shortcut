import argparse
import json
import os
import tempfile
import warnings
from pathlib import Path
from typing import Dict, List, Tuple
import mne
import numpy as np
import requests
from scipy.io import loadmat
from src.data.preprocessing import (
    apply_bandpass,
    apply_common_average_reference,
    compute_dsp_biomarkers,
    match_channel_indices,
    resample_signal,
    robust_zscore_run,
)

mne.set_log_level("ERROR")
warnings.filterwarnings("ignore")

PHYSIONET_BASE = "https://physionet.org/files/eegmmidb/1.0.0"
BNCI_BASE = "https://lampx.tugraz.at/~bci/database/001-2014"
LEE_S3_BASE = "https://s3.ap-northeast-1.wasabisys.com/gigadb-datasets/live/pub/10.5524/100001_101000/100542"


def download_file(url: str, dest: Path, timeout: int = 120) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        with open(dest, "wb") as handle:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    handle.write(chunk)


def extract_eegmmidb_run(
    edf_path: Path,
    target_channels: List[str],
    cfg_prep: Dict,
    is_lr_run: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose=False)
    ch_indices = match_channel_indices(raw.ch_names, target_channels)
    data = raw.get_data(picks=ch_indices).astype(np.float32) * 1e6
    sfreq = float(raw.info["sfreq"])
    data = apply_bandpass(
        data,
        sfreq,
        cfg_prep["bandpass_low"],
        cfg_prep["bandpass_high"],
        cfg_prep["butter_order"],
    )
    if cfg_prep["apply_car"]:
        data = apply_common_average_reference(data)
    data = resample_signal(data, sfreq, cfg_prep["target_sfreq"])
    data = robust_zscore_run(data, cfg_prep["robust_clip_sigma"])

    events, event_id = mne.events_from_annotations(raw, verbose=False)
    target_sfreq = float(cfg_prep["target_sfreq"])
    ratio = target_sfreq / sfreq
    win_start = int(round(cfg_prep["window_start_sec"] * target_sfreq))
    win_len = int(cfg_prep["window_samples"])

    t1_code = event_id.get("T1")
    t2_code = event_id.get("T2")
    trials: List[np.ndarray] = []
    labels: List[int] = []
    raw_codes: List[int] = []
    for ev in events:
        onset_orig = int(ev[0])
        code = int(ev[2])
        if code not in (t1_code, t2_code):
            continue
        start = int(round(onset_orig * ratio)) + win_start
        end = start + win_len
        if start < 0 or end > data.shape[1]:
            continue
        trials.append(data[:, start:end])
        if is_lr_run:
            labels.append(0 if code == t1_code else 1)
        else:
            labels.append(-1)
        raw_codes.append(1 if code == t1_code else 2)
    if not trials:
        empty = np.zeros((0, len(target_channels), win_len), dtype=np.float32)
        return empty, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    return np.stack(trials, axis=0), np.array(labels, dtype=np.int64), np.array(raw_codes, dtype=np.int64)


def prepare_eegmmidb(cfg: Dict, out_dir: Path, max_subjects: int = 0) -> Path:
    out_path = out_dir / "eegmmidb_processed.npz"
    if out_path.exists():
        print(f"Found cached {out_path}")
        return out_path
    prep = cfg["preprocessing"]
    target_channels = cfg["channels_22"]
    excluded = set(prep["eegmmidb_excluded_subjects"])
    lr_runs = set(prep["eegmmidb_lr_mi_runs"])
    pretrain_runs = list(prep["eegmmidb_pretrain_runs"])
    subjects = [s for s in range(1, 110) if s not in excluded]
    if max_subjects > 0:
        subjects = subjects[:max_subjects]

    all_x: List[np.ndarray] = []
    all_y: List[np.ndarray] = []
    all_raw_code: List[np.ndarray] = []
    all_subj: List[np.ndarray] = []
    all_run: List[np.ndarray] = []
    all_is_lr: List[np.ndarray] = []
    failed_files: List[str] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for idx, subj in enumerate(subjects):
            subj_str = f"S{subj:03d}"
            subj_trials = 0
            for run in pretrain_runs:
                fname = f"{subj_str}R{run:02d}.edf"
                url = f"{PHYSIONET_BASE}/{subj_str}/{fname}"
                tmp_edf = tmp_dir / fname
                try:
                    download_file(url, tmp_edf, timeout=90)
                    is_lr = run in lr_runs
                    x, y, raw_code = extract_eegmmidb_run(tmp_edf, target_channels, prep, is_lr)
                    if len(x) > 0:
                        all_x.append(x)
                        all_y.append(y)
                        all_raw_code.append(raw_code)
                        all_subj.append(np.full(len(x), subj, dtype=np.int64))
                        all_run.append(np.full(len(x), run, dtype=np.int64))
                        all_is_lr.append(np.full(len(x), 1 if is_lr else 0, dtype=np.int64))
                        subj_trials += len(x)
                except Exception as exc:
                    failed_files.append(f"{fname}: {exc}")
                finally:
                    if tmp_edf.exists():
                        tmp_edf.unlink()
            if (idx + 1) % 10 == 0 or idx == 0 or (idx + 1) == len(subjects):
                print(f"[eegmmidb] {idx + 1}/{len(subjects)} ({subj_str}): +{subj_trials} trials")

    x_all = np.concatenate(all_x, axis=0).astype(np.float32)
    y_all = np.concatenate(all_y, axis=0).astype(np.int64)
    raw_code_all = np.concatenate(all_raw_code, axis=0).astype(np.int64)
    subj_all = np.concatenate(all_subj, axis=0).astype(np.int64)
    run_all = np.concatenate(all_run, axis=0).astype(np.int64)
    is_lr_all = np.concatenate(all_is_lr, axis=0).astype(np.int64)
    erd, slope = compute_dsp_biomarkers(x_all, target_channels, prep["target_sfreq"])

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        X=x_all,
        y_lr=y_all,
        raw_task_code=raw_code_all,
        subject_id=subj_all,
        run_id=run_all,
        is_lr_mi=is_lr_all,
        erd_c3_c4=erd,
        slope_1f=slope,
        channels=np.array(target_channels),
        sfreq=np.array([prep["target_sfreq"]], dtype=np.float32),
    )
    meta = {
        "dataset": "PhysioNet_EEGMMIDB",
        "subjects_clean": len(np.unique(subj_all)),
        "excluded_subjects": sorted(excluded),
        "total_trials": int(len(x_all)),
        "lr_mi_trials": int(np.sum(is_lr_all == 1)),
        "failed_files": failed_files,
        "size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
    }
    (out_dir / "eegmmidb_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[eegmmidb] Saved {out_path} ({meta['size_mb']} MB, {meta['total_trials']} trials, {meta['lr_mi_trials']} L/R MI)")
    return out_path


def extract_bnci2014_mat(
    mat_path: Path,
    cfg_prep: Dict,
    session_id: int,
    subject_id: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mat = loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
    data_runs = mat["data"]
    if not hasattr(data_runs, "__len__"):
        data_runs = [data_runs]
    target_sfreq = float(cfg_prep["target_sfreq"])
    win_start = int(round(cfg_prep["window_start_sec"] * target_sfreq))
    win_len = int(cfg_prep["window_samples"])

    trials: List[np.ndarray] = []
    labels: List[int] = []
    artifacts: List[int] = []
    runs: List[int] = []

    for run_idx, run_obj in enumerate(data_runs):
        y_vec = np.atleast_1d(run_obj.y)
        trial_vec = np.atleast_1d(run_obj.trial)
        if y_vec.size == 0 or trial_vec.size == 0:
            continue
        x_raw = np.asarray(run_obj.X, dtype=np.float32)[:, :22].T
        orig_sfreq = float(run_obj.fs)
        x_filt = apply_bandpass(
            x_raw,
            orig_sfreq,
            cfg_prep["bandpass_low"],
            cfg_prep["bandpass_high"],
            cfg_prep["butter_order"],
        )
        if cfg_prep["apply_car"]:
            x_filt = apply_common_average_reference(x_filt)
        x_res = resample_signal(x_filt, orig_sfreq, target_sfreq)
        x_norm = robust_zscore_run(x_res, cfg_prep["robust_clip_sigma"])
        art_vec = np.atleast_1d(run_obj.artifacts) if hasattr(run_obj, "artifacts") else np.zeros(len(trial_vec))
        ratio = target_sfreq / orig_sfreq
        for k in range(len(trial_vec)):
            cls = int(y_vec[k])
            if cls not in (1, 2):
                continue
            onset = int(round(float(trial_vec[k]) * ratio)) + win_start
            end = onset + win_len
            if onset < 0 or end > x_norm.shape[1]:
                continue
            trials.append(x_norm[:, onset:end])
            labels.append(0 if cls == 1 else 1)
            artifacts.append(int(art_vec[k]))
            runs.append(run_idx + 1)

    if not trials:
        empty = np.zeros((0, 22, win_len), dtype=np.float32)
        return empty, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    return (
        np.stack(trials, axis=0),
        np.array(labels, dtype=np.int64),
        np.array(artifacts, dtype=np.int64),
        np.array(runs, dtype=np.int64),
    )


def prepare_bnci2014(cfg: Dict, out_dir: Path) -> Path:
    out_path = out_dir / "bnci2014_processed.npz"
    if out_path.exists():
        print(f"Found cached {out_path}")
        return out_path
    prep = cfg["preprocessing"]
    target_channels = cfg["channels_22"]
    all_x: List[np.ndarray] = []
    all_y: List[np.ndarray] = []
    all_subj: List[np.ndarray] = []
    all_sess: List[np.ndarray] = []
    all_run: List[np.ndarray] = []
    all_art: List[np.ndarray] = []
    failed: List[str] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for subj in prep["bnci2014_subjects"]:
            for sess_idx, suffix in enumerate(["T", "E"]):
                fname = f"A{subj:02d}{suffix}.mat"
                url = f"{BNCI_BASE}/{fname}"
                tmp_mat = tmp_dir / fname
                try:
                    download_file(url, tmp_mat, timeout=120)
                    x, y, art, run_ids = extract_bnci2014_mat(tmp_mat, prep, sess_idx, subj)
                    if len(x) > 0:
                        all_x.append(x)
                        all_y.append(y)
                        all_subj.append(np.full(len(x), subj, dtype=np.int64))
                        all_sess.append(np.full(len(x), sess_idx, dtype=np.int64))
                        all_run.append(run_ids)
                        all_art.append(art)
                    print(f"[BNCI2014_001] {fname}: +{len(x)} L/R trials")
                except Exception as exc:
                    failed.append(f"{fname}: {exc}")
                    print(f"[BNCI2014_001] FAILED {fname}: {exc}")
                finally:
                    if tmp_mat.exists():
                        tmp_mat.unlink()

    x_all = np.concatenate(all_x, axis=0).astype(np.float32)
    y_all = np.concatenate(all_y, axis=0).astype(np.int64)
    subj_all = np.concatenate(all_subj, axis=0).astype(np.int64)
    sess_all = np.concatenate(all_sess, axis=0).astype(np.int64)
    run_all = np.concatenate(all_run, axis=0).astype(np.int64)
    art_all = np.concatenate(all_art, axis=0).astype(np.int64)
    erd, slope = compute_dsp_biomarkers(x_all, target_channels, prep["target_sfreq"])

    np.savez_compressed(
        out_path,
        X=x_all,
        y_lr=y_all,
        subject_id=subj_all,
        session_id=sess_all,
        run_id=run_all,
        artifact_flag=art_all,
        erd_c3_c4=erd,
        slope_1f=slope,
        channels=np.array(target_channels),
        sfreq=np.array([prep["target_sfreq"]], dtype=np.float32),
    )
    meta = {
        "dataset": "BNCI2014_001",
        "subjects": int(len(np.unique(subj_all))),
        "sessions_per_subject": 2,
        "total_lr_trials": int(len(x_all)),
        "artifact_flagged": int(np.sum(art_all != 0)),
        "failed_files": failed,
        "size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
    }
    (out_dir / "bnci2014_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[BNCI2014_001] Saved {out_path} ({meta['size_mb']} MB, {meta['total_lr_trials']} L/R trials)")
    return out_path


def extract_lee2019_mat(
    mat_path: Path,
    target_channels: List[str],
    cfg_prep: Dict,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mat = loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
    target_sfreq = float(cfg_prep["target_sfreq"])
    win_start = int(round(cfg_prep["window_start_sec"] * target_sfreq))
    win_len = int(cfg_prep["window_samples"])

    trials: List[np.ndarray] = []
    labels: List[int] = []
    phases: List[int] = []

    for phase_idx, key in enumerate(["EEG_MI_train", "EEG_MI_test"]):
        if key not in mat:
            continue
        block = mat[key]
        chan_names = [str(c).strip() for c in np.atleast_1d(block.chan)]
        ch_indices = match_channel_indices(chan_names, target_channels)
        x_raw = np.asarray(block.x, dtype=np.float32)[:, ch_indices].T
        orig_sfreq = float(block.fs)
        x_filt = apply_bandpass(
            x_raw,
            orig_sfreq,
            cfg_prep["bandpass_low"],
            cfg_prep["bandpass_high"],
            cfg_prep["butter_order"],
        )
        if cfg_prep["apply_car"]:
            x_filt = apply_common_average_reference(x_filt)
        x_res = resample_signal(x_filt, orig_sfreq, target_sfreq)
        x_norm = robust_zscore_run(x_res, cfg_prep["robust_clip_sigma"])
        t_vec = np.atleast_1d(block.t)
        y_vec = np.atleast_1d(block.y_dec)
        ratio = target_sfreq / orig_sfreq
        for k in range(len(t_vec)):
            cls = int(y_vec[k])
            if cls not in (1, 2):
                continue
            onset = int(round(float(t_vec[k]) * ratio)) + win_start
            end = onset + win_len
            if onset < 0 or end > x_norm.shape[1]:
                continue
            trials.append(x_norm[:, onset:end])
            labels.append(1 if cls == 1 else 0)
            phases.append(phase_idx)

    if not trials:
        empty = np.zeros((0, len(target_channels), win_len), dtype=np.float32)
        return empty, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    return (
        np.stack(trials, axis=0),
        np.array(labels, dtype=np.int64),
        np.array(phases, dtype=np.int64),
    )


def prepare_lee2019(cfg: Dict, out_dir: Path, max_subjects: int = 18) -> Path:
    out_path = out_dir / "lee2019_processed.npz"
    if out_path.exists():
        print(f"Found cached {out_path}")
        return out_path
    prep = cfg["preprocessing"]
    target_channels = cfg["channels_22"]
    subjects = list(prep["lee2019_subjects"])[:max_subjects]
    all_x: List[np.ndarray] = []
    all_y: List[np.ndarray] = []
    all_subj: List[np.ndarray] = []
    all_sess: List[np.ndarray] = []
    all_phase: List[np.ndarray] = []
    failed: List[str] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for subj in subjects:
            for sess in (1, 2):
                fname = f"sess{sess:02d}_subj{subj:02d}_EEG_MI.mat"
                url = f"{LEE_S3_BASE}/session{sess}/s{subj}/{fname}"
                tmp_mat = tmp_dir / fname
                try:
                    download_file(url, tmp_mat, timeout=240)
                    x, y, phase = extract_lee2019_mat(tmp_mat, target_channels, prep)
                    if len(x) > 0:
                        all_x.append(x)
                        all_y.append(y)
                        all_subj.append(np.full(len(x), subj, dtype=np.int64))
                        all_sess.append(np.full(len(x), sess - 1, dtype=np.int64))
                        all_phase.append(phase)
                    print(f"[Lee2019_MI] {fname}: +{len(x)} L/R trials")
                except Exception as exc:
                    failed.append(f"{fname}: {exc}")
                    print(f"[Lee2019_MI] FAILED {fname}: {exc}")
                finally:
                    if tmp_mat.exists():
                        tmp_mat.unlink()

    if not all_x:
        raise RuntimeError(f"Lee2019_MI download produced zero usable files. Failures: {failed[:5]}")

    x_all = np.concatenate(all_x, axis=0).astype(np.float32)
    y_all = np.concatenate(all_y, axis=0).astype(np.int64)
    subj_all = np.concatenate(all_subj, axis=0).astype(np.int64)
    sess_all = np.concatenate(all_sess, axis=0).astype(np.int64)
    phase_all = np.concatenate(all_phase, axis=0).astype(np.int64)
    erd, slope = compute_dsp_biomarkers(x_all, target_channels, prep["target_sfreq"])

    np.savez_compressed(
        out_path,
        X=x_all,
        y_lr=y_all,
        subject_id=subj_all,
        session_id=sess_all,
        phase_id=phase_all,
        erd_c3_c4=erd,
        slope_1f=slope,
        channels=np.array(target_channels),
        sfreq=np.array([prep["target_sfreq"]], dtype=np.float32),
    )
    meta = {
        "dataset": "Lee2019_MI_OpenBMI",
        "subjects": int(len(np.unique(subj_all))),
        "sessions_per_subject": 2,
        "total_lr_trials": int(len(x_all)),
        "failed_files": failed,
        "size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
        "label_note": "Lee2019 y_dec 1=right, 2=left; remapped to 0=left, 1=right",
    }
    (out_dir / "lee2019_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[Lee2019_MI] Saved {out_path} ({meta['size_mb']} MB, {meta['total_lr_trials']} L/R trials)")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/experiment_config.json")
    parser.add_argument("--dataset", type=str, choices=["eegmmidb", "bnci2014", "lee2019", "all"], default="all")
    parser.add_argument("--out-dir", type=str, default="data/processed")
    parser.add_argument("--max-eegmmidb", type=int, default=0)
    parser.add_argument("--max-lee", type=int, default=18)
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MNE_DONTWRITE_HOME"] = "true"

    if args.dataset in ("eegmmidb", "all"):
        prepare_eegmmidb(cfg, out_dir, max_subjects=args.max_eegmmidb)
    if args.dataset in ("bnci2014", "all"):
        prepare_bnci2014(cfg, out_dir)
    if args.dataset in ("lee2019", "all"):
        prepare_lee2019(cfg, out_dir, max_subjects=args.max_lee)


if __name__ == "__main__":
    main()
