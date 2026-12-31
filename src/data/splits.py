from typing import Dict, List
import numpy as np
from sklearn.model_selection import GroupKFold


def build_subject_folds(subject_ids: np.ndarray, n_folds: int = 5, seed: int = 20261229) -> List[Dict[str, np.ndarray]]:
    unique_subjects = np.unique(subject_ids)
    rng = np.random.default_rng(seed)
    shuffled_subjects = unique_subjects.copy()
    rng.shuffle(shuffled_subjects)
    remap = {int(s): idx for idx, s in enumerate(shuffled_subjects)}
    groups = np.array([remap[int(s)] for s in subject_ids], dtype=np.int64)
    dummy_x = np.zeros((len(subject_ids), 1), dtype=np.float32)
    dummy_y = np.zeros(len(subject_ids), dtype=np.int64)
    splitter = GroupKFold(n_splits=n_folds)
    folds: List[Dict[str, np.ndarray]] = []
    for fold_idx, (train_idx, test_idx) in enumerate(splitter.split(dummy_x, dummy_y, groups)):
        train_subjs = np.unique(subject_ids[train_idx])
        test_subjs = np.unique(subject_ids[test_idx])
        overlap = np.intersect1d(train_subjs, test_subjs)
        if len(overlap) > 0:
            raise AssertionError(f"Subject leakage detected in fold {fold_idx}: {overlap}")
        folds.append({
            "fold": np.array([fold_idx], dtype=np.int64),
            "train_idx": train_idx.astype(np.int64),
            "test_idx": test_idx.astype(np.int64),
            "train_subjects": train_subjs.astype(np.int64),
            "test_subjects": test_subjs.astype(np.int64),
        })
    return folds


def verify_no_subject_leakage(train_subjects: np.ndarray, test_subjects: np.ndarray) -> None:
    overlap = set(np.unique(train_subjects).tolist()) & set(np.unique(test_subjects).tolist())
    if overlap:
        raise ValueError(f"Subject leakage detected: {sorted(overlap)}")


def verify_no_session_leakage(train_sessions: np.ndarray, test_sessions: np.ndarray) -> None:
    overlap = set(np.unique(train_sessions).tolist()) & set(np.unique(test_sessions).tolist())
    if overlap:
        raise ValueError(f"Session leakage detected: {sorted(overlap)}")
