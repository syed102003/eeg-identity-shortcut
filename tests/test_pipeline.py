import unittest
import numpy as np
import torch
from src.data.preprocessing import (
    apply_bandpass,
    apply_common_average_reference,
    apply_euclidean_alignment,
    compute_dsp_biomarkers,
    match_channel_indices,
    resample_signal,
    robust_zscore_run,
)
from src.data.splits import build_subject_folds, verify_no_session_leakage, verify_no_subject_leakage
from src.evaluation.metrics import (
    effective_rank,
    linear_cka,
    rbf_mmd,
    unseen_rank1_retrieval,
    unseen_task_matched_verification,
    variance_partition_subj_task,
)
from src.models.baselines import EEGNet, ShallowConvNet
from src.models.encoder import (
    DualSubspaceSSLModel,
    cross_subspace_orthogonality_loss,
    masked_time_patch,
    vicreg_var_cov_loss,
)

CHANNELS_22 = [
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4",
    "P1", "Pz", "P2", "POz",
]


class TestPipeline(unittest.TestCase):
    def test_channel_matching_normalizes_dots_and_case(self) -> None:
        raw_ch = [c + ".." for c in reversed(CHANNELS_22)]
        idx = match_channel_indices(raw_ch, CHANNELS_22)
        self.assertEqual(len(idx), 22)
        self.assertEqual(idx[0], 21)

    def test_preprocessing_shapes_and_car(self) -> None:
        rng = np.random.default_rng(0)
        sig = rng.standard_normal((22, 1000)).astype(np.float32) + 5.0
        filt = apply_bandpass(sig, 250.0, 0.5, 45.0)
        car = apply_common_average_reference(filt)
        self.assertAlmostEqual(float(np.abs(car.mean(axis=0)).max()), 0.0, places=4)
        res = resample_signal(car, 250.0, 160.0)
        self.assertEqual(res.shape, (22, 640))
        norm = robust_zscore_run(res, clip_sigma=8.0)
        self.assertLessEqual(float(np.abs(norm).max()), 8.0)

    def test_euclidean_alignment_identity_cov(self) -> None:
        rng = np.random.default_rng(42)
        mix = rng.standard_normal((22, 22))
        trials = np.einsum("ij,njt->nit", mix, rng.standard_normal((30, 22, 480))).astype(np.float32)
        aligned = apply_euclidean_alignment(trials)
        cov = np.mean([t @ t.T / (t.shape[1] - 1) for t in aligned], axis=0)
        self.assertTrue(np.allclose(cov, np.eye(22), atol=1e-2))

    def test_dsp_biomarkers_detect_lateralization(self) -> None:
        t = np.arange(480) / 160.0
        trials = np.zeros((10, 22, 480), dtype=np.float32)
        trials[:, 7, :] = 3.0 * np.sin(2 * np.pi * 10.0 * t)
        trials[:, 11, :] = 0.5 * np.sin(2 * np.pi * 10.0 * t)
        erd, slope = compute_dsp_biomarkers(trials, CHANNELS_22, 160.0)
        self.assertTrue(np.all(erd > 1.0))
        self.assertTrue(np.all(np.isfinite(slope)))

    def test_splits_zero_subject_leakage(self) -> None:
        subjs = np.repeat(np.arange(1, 51), 10)
        folds = build_subject_folds(subjs, n_folds=5, seed=123)
        self.assertEqual(len(folds), 5)
        for f in folds:
            verify_no_subject_leakage(f["train_subjects"], f["test_subjects"])
        with self.assertRaises(ValueError):
            verify_no_session_leakage(np.array([0, 1]), np.array([1, 2]))

    def test_unseen_verification_separates_identity(self) -> None:
        rng = np.random.default_rng(7)
        subjs = np.repeat(np.arange(10), 12)
        runs = np.tile(np.repeat([4, 8, 12], 4), 10)
        tasks = np.tile([0, 1], 60)
        centers = rng.standard_normal((10, 16)) * 3.0
        z = centers[subjs] + 0.3 * rng.standard_normal((120, 16))
        res = unseen_task_matched_verification(z, subjs, runs, tasks, max_pairs=800, seed=7)
        self.assertGreater(res["verif_auc"], 0.95)
        self.assertLess(res["verif_eer"], 0.1)
        g_mask = runs == 4
        q_mask = runs == 12
        r1 = unseen_rank1_retrieval(z[g_mask], subjs[g_mask], z[q_mask], subjs[q_mask])
        self.assertGreater(r1["rank1"], 0.9)

    def test_geometry_and_variance_metrics(self) -> None:
        rng = np.random.default_rng(99)
        x = rng.standard_normal((80, 12))
        self.assertAlmostEqual(linear_cka(x, x), 1.0, places=5)
        self.assertGreater(effective_rank(x), 8.0)
        self.assertAlmostEqual(rbf_mmd(x, x), 0.0, places=5)
        subjs = np.repeat(np.arange(4), 20)
        tasks = np.tile([0, 1], 40)
        vp = variance_partition_subj_task(x, subjs, tasks)
        self.assertGreaterEqual(vp["r2_joint"], vp["r2_subj_total"])

    def test_models_forward_and_losses(self) -> None:
        x = torch.randn(8, 22, 480)
        sb = torch.randint(0, 10, (8,))
        xm, mask = masked_time_patch(x, patch_size=40, mask_ratio=0.4)
        self.assertEqual(xm.shape, x.shape)
        self.assertTrue(mask.any())
        for mode in ("mae", "erase", "quarantine"):
            model = DualSubspaceSSLModel(mode=mode, n_train_subjects=10)
            out = model.forward_mae(xm)
            target = model.compute_pooled_spec_target(x)
            self.assertEqual(out["recon"].shape, target.shape)
            v_l, c_l = vicreg_var_cov_loss(out["z_inv"])
            self.assertTrue(torch.isfinite(v_l) and torch.isfinite(c_l))
            if mode == "quarantine":
                o_l = cross_subspace_orthogonality_loss(out["z_inv"], out["z_id"])
                self.assertTrue(torch.isfinite(o_l))
                self.assertEqual(out["id_logits"].shape, (8, 10))
                self.assertEqual(out["adv_logits"].shape, (8, 10))
        eegnet = EEGNet(22, 480, 2)
        shallow = ShallowConvNet(22, 480, 2)
        self.assertEqual(eegnet(x).shape, (8, 2))
        self.assertEqual(shallow(x).shape, (8, 2))


if __name__ == "__main__":
    unittest.main()
