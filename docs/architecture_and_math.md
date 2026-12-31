# Architecture and Mathematical Formulation

## 1. Shared Spectral-Temporal Encoder

Every self-supervised condition operates on the **exact same compact backbone** `f_theta` (206,592 trainable parameters) so representation differences reflect **learning objectives and identity-control mechanisms**, not model capacity.

Given a preprocessed EEG window `X` in `R^{C x T}` (`C = 22` shared 10–20 channels, `T = 480` samples, 3.0 s at 160 Hz, CAR, `0.5–45 Hz` zero-phase Butterworth, per-run robust z-scored):

1. **Temporal branch:** Three 1D convolutional stages across the 22 channels (`Conv1d(22->48, k=15, s=4)`, `Conv1d(48->64, k=7, s=2)`, dilated `Conv1d(64->64, k=5, d=2)`) with `GroupNorm`, `GELU`, and `AdaptiveAvgPool1d(8)`, summarized by mean and standard deviation across time (`128` features).
2. **Spectral branch:** Differentiable Hann-window log-magnitude STFT (`n_fft=64`, `hop=16`, bins `1..19` spanning `2.5–47.5 Hz`) fed through two 2D convolutional stages (`Conv2d(22->32, 3x3)`, `MaxPool(2)`, `Conv2d(32->64, 3x3)`, `AdaptiveAvgPool2d(2,4)` -> `512` features).
3. **Fusion projection:** Concatenated features (`640` dims, or `128` dims in the temporal-only ablation) projected to `h` in `R^{192}` via `Linear -> LayerNorm -> GELU -> Dropout(0.2)`.

## 2. Subspace Heads

- **Invariant / primary head:** `z_inv = g_inv(h)` in `R^{96}`.
- **Quarantined identity head (`SSL-Quarantine` only):** `z_id = g_id(h)` in `R^{48}`, accompanied by an auxiliary linear subject-ID classifier `q_id(z_id)` over the `N_train` pretraining subjects.
- **Adversarial discriminator (`SSL-Erase` and `SSL-Quarantine`):** A 2-layer MLP `d_adv(R_lambda(z_inv))` predicting training subject ID through a Gradient Reversal Layer `R_lambda` whose backward gradient is multiplied by `-lambda(e)`, following a smooth logistic ramp:
  `lambda(e) = lambda_max * (2 / (1 + exp(-5 * e / (E - 1))) - 1)`.
- **Masked 6-band spectral decoder:** Reconstructs a pooled log-STFT target `S_target` in `R^{22 x 6 x 8}` (6 canonical frequency bands across 8 temporal bins per channel) from `z_inv` (`MAE`, `Erase`) or `[z_inv, z_id]` (`Quarantine`) under 40% random time-patch masking (`patch_size = 40` samples = 250 ms).

## 3. Experimental Objectives

1. **`SSL-MAE`:** `L = MSE(recon(x_masked), S_target(x))`.
2. **`SSL-InfoNCE-Cross`:** Symmetric InfoNCE (`tau = 0.2`) across two augmented views with all batch samples as negatives.
3. **`SSL-InfoNCE-Within`:** Symmetric InfoNCE restricted to same-subject negative pairs (whenever >=2 samples from a subject appear in the batch).
4. **`SSL-Erase`:** `L = MSE + lambda_var * L_var(z_inv) + lambda_cov * L_cov(z_inv) + CE(d_adv(R_lambda(z_inv)), s)`.
5. **`SSL-Quarantine`:** `L = MSE([z_inv, z_id]) + lambda_var * L_var(z_inv) + lambda_cov * L_cov(z_inv) + CE(d_adv(R_lambda(z_inv)), s) + lambda_id * CE(q_id(z_id), s) + lambda_orth * L_orth(z_inv, z_id)`.

Here `L_var` is the VICReg hinge variance term preventing dimensional collapse (`mean(relu(1 - std(z_j)))`), `L_cov` penalizes squared off-diagonal covariance inside `z_inv`, and `L_orth` penalizes the mean squared normalized cross-covariance matrix between `z_inv` and `z_id`.

## 4. Representation & Audit Metrics

- **Unseen task-matched biometric verification (AUC & EER):** Cosine similarity over centered, L2-normalized embeddings from unseen subjects across *disjoint runs or days*, with positive and negative pairs strictly matched by task class.
- **Seen-subject memorization:** Closed-set logistic probe fit on pretraining subjects `{R04, R08}`, evaluated on held-out run `R12`.
- **Nonlinear identity leakage:** Triplet-margin 2-layer MLP projection trained only on pretraining subjects (run-disjoint pairs) and evaluated via task-matched verification AUC/EER on unseen test subjects.
- **DSP biomarker preservation:** 5-fold cross-validated ridge `R^2` predicting `log P_{8-30}(C3) - log P_{8-30}(C4)` (task-relevant mu/beta lateralization) and mean broadband `2-40 Hz` `1/f` slope (aperiodic nuisance proxy).
- **Geometry & shift:** Effective rank (`exp(H(s / sum(s)))`), linear CKA across runs, balanced partial variance partition (`R^2_subj`, `R^2_task`), cross-subject median-heuristic RBF MMD, and ECE.
