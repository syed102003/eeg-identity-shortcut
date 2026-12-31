# Experimental Protocol and Finalized Dataset Selection

## 1. Research Question

**Title:** Shortcut Dynamics and the Invariance–Information Trade-Off: Erasing vs. Quarantining Subject Identity in Self-Supervised EEG Representation Learning

**Central question:** When label-free self-supervised learning (SSL) encodes subject-specific biometric information in EEG representations, is it better to **adversarially erase** that information from a single latent space or **quarantine** it into an orthogonal auxiliary subspace while preserving task-relevant neural information?

## 2. Testable Hypotheses

- **H1 (Shortcut Dynamics):** Across standard SSL objectives (`MAE` and `InfoNCE-Cross`), generalizable unseen-subject task-matched biometric verification AUC rises earlier and faster than cross-subject motor-imagery task balanced accuracy during pretraining.
- **H2 (Erase vs. Quarantine Trade-Off):** On the adversarial strength (`lambda_adv`) Pareto frontier, GRL-only erasure (`SSL-Erase`) degrades within-subject task accuracy and lateralized `C3-C4` mu/beta ERD biomarker predictability at high `lambda_adv` (consistent with Zhao et al., ICML 2019). Explicitly quarantining identity into an orthogonal auxiliary subspace (`SSL-Quarantine`: `z_inv` orthogonal to `z_id`) shifts the Pareto frontier favorably compared to erasure alone.
- **H3 (Cross-Day and Cross-Dataset Transfer):** Representations trained on `PhysioNet EEGMMIDB` transfer to unseen-lab, different-reference, two-day motor-imagery recordings (`BNCI2014-001` and, when downloaded, `Lee2019-MI` subset), and comparisons are reported both **without** and **with** unsupervised per-session Euclidean Alignment (EA) to isolate genuine SSL invariance from covariance whitening.

## 3. Finalized Dataset Decision

1. **Primary Pretraining & Cross-Subject Evaluation — `PhysioNet EEGMMIDB` (ODC-By v1.0):**
   - 109 subjects recorded at 160 Hz, 64 channels (10–10 system), right-earlobe reference, raw unfiltered.
   - Excluded corrupted/anomalous subjects (6): `S038, S088, S089, S092, S100, S104`, yielding **103 clean subjects**.
   - Unlabeled SSL pretraining runs (training subjects per fold ONLY): `R04, R06, R08, R10, R12, R14` (all 6 motor-imagery runs, avoiding motor-execution EMG contamination).
   - Labeled downstream task evaluation (Left vs. Right fist MI): `R04, R08, R12` only (~45 trials/subject).
   - 5-fold subject-disjoint `GroupKFold` splits.
2. **Cross-Lab, Cross-Reference, Two-Day Target #1 — `BNCI2014-001` / BCI IV 2a (CC BY-ND 4.0):**
   - 9 subjects, 2 separate days (`T` and `E`), 250 Hz, hardware 0.5–100 Hz bandpass + 50 Hz notch, left-mastoid reference.
   - Restricted strictly to **Left hand vs. Right hand MI** (matching `EEGMMIDB` label semantics; Feet and Tongue excluded).
   - Evaluates both **zero-shot cross-dataset transfer** (`EEGMMIDB` linear probe -> `BNCI2014-001` Day 2) and **within-dataset different-day transfer** (Day 1 -> Day 2).
3. **Optional High-Power Two-Day Target #2 — `Lee2019-MI` / OpenBMI (CC0 1.0):**
   - Fixed streaming subset (`subj01..subj18`, 2 separate days, 62 ch, 1,000 Hz) via GigaDB Wasabi S3 mirror, deleting each ~609 MB `.mat` immediately after preprocessing to respect local disk limits. If remote throughput or file layout blocks streaming, status is logged explicitly without substituting fabricated results.

## 4. Harmonized Preprocessing

- Shared 22 10–20 channels: `Fz, FC3, FC1, FCz, FC2, FC4, C5, C3, C1, Cz, C2, C4, C6, CP3, CP1, CPz, CP2, CP4, P1, Pz, P2, POz`.
- Zero-phase 4th-order Butterworth bandpass: `0.5–45.0 Hz` (below both US 60 Hz and EU 50 Hz power-line frequencies).
- Common Average Reference (CAR) on the 22 shared channels.
- Polyphase anti-aliased resampling to `160 Hz`.
- Window: `[+0.5 s, +3.5 s]` post-task-onset (`480` samples, excluding early cue-ERP transient).
- Per-run robust z-scoring (median / IQR, clipped at `+-8 sigma`), zero global statistics leakage across subjects or sessions.
- Separate `+- Euclidean Alignment (EA)` unsupervised per-run / per-session covariance whitening condition.

## 5. Leakage-Proof Identity & Preservation Metrics

- **Seen-subject memorization:** Closed-set linear probe fit on pretraining subjects `{R04, R08}`, evaluated on held-out run `R12`.
- **Unseen-subject biometric verification (primary identity metric):** Task-class-matched, run/day-disjoint cosine pair verification ROC-AUC and Equal Error Rate (EER) on completely held-out unseen subjects.
- **Unseen-subject retrieval:** Rank-1 cross-run (`R04+R08 -> R12`) and cross-day (`Day 1 -> Day 2`) nearest-centroid identification.
- **Nonlinear identity leakage:** 2-layer MLP metric-learning verification probe trained on pretraining subjects and evaluated on unseen test subjects.
- **Information preservation:** Within-subject held-out-run task accuracy (`Acc_within`), DSP ridge `R^2` predicting lateralized `C3-C4` mu/beta log-power asymmetry vs. broadband `1/f` aperiodic slope, quarantine subspace leakage (`z_id` task probe and `[z_inv, z_id]` concat probe), effective rank, linear CKA, and cross-subject RBF MMD.
