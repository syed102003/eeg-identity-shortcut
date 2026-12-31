# Shortcut Dynamics and the Invariance-Information Trade-Off: Erasing vs. Quarantining Subject Identity in Self-Supervised EEG Representation Learning

Independent computational neuroscience and representation-learning study by **Syed Abdul Manan** (Department of Artificial Intelligence and Machine Learning, New Horizon College of Engineering, Bengaluru, India; `syedabdulmannan103@gmail.com`).

## 1. Research Motivation and Problem Statement

Self-supervised learning (SSL) on multi-subject EEG frequently learns subject identity as a dominant low-frequency shortcut because inter-individual skull geometry, electrode impedance, and aperiodic `1/f` spectral slope produce far higher variance than subtle within-trial sensorimotor event-related desynchronization (ERD). Two competing remedies dominate recent discussions: **erasing** subject identity from a shared representation (adversarial gradient reversal or within-subject contrasting) versus **quarantining** identity into a dedicated auxiliary subspace (`z_id`) kept orthogonal to an invariant task subspace (`z_inv`).

This study provides a controlled, leakage-proof, 82-run empirical benchmark comparing standard SSL, identity erasure, and dual-subspace identity quarantining across epoch dynamics, unseen-subject biometric leakage, spectral biomarker retention, Euclidean Alignment (EA), and cross-lab transfer.

## 2. Research Questions

1. **Shortcut dynamics:** How rapidly do task-relevant ERD signals (`R^2_ERD`) and biometric `1/f` shortcuts (`R^2_1/f`) emerge or collapse across SSL pretraining epochs relative to random initialization?
2. **Erasing vs. quarantining (`H2`):** Across adversarial gradient-reversal strengths `lambda_adv in {0.0, 0.05, 0.25, 0.75, 1.5}`, does dual-subspace quarantining achieve a superior invariance-information Pareto frontier over single-subspace erasure on unseen subjects?
3. **Evaluation sufficiency:** Do linear cosine verification metrics miss hidden nonlinear biometric leakage detectable by a lightweight MLP triplet verification probe?
4. **Preprocessing and architectural drivers (`H3`):** How do unsupervised per-session Euclidean Alignment (EA), spatial channel dropout, and explicit 2D log-STFT spectral encoding alter the shortcut?

## 3. Methodology and Models

- **Encoder (`SpectralTemporalEncoder`, 206,592 parameters):** Compact dual-branch network combining a 1D strided temporal convolution stem with a 2D log-STFT spectrogram CNN branch, spatial channel dropout, and layer-normalized projection to 192 hidden dimensions (`z_inv` = 96 dimensions for single-subspace modes, split into 96/48 `z_inv`/`z_id` dimensions for `quarantine`).
- **Five SSL objectives:**
  - `mae`: Masked 6-band spectral reconstruction (MSE).
  - `infonce_cross`: Contrastive InfoNCE with cross-subject negatives.
  - `infonce_within`: Contrastive InfoNCE with strictly within-subject negatives.
  - `erase`: Shared-encoder GRL identity erasure paired with VICReg regularization.
  - `quarantine`: Shared-encoder dual-subspace split (`z_inv` with GRL + VICReg, `z_id` with supervised seen-subject classification, linear cross-covariance orthogonality penalty).
- **Supervised and classical baselines:** `FBCSP+LDA`, `Riemannian+LR`, `EEGNet`, and `ShallowConvNet` trained on identical subject-disjoint splits.
- **Leakage-proof evaluation suite:**
  - Task: cross-subject balanced accuracy (frozen linear & MLP probes), macro-F1, AUROC, ECE, within-subject held-out-run decoding, zero-shot and Day 1 -> Day 2 BNCI2014-001 transfer.
  - Identity: seen-subject held-out-run linear probe, unseen task-matched cosine verification AUC / EER, Rank-1 retrieval, and nonlinear MLP triplet verification AUC.
  - Geometry & physiology: effective rank, cross-subject RBF MMD, run-4 vs. run-12 linear CKA, variance partitioning, and ridge `R^2` probes for contralateral `C3/C4` ERD and aperiodic `1/f` slope.
- **Run matrix (seed `20261229`, 82/82 runs completed):**
  - 12 `no-EA` + 12 `+EA` baseline runs (4 methods x 3 folds).
  - 15 `no-EA` + 15 `+EA` main SSL runs (5 modes x 3 folds, 16 epochs, dynamics logged at epochs `{0, 4, 8, 12, 16}`).
  - 28 `no-EA` Pareto and component ablation runs (14 configs x Folds 0-1, 16 epochs).

## 4. Datasets

| Dataset | Role | Subjects / Trials | License | Local Cache |
| --- | --- | --- | --- | --- |
| PhysioNet EEGMMIDB | Pretraining & cross-subject CV | 103 clean / 4,620 L/R MI | ODC-By v1.0 | gitignored (345.81 MB) |
| BNCI2014-001 (2a) | External cross-lab & Day 1->2 | 9 subjects x 2 days / 2,592 L/R MI | CC BY-ND 4.0 | gitignored (96.82 MB) |
| Lee2019_MI (OpenBMI) | Excluded locally (bandwidth) | Documented for Colab retrieval | GigaScience | Not downloaded |

See [data/README.md](data/README.md) for full provenance, the single missing EEGMMIDB run (`S058R08.edf`), and acquisition instructions.

## 5. Key Findings (Including Negative Results)

### Supervised and Classical Baselines (Folds 0-2, Mean +/- SD)

| Method | no-EA Bal. Acc. | +EA Bal. Acc. |
| --- | ---: | ---: |
| FBCSP+LDA | 0.599 +/- 0.020 | 0.639 +/- 0.038 |
| Riemannian+LR | 0.588 +/- 0.032 | 0.622 +/- 0.043 |
| EEGNet | 0.682 +/- 0.016 | 0.628 +/- 0.012 |
| ShallowConvNet | 0.662 +/- 0.016 | 0.615 +/- 0.026 |

### Main SSL Comparison (Folds 0-2, Mean, Epoch 16 vs. Random Init)

At Epoch 0 (random initialization, `no-EA`), representations start at `CS = 0.593`, `R^2_ERD = 0.285`, `vAUC = 0.793`, and `eff_rank = 57.32`. Every 16-epoch SSL mode **loses** cross-subject task accuracy and `R^2_ERD` relative to random initialization.

| Mode (`no-EA`) | CS Acc | Within | seenID | vAUC | MLP vAUC | Eff. Rank | R^2_ERD | R^2_1/f | BNCI D1->D2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mae` | 0.517 | 0.515 | 0.290 | 0.808 | 0.833 | 5.39 | 0.100 | 0.925 | 0.560 |
| `infonce_cross` | 0.508 | 0.505 | 0.240 | 0.711 | 0.831 | 38.55 | 0.052 | 0.873 | 0.545 |
| `infonce_within` | 0.497 | 0.499 | 0.057 | 0.522 | 0.547 | 24.26 | -0.021 | 0.581 | 0.505 |
| `erase` | 0.529 | 0.543 | 0.364 | 0.823 | 0.846 | 23.58 | 0.107 | 0.927 | 0.601 |
| `quarantine` | 0.510 | 0.514 | 0.513 | 0.866 | 0.880 | 59.80 | 0.110 | 0.904 | 0.595 |

| Mode (`+EA`) | CS Acc | Within | seenID | vAUC | MLP vAUC | Eff. Rank | R^2_ERD | R^2_1/f | BNCI D1->D2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mae` | 0.513 | 0.503 | 0.196 | 0.722 | 0.818 | 7.08 | 0.086 | 0.741 | 0.554 |
| `infonce_cross` | 0.490 | 0.490 | 0.172 | 0.695 | 0.798 | 35.83 | 0.096 | 0.763 | 0.557 |
| `infonce_within` | 0.509 | 0.499 | 0.085 | 0.558 | 0.559 | 22.15 | 0.052 | 0.500 | 0.538 |
| `erase` | 0.542 | 0.531 | 0.245 | 0.726 | 0.815 | 22.90 | 0.117 | 0.771 | 0.588 |
| `quarantine` | 0.520 | 0.533 | 0.394 | 0.721 | 0.824 | 55.63 | 0.176 | 0.782 | 0.572 |

### Principal Negative and Mechanistic Findings

- **Negative transfer in spectral SSL:** `mae` collapses effective rank from `57.32` to `5.39` dominated by aperiodic `1/f` slope (`R^2_1/f = 0.925`).
- **H2 falsified (naive quarantining and closed-set GRL fail on unseen subjects):** Across `lambda_adv in {0.0, 0.05, 0.25, 0.75, 1.5}` (Folds 0-1, `no-EA`), `SSL-Erase` stays flat at unseen `vAUC = 0.805-0.813` while halving effective rank (`27.38 -> 13.15`); `SSL-Quarantine` worsens (`vAUC = 0.848 -> 0.867`; rank `59.35 -> 36.15`). Placing supervised subject-ID loss on `z_id` behind a shared encoder leaks biometrics into `z_inv` (`0.866` vs. `0.874`).
- **Hidden nonlinear biometric leakage:** Cosine verification substantially underestimates subject identity in `InfoNCE-Cross` (`0.711` cosine vs. `0.831` MLP, `+0.120`) and `+EA` modes (`+0.09` to `+0.10` gap).
- **2D log-STFT branch amplifies the shortcut:** Ablating the spectral CNN branch from `mae` (`mae_no_spectral`, Folds 0-1) cuts `vAUC` (`0.788 -> 0.745`), MLP `vAUC` (`0.818 -> 0.767`), `R^2_1/f` (`0.922 -> 0.829`), and **raises** cross-subject task accuracy (`0.516 -> 0.542`).
- **Finite-fold statistical power:** With `n = 3` folds, the two-sided Wilcoxon signed-rank test has a mathematical minimum `p = 2/2^3 = 0.25`. Standardized paired effect sizes (`d_z`) are reported transparently without overclaiming significance.

## 6. Figures

![Shortcut dynamics across SSL pretraining epochs](figures/fig1_shortcut_dynamics.png)

![Invariance-information Pareto frontier across adversarial strengths](figures/fig3_pareto_frontier.png)

- **Generated figures (300 DPI, under `figures/`):**
  - [`figures/fig1_shortcut_dynamics.png`](figures/fig1_shortcut_dynamics.png): Epoch trajectories (`{0, 4, 8, 12, 16}`) of task accuracy, verification AUC, `R^2_ERD`, `R^2_1/f`, and effective rank.
  - [`figures/fig2_main_comparison.png`](figures/fig2_main_comparison.png): Main cross-subject, within-subject, identity, and spectral comparison across `no-EA` and `+EA`.
  - [`figures/fig3_pareto_frontier.png`](figures/fig3_pareto_frontier.png): Invariance-information Pareto sweep across `lambda_adv`.
  - [`figures/fig4_subspace_and_geometry.png`](figures/fig4_subspace_and_geometry.png): Quarantine subspace audit, cosine vs. MLP leakage gap, and effective rank.
  - [`figures/fig5_cross_dataset_ea.png`](figures/fig5_cross_dataset_ea.png): Zero-shot and Day 1 -> Day 2 BNCI2014-001 transfer.
  - [`figures/fig6_ablations.png`](figures/fig6_ablations.png): Spatial-dropout and spectral-branch ablation results.

## 7. Repository Structure

```text
eeg-identity-shortcut/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── configs/
│   └── experiment_config.json
├── data/
│   ├── README.md
│   └── processed/
│       ├── bnci2014_meta.json
│       └── eegmmidb_meta.json
├── src/
│   ├── data/
│   │   ├── download_and_prepare.py
│   │   ├── preprocessing.py
│   │   └── splits.py
│   ├── models/
│   │   ├── baselines.py
│   │   └── encoder.py
│   ├── training/
│   │   └── trainer.py
│   ├── evaluation/
│   │   ├── classical.py
│   │   └── metrics.py
│   └── utils/
│       └── env_log.py
├── experiments/
│   ├── run_main_experiments.py
│   ├── analyze_results.py
│   └── generate_figures.py
├── results/
│   ├── environment.json
│   ├── raw/
│   │   ├── baselines_ea.csv
│   │   ├── baselines_noea.csv
│   │   ├── ssl_dynamics_ea.csv
│   │   ├── ssl_dynamics_noea.csv
│   │   ├── ssl_main_ea.csv
│   │   ├── ssl_main_noea.csv
│   │   └── ssl_pareto_ablations_noea.csv
│   └── processed/
│       ├── analysis_status.json
│       ├── paired_tests_ea.csv
│       ├── paired_tests_noea.csv
│       ├── summary_ablations_noea.csv
│       ├── summary_baselines_ea.csv
│       ├── summary_baselines_noea.csv
│       ├── summary_dynamics_ea.csv
│       ├── summary_dynamics_noea.csv
│       ├── summary_ssl_main_ea.csv
│       └── summary_ssl_main_noea.csv
├── figures/
│   ├── fig1_shortcut_dynamics.png
│   ├── fig2_main_comparison.png
│   ├── fig3_pareto_frontier.png
│   ├── fig4_subspace_and_geometry.png
│   ├── fig5_cross_dataset_ea.png
│   └── fig6_ablations.png
├── notebooks/
│   ├── colab_t4_runner.md
│   └── run_colab_t4.ipynb
├── tests/
│   └── test_pipeline.py
└── docs/
    ├── architecture_and_math.md
    ├── progress_log.md
    ├── protocol.md
    ├── references.md
    └── reproducibility.md
```

## 8. Installation and Reproduction

Create and activate a virtual environment, then install dependencies (install the CPU PyTorch wheel on CPU-only machines, or the matching CUDA build on GPU machines):

```text
python -m venv .venv
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r requirements.txt
python -u -m unittest tests.test_pipeline
```

Download and preprocess the two retained datasets explicitly (avoiding `--dataset all`, which defaults to also pulling `lee2019`):

```text
python -u -m src.data.download_and_prepare --dataset bnci2014
python -u -m src.data.download_and_prepare --dataset eegmmidb
```

Run the exact 82-run benchmark protocol (`--epochs 16`, `--sup-epochs 10`, `--seeds 20261229`; note that CLI defaults are `--epochs 20` and `--sup-epochs 15`):

```text
python -u -m experiments.run_main_experiments --stage baselines --folds 0 1 2 --seeds 20261229 --sup-epochs 10 --tag noea
python -u -m experiments.run_main_experiments --stage baselines --folds 0 1 2 --seeds 20261229 --sup-epochs 10 --use-ea --tag ea
python -u -m experiments.run_main_experiments --stage ssl_main --folds 0 1 2 --seeds 20261229 --epochs 16 --tag noea
python -u -m experiments.run_main_experiments --stage ssl_main --folds 0 1 2 --seeds 20261229 --epochs 16 --use-ea --tag ea
python -u -m experiments.run_main_experiments --stage pareto_ablations --folds 0 1 --seeds 20261229 --epochs 16 --tag noea
python -u -m experiments.analyze_results
python -u -m experiments.generate_figures
```

All runners support safe resume by reading completed keys from CSVs in [`results/raw/`](results/raw/), with aggregated summaries and paired Wilcoxon tests saved in [`results/processed/`](results/processed/). Additional documentation: [protocol](docs/protocol.md), [architecture and math](docs/architecture_and_math.md), [reproducibility guide](docs/reproducibility.md), [progress log](docs/progress_log.md), and [Colab T4 runner](notebooks/colab_t4_runner.md). Note that [`notebooks/run_colab_t4.ipynb`](notebooks/run_colab_t4.ipynb) has been statically validated (`nbformat 4`, AST-clean) but was **not** executed on a live T4 GPU in this release.

## 9. Hardware and Environment

All 82 benchmark and ablation runs completed on CPU (`AMD64 Family 23 Model 96`, Python `3.11.9`, PyTorch `2.16.0+cpu`, 6 threads, Windows 10, ~15 GB RAM, `5.26 GB` free disk). Exact package versions are recorded in `results/environment.json`.

## 10. Limitations

- Single random seed (`20261229`), 3 folds for main comparisons (`p >= 0.25` Wilcoxon floor), and 2 folds for ablations.
- CPU compute budget restricted training to 16 epochs and a 206,592-parameter encoder with frozen linear/MLP probes (no end-to-end fine-tuning or comparison to 10M+ EEG foundation models).
- BNCI2014-001 contains only 9 subjects; Lee2019_MI was excluded locally due to `1.74 MB/s` download bandwidth.
- One transient run (`S058R08.edf`) was missing from EEGMMIDB (617/618 runs succeeded).

## 11. References and Acknowledgements

Full verified references are listed in [docs/references.md](docs/references.md). Dataset access is gratefully acknowledged to PhysioNet (EEGMMIDB, ODC-By v1.0) and TU Graz / BCI Competition IV (BNCI2014-001, CC BY-ND 4.0). Source code is released under the MIT License ([LICENSE](LICENSE)).
