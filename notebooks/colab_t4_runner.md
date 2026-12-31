# Google Colab T4 Scaling Guide

To extend the CPU-executed benchmark to the full 5-fold × 3-seed suite or a larger `Lee2019-MI` cohort on a free Google Colab T4 GPU:

1. Select `Runtime -> Change runtime type -> T4 GPU`.
2. Clone the repository and install `mne`, `pyriemann`, and `requests`.
3. Run `download_and_prepare` to cache `data/processed/*.npz` onto Google Drive.
4. Execute `run_main_experiments --stage all --folds 0 1 2 3 4 --seeds 20261229 20261230 20261231 --epochs 60 --tag noea` and repeat with `--use-ea --tag ea`.
5. Run `experiments.analyze_results` and `experiments.generate_figures` to update processed summaries and figures.
