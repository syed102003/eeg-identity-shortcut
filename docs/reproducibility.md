# Reproducibility Guide

## Environment Setup

```bash
git clone https://github.com/syed102003/eeg-identity-shortcut.git
cd eeg-identity-shortcut
python -m venv .venv
.venv\Scripts\activate
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r requirements.txt
```

On Google Colab T4 or CUDA machines, install the default CUDA build of PyTorch instead of the CPU wheel.

## Verification Tests

```bash
python -m unittest discover -s tests -v
```

## Dataset Acquisition & Streaming Preprocessing

All scripts download directly from official open mirrors, immediately extract the harmonized 22-channel, 160 Hz, 3.0 s (`480`-sample) epochs into `data/processed/*.npz`, and delete raw EDF/MAT files to stay within modest disk budgets.

```bash
python -u -m src.data.download_and_prepare --dataset bnci2014
python -u -m src.data.download_and_prepare --dataset eegmmidb
python -u -m src.data.download_and_prepare --dataset lee2019 --max-lee 18
```

## Running the Experimental Matrix

Scripts checkpoint after every finished run and safely resume if interrupted.

```bash
python -u -m experiments.run_main_experiments --stage all --folds 0 1 2 --seeds 20261229 20261230 --epochs 30 --tag noea
python -u -m experiments.run_main_experiments --stage ssl_main --folds 0 1 2 --seeds 20261229 20261230 --epochs 30 --use-ea --tag ea
python -u -m experiments.analyze_results
python -u -m experiments.generate_figures
```

## Hardware Notes

Developed and executed on an AMD Ryzen 5 4500U CPU (~15 GB RAM, 8.4 GB free disk, CPU-only PyTorch 2.16.0). The identical codebase runs unmodified with CUDA acceleration on Google Colab T4 for larger 5-fold × 3-seed or full 54-subject `Lee2019-MI` sweeps.
