# Dataset Provenance and Acquisition

Raw EDF/GDF recordings and large processed NumPy archives (`data/processed/*.npz`) are intentionally excluded from Git tracking via `.gitignore`. This directory records exact dataset sources, licenses, harmonization choices, and retrieval commands.

## 1. PhysioNet EEGMMIDB (Primary Pretraining and Cross-Subject Benchmark)

- **Citation:** G. Schalk et al., "BCI2000: A general-purpose brain-computer interface (BCI) system," *IEEE Trans. Biomed. Eng.*, 2004.
- **Official source:** https://physionet.org/content/eegmmidb/1.0.0/
- **License:** Open Data Commons Attribution License v1.0 (ODC-By v1.0).
- **Local archive (gitignored):** `data/processed/eegmmidb_processed.npz` (345.81 MB, `X=(9255, 22, 480) float32`, zero NaNs).
- **Inclusion and exclusions:** 103 clean subjects (standard exclusion of subjects `[38, 88, 89, 92, 100, 104]`); 4,620 left/right motor-imagery trials (2,329 Left / 2,291 Right).
- **Known missing run:** `S058R08.edf` encountered a transient temporary-file download error (`Errno 2`); 617 of 618 runs succeeded. Recorded verbatim in `data/processed/eegmmidb_meta.json`.
- **Physiological sanity check:** Mean contralateral-minus-ipsilateral sensorimotor ERD separates Left vs. Right motor imagery (`t = +16.53`, `p < 1e-58`).

## 2. BNCI2014-001 / BCI Competition IV 2a (External Cross-Lab and Cross-Day Transfer)

- **Citation:** M. Tangermann et al., "Review of the BCI Competition IV," *Front. Neurosci.*, 2012.
- **Official mirror used:** https://lampx.tugraz.at/~bci/database/001-2014/ (TU Graz official mirror; 18/18 GDF files downloaded).
- **License:** Creative Commons Attribution-NoDerivatives 4.0 International (CC BY-ND 4.0).
- **Local archive (gitignored):** `data/processed/bnci2014_processed.npz` (96.82 MB, `X=(2592, 22, 480) float32`, zero NaNs).
- **Structure:** 9 subjects, 2 separate recording days per subject, 2,592 left/right motor-imagery trials (1,296 Left / 1,296 Right), 246 amplitude/artifact-flagged trials.
- **Physiological sanity check:** Left vs. Right sensorimotor ERD separation (`t = +3.16`, `p = 0.0016`).

## 3. Lee2019_MI / OpenBMI (Excluded Locally; Colab Retrieval Supported)

- **Citation:** M.-H. Lee et al., "EEG dataset and OpenBMI toolbox for three BCI paradigms," *GigaScience*, 2019, `doi:10.5524/100542`.
- **Status:** Excluded from local execution due to measured `1.74 MB/s` Wasabi S3 throughput (~2.3 hours for 12 subjects x 2 sessions = 14.6 GB) and local disk constraints (`5.26 GB` free at environment snapshot).
- **Retrieval support:** Exact HTTP 200 URL pattern (`/session{sess}/s{subj}/{fname}`) is preserved in `src/data/download_and_prepare.py` and documented in `notebooks/colab_t4_runner.md`.

## Harmonization Protocol

Both retained datasets are harmonized to 22 common 10-20 channels, resampled to 160 Hz, zero-phase 4th-order Butterworth bandpass-filtered (0.5-45.0 Hz), common-average referenced (CAR), epoched to `[+0.5, +3.5] s` post-onset motor-imagery windows (480 samples), robustly z-scored (8-sigma clipping), and optionally aligned via per-session unsupervised Euclidean Alignment (EA). Exact parameters live in `configs/experiment_config.json`.

## Rebuilding Processed Archives

```text
python -u -m src.data.download_and_prepare
```

Verify metadata outputs in `data/processed/eegmmidb_meta.json` and `data/processed/bnci2014_meta.json`.
