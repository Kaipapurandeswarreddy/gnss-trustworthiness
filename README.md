# Data-Driven GNSS Trustworthiness Modeling

**STAR-PNT Internship** — Positioning, Navigation, and Timing (PNT) Lab, **IIT Tirupati Navavishkar I-Hub Foundation (IITTNiF)**  
**Project Title:** *Data driven GNSS Trustworthiness Modelling with environment context and explainability*  
**Duration:** 08 Dec 2025 – 08 Feb 2026  
**Certificate No.:** `IITTNIF/29/05/26/0161` ([View Certificate](./certificate.jpeg))

---

## Overview

A data-driven prototype pipeline for assessing satellite-level GNSS signal reliability from raw smartphone measurements using the **Google Smartphone Decimeter Challenge (GSDC 2023)** dataset.

## Files

- `finalgnss.ipynb` — Complete Kaggle notebook with executed outputs and visualizations
- `finalgnss.py` — Clean Python script export of the notebook cells
- `certificate.jpeg` — IITTNiF STAR-PNT Internship Certificate of Completion

## Pipeline

1. **Raw Log Parsing & State Validation** — Parses `Raw` records from Android `gnss_log.txt` files and retains only tracked observations with valid `STATE_CODE_LOCK` and `STATE_TOW_DECODED` flags.
2. **Time-Series Feature Extraction (`tsfresh`)** — Extracts per-satellite (`Svid`) stability, change, autocorrelation, and entropy features (`EfficientFCParameters`) over `Cn0DbHz`, `BasebandCn0DbHz`, `SnrInDb`, `AgcDb`, `MultipathIndicator`, and `PseudorangeRateMetersPerSecond`.
3. **Feature Pruning** — Drops zero-variance features and removes redundant highly correlated features (`|r| > 0.95`), selecting stability/entropy/autocorrelation descriptors.
4. **Trust Score Formulation** — Scales features with `RobustScaler`, computes the L2 instability norm `||X||_2`, and maps to a bounded score `trust = 1 / (1 + ||X||_2)` (min-max normalized to `[0, 1]`).
5. **Temporal Modeling (PyTorch GRU)** — Trains a single-layer GRU (`hidden_dim=64`, `SEQ_LEN=5`, 20 epochs, Adam `lr=1e-3`, MSE loss) to predict future satellite trust scores, clamped to `[0, 1]`.
6. **Semantic Labels & Early Warning** — Assigns per-satellite labels (`HIGH_TRUST` → `UNTRUSTED`) and flags warnings when `predicted_trust < 0.30` or `drop > 0.15`.

## Notes & Future Improvements

- This repository preserves the internship research prototype notebook as completed during the STAR-PNT program.
- For production or benchmark evaluation, next steps include adding a strict **session/phone-grouped train/validation/test split**, fitting `StandardScaler` on training folds only, grouping GRU sequences by `(session, phone, Svid)` rather than `Svid` alone, and validating predicted trust weights inside downstream WLS/EKF positioning.
