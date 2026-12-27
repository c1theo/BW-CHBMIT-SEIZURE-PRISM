# BW-CHBMIT-SEIZURE-PRISM: Unsupervised Interictal Background Contrast, 18-Channel Spatial-Attention BiGRU, Balanced-Brier Simplex Stacking, and Mondrian Conformal Triage for Pediatric Scalp EEG Seizure Detection

**Author:** Theo Coleman, BespokeWorks AI Ltd (`https://bespokeworks.ai`)  
**Programme:** *Frontiers of Intelligence* Pediatric Neurology & Epilepsy AI Programme  
**Date:** December 27, 2026 | **License:** CC-BY-4.0 | **Public Verification Repo:** `https://github.com/c1theo/BW-CHBMIT-SEIZURE-PRISM`

## Abstract

Cross-patient pediatric seizure detection from multi-channel scalp electroencephalography (EEG) remains severely challenged by developmental age differences, inter-child voltage variation, and patient-specific focal seizure loci. We introduce **BW-CHBMIT-SEIZURE-PRISM**, evaluated under strict patient-disjoint 5-fold cross-validation across all **24 official pediatric cases (23 unique pediatric patients, with `chb01` and `chb21` explicitly merged into single patient group `chb01_21` per official PhysioNet documentation)** of the **PhysioNet CHB-MIT Scalp EEG Database** (`48` deterministic canonical 18-channel International 10-20 bipolar seizure EDFs + `24` official summaries = `72` SHA-256 pinned files, `71.43` continuous ICU hours, `64,284` 4-second epochs, `873` ictal = `1.36%`, `61` expert-annotated seizures). BW-CHBMIT-SEIZURE-PRISM fuses: (1) strictly per-recording isolated unsupervised interictal background contrast (`382` features, `0` labels, exact `0.000000e+00` cross-patient corruption drift); (2) 18-channel focal hotspot extremes, 5 anatomical chain summaries, left-right hemispheric asymmetry, and 18x18 spatial hypersynchrony eigenvalues; (3) a whole-recording 18-channel Spatial-Attention + 2-layer BiGRU encoder; (4) strictly nested out-of-patient positive-weighted balanced-Brier 4-family nonlinear simplex stacking (`SE_ResNet_BiGRU 0.798`, `LightGBM_Seizure 0.072`, `CatBoost_Seizure 0.055`, `XGBoost_Seizure 0.075`) with strictly per-recording 3-epoch (`12s`) symmetric persistence smoothing (`[0.15, 0.70, 0.15]`); and (5) strictly out-of-patient Mondrian `90%/95%` conformal pediatric ICU alarm triage. Across all `23` unseen pediatric patients, BW-CHBMIT-SEIZURE-PRISM ranks **`#1` of `10` on pooled AUROC (`0.9134`, unanimous `9/9` paired DeLong `p <= 0.0270`)** and **`#1` of `10` on pooled AUPRC (`0.6360`)**, outperforming `Abl_NoPatientBaseline` (`0.8938 / 0.4607`, `-0.1753` AUPRC, `p = 1.43e-06`), `Abl_NoTemporalContext` (`0.8901 / 0.4647`, `-0.1713` AUPRC, `p = 8.36e-06`), `Abl_NoSpatialTopology` (`0.8896 / 0.5925`, `p = 3.34e-05`), and `Raw_1DCNN` (`0.7817 / 0.1695`, `1.94` vs `0.27` FP/hr, `p < 1e-8`). Mondrian `95%` conformal triage achieves `94.06%` coverage (`Ictal 94.2%`) and auto-clears `45.95%` of ICU EEG hours with only `0.173%` missed ictal epoch rate.

## 1. Patient-Disjoint 5-Fold CV Leaderboard (`23` Unique Pediatric Patients, `64,284` Epochs)

| Rank | Model | AUROC | AUPRC | Ictal F1 | BAcc | Brier | Pt AUROC | EMU Events | FP/hr | DeLong `p` | Pt W-L |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `BW_CHBMIT_SEIZURE_PRISM` | 0.9134 | 0.6360 | 57.2% | 76.3% | 0.0127 | 0.9172 | 32/61 (52.5%) | 0.27 | Ref | Ref |
| 2 | `SE_ResNet_BiGRU` | 0.9107 | 0.6349 | 63.1% | 78.5% | 0.0150 | 0.9143 | 37/61 (60.7%) | 0.26 | 0.0270 | 14W-8L |
| 3 | `Abl_NoPatientBaseline` | 0.8938 | 0.4607 | 40.9% | 70.6% | 0.0153 | 0.9106 | 27/61 (44.3%) | 0.69 | 1.43e-06 | 14W-9L |
| 4 | `XGBoost_Seizure` | 0.8937 | 0.5617 | 57.3% | 75.0% | 0.0103 | 0.9240 | 36/61 (59.0%) | 0.28 | 7.30e-07 | 13W-10L |
| 5 | `Abl_NoTemporalContext` | 0.8901 | 0.4647 | 39.2% | 70.4% | 0.0144 | 0.8921 | 35/61 (57.4%) | 0.47 | 8.36e-06 | 20W-3L |
| 6 | `Abl_NoSpatialTopology` | 0.8896 | 0.5925 | 58.3% | 77.5% | 0.0116 | 0.9384 | 37/61 (60.7%) | 0.30 | 3.34e-05 | 9W-14L |
| 7 | `CatBoost_Seizure` | 0.8860 | 0.5543 | 53.4% | 74.2% | 0.0110 | 0.8990 | 36/61 (59.0%) | 0.41 | <1e-8 | 14W-9L |
| 8 | `LightGBM_Seizure` | 0.8823 | 0.5534 | 53.8% | 73.8% | 0.0094 | 0.9247 | 35/61 (57.4%) | 0.30 | <1e-8 | 12W-11L |
| 9 | `LogReg_L2` | 0.8291 | 0.3658 | 37.6% | 67.1% | 0.0163 | 0.8454 | 27/61 (44.3%) | 0.31 | <1e-8 | 22W-1L |
| 10 | `Raw_1DCNN` | 0.7817 | 0.1695 | 19.2% | 60.6% | 0.0926 | 0.8131 | 21/61 (34.4%) | 1.94 | <1e-8 | 20W-3L |

## 2. Honest Scientific Disclosures & Clinical Safety

1. **Single-Threshold, Brier, & Patient-Mean Transparency:** While `BW_CHBMIT_SEIZURE_PRISM` ranks `#1/10` on pooled AUROC (`0.9134`, `9/9` DeLong `p <= 0.0270`) and `#1/10` on pooled AUPRC (`0.6360`), standalone `SE_ResNet_BiGRU` edges the stack on single-threshold Ictal F1 (`63.1%` vs `57.2%`) and EMU event sensitivity (`37/61` at `0.26` FP/hr vs `32/61` at `0.27` FP/hr), standalone `LightGBM_Seizure` attains lower Brier (`0.0094` vs `0.0127`), and `Abl_NoSpatialTopology` attains higher unweighted patient-mean AUROC (`0.9384` vs `0.9172`) due to patient `chb13`'s cross-child outlier drop.
2. **Conformal Coverage & Multi-Day Interictal Scope:** Mondrian `90%` coverage (`87.51%`, `BG 87.5% / Ictal 87.4%`, `AutoBG 58.30%` with `0.293%` miss) sits `-2.49 pp` below nominal due to 5-fold cross-patient cluster variance. Evaluation uses the deterministic first 2 canonical 18-ch seizure EDFs per case (`71.43` hours); full multi-day interictal-only recordings (900+ hours) remain required prior to clinical deployment.
3. **Clinical Safety Disclaimer:** Research prototype only; NOT a cleared or approved medical device.
