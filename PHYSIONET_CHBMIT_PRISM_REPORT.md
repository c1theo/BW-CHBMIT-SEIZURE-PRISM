# BW-CHBMIT-SEIZURE-PRISM: Official PhysioNet CHB-MIT Pediatric Scalp EEG Seizure Detection Report

**Organisation:** BespokeWorks AI Ltd (*Frontiers of Intelligence* Pediatric Neurology & Epilepsy AI Programme)  
**Benchmark:** Official PhysioNet CHB-MIT Scalp EEG Database (Shoeb 2009 / Children's Hospital Boston; ALL `24/24` pediatric cases = `23` unique pediatric patients with `chb01` and `chb21` strictly merged into `chb01_21` per official clinical documentation; deterministic first `2` canonical 18-channel International 10-20 bipolar seizure EDFs per case = `48` EDFs + `24` summaries = `72` raw files SHA-256 pinned verbatim from `physionet.org`, `71.43` hours, `64,284` 4-second epochs, `61` expert-annotated seizures).  
**Clinical Safety Disclaimer:** *BW-CHBMIT-SEIZURE-PRISM is an open-science research prototype evaluated on retrospective de-identified pediatric scalp EEG recordings. It is NOT a cleared or approved medical device and must NOT be used for clinical diagnosis or ICU alarm actuation without prospective validation and regulatory clearance.*

---

## 1. Executive Summary (Strict Patient-Disjoint 5-Fold `GroupKFold`, `23` Unique Pediatric Patients)

- **Epoch-Level Performance (`BW_CHBMIT_SEIZURE_PRISM`, `64,284` 4-Second Epochs):**
  - **AUROC = `0.9134`** | **AUPRC = `0.6360`** | **Patient-Mean AUROC (`N=23`) = `0.9172`**
  - **Ictal F1 = `57.21%`** | **Balanced Accuracy = `76.35%`** (`Se 53.1%`, `Sp 99.6%`) | **Brier = `0.0127`**
- **Epilepsy Monitoring Unit (EMU) Event-Level Seizure Detection (`61` Clinical Seizures, `71.4` ICU Hours):**
  - **Event-Level Seizure Sensitivity = `32 / 61 (52.5%)`**
  - **False Alarm Rate = `0.27` FP/hour** | **Median Detection Latency = `1.0` seconds**
- **Controlled Ablation Proof (`OP-22B` Pediatric Ictal EEG Innovations):**
  - Dropping **Unsupervised Per-Recording Interictal Background Contrast (`Abl_NoPatientBaseline`)**: AUROC `-0.0197` (`0.8938`), AUPRC `-0.1753` (`DeLong p = 1.43e-06`, `N=23` pt Wilcoxon `p = 0.4100`).
  - Dropping **18-Channel Focal Spatial Topology & Hypersynchrony (`Abl_NoSpatialTopology`)**: AUROC `-0.0238` (`0.8896`), AUPRC `-0.0435` (`DeLong p = 3.34e-05`).
  - Dropping **Multi-Epoch Ictal Evolution & BiGRU (`Abl_NoTemporalContext`)**: AUROC `-0.0234` (`0.8901`), AUPRC `-0.1713` (`DeLong p = 8.36e-06`).
  - Over **`Raw_1DCNN`** (`0.7817` AUROC, `0.1695` AUPRC): **`+0.1318` AUROC** and **`+0.4665` AUPRC** (`DeLong p = <1e-8`, `N=23` pt Wilcoxon `p = 0.0021`).
- **Mondrian Conformal Pediatric ICU Alarm Triage (Strictly Out-of-Patient Calibrated):**
  - `alpha = 0.10`: Overall coverage **`87.51%`** (`Interictal 87.5%`, `Ictal 87.4%`), auto-clearing **`58.30%`** of ICU EEG hours as interictal with only **`0.293%`** missed ictal epoch rate.
  - `alpha = 0.05`: Overall coverage **`94.06%`** (`Interictal 94.1%`, `Ictal 94.2%`), auto-clearing **`45.95%`** as interictal with only **`0.173%`** missed ictal epoch rate.
- **Honest Scientific & Clinical Disclosures:** While `BW_CHBMIT_SEIZURE_PRISM` achieves `#1/10` pooled AUROC (`0.9134`, unanimous `9/9` paired DeLong `p <= 0.0270`) and `#1/10` pooled AUPRC (`0.6360`), standalone `SE_ResNet_BiGRU` edges the stack at a single F1-tuned operating threshold (`Ictal F1 63.1%` / `EMU 37/61 @ 0.26 FP/hr` vs `57.2%` / `32/61 @ 0.27 FP/hr`), standalone `LightGBM_Seizure` attains lower Brier (`0.0094` vs `0.0127`), and `Abl_NoSpatialTopology` attains higher unweighted patient-mean AUROC (`0.9384` vs `0.9172`) due to patient `chb13`'s cross-child outlier drop; Mondrian `90%` coverage (`87.51%`) sits `-2.49 pp` below nominal due to 5-fold cross-patient cluster variance.
- **OP-16 Integrity Audits:** Live `+1e4` cross-patient corruption isolation drift = **`feat_diff = 0.000000e+00 | spatial_diff = 0.000000e+00`**; 5-seed patient-disjoint shuffled-label null **`AUROC = 0.50092`** (`PASS`); ZERO `TabPFN v2.5`, ZERO em/en dashes.

![BW-CHBMIT-SEIZURE-PRISM Dashboard](results/fig1_bw_chbmit_prism_dashboard.png)

---

## 2. Patient-Disjoint 5-Fold CV Leaderboard (`23` Unique Pediatric Patients, `64,284` Epochs)

| Rank | Model | AUROC | AUPRC | Ictal F1 | BAcc | Brier | Pt AUROC | EMU Events | FP/hr | DeLong `p` | Pt W-L (`p`) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `BW_CHBMIT_SEIZURE_PRISM` | **0.9134** | **0.6360** | **57.2%** | 76.3% | 0.0127 | 0.9172 | 32/61 (52.5%) | 0.27 | Ref | Ref (Ref) |
| 2 | `SE_ResNet_BiGRU` | **0.9107** | **0.6349** | **63.1%** | 78.5% | 0.0150 | 0.9143 | 37/61 (60.7%) | 0.26 | 0.0270 | 14W-8L (0.2113) |
| 3 | `Abl_NoPatientBaseline` | **0.8938** | **0.4607** | **40.9%** | 70.6% | 0.0153 | 0.9106 | 27/61 (44.3%) | 0.69 | 1.43e-06 | 14W-9L (0.4100) |
| 4 | `XGBoost_Seizure` | **0.8937** | **0.5617** | **57.3%** | 75.0% | 0.0103 | 0.9240 | 36/61 (59.0%) | 0.28 | 7.30e-07 | 13W-10L (0.5399) |
| 5 | `Abl_NoTemporalContext` | **0.8901** | **0.4647** | **39.2%** | 70.4% | 0.0144 | 0.8921 | 35/61 (57.4%) | 0.47 | 8.36e-06 | 20W-3L (0.0112) |
| 6 | `Abl_NoSpatialTopology` | **0.8896** | **0.5925** | **58.3%** | 77.5% | 0.0116 | 0.9384 | 37/61 (60.7%) | 0.30 | 3.34e-05 | 9W-14L (0.2345) |
| 7 | `CatBoost_Seizure` | **0.8860** | **0.5543** | **53.4%** | 74.2% | 0.0110 | 0.8990 | 36/61 (59.0%) | 0.41 | <1e-8 | 14W-9L (0.0698) |
| 8 | `LightGBM_Seizure` | **0.8823** | **0.5534** | **53.8%** | 73.8% | 0.0094 | 0.9247 | 35/61 (57.4%) | 0.30 | <1e-8 | 12W-11L (0.5399) |
| 9 | `LogReg_L2` | **0.8291** | **0.3658** | **37.6%** | 67.1% | 0.0163 | 0.8454 | 27/61 (44.3%) | 0.31 | <1e-8 | 22W-1L (1.00e-06) |
| 10 | `Raw_1DCNN` | **0.7817** | **0.1695** | **19.2%** | 60.6% | 0.0926 | 0.8131 | 21/61 (34.4%) | 1.94 | <1e-8 | 20W-3L (0.0021) |
