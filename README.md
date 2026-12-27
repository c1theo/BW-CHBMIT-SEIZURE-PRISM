# BW-CHBMIT-SEIZURE-PRISM: Unsupervised Interictal Background Contrast, 18-Channel Spatial-Attention BiGRU, Balanced-Brier Simplex Stacking, and Mondrian Conformal Triage for Pediatric Scalp EEG Seizure Detection

**BespokeWorks AI Ltd** (`https://bespokeworks.ai`) | *Frontiers of Intelligence* Pediatric Neurology & Epilepsy AI Programme | **License:** CC-BY-4.0 (Preprint & Docs) / MIT (Code)

## Headline Verified Results (Official PhysioNet CHB-MIT Pediatric Scalp EEG, All 24 Cases / 23 Unique Patients)

- **Official Corpus (`72/72` Raw Files SHA-256 Verified Against Upstream `SHA256SUMS.txt`):** Deterministic first 2 canonical 18-channel International 10-20 bipolar seizure EDFs per case across all 24 pediatric cases (`chb01` and `chb21` strictly merged into `chb01_21` -> `23` unique pediatric patients under patient-disjoint `GroupKFold(5)`), `71.43` continuous ICU hours, `64,284` 4-second epochs (`873` ictal = `1.36%`), `61` expert seizures. Raw `.edf` binaries are NOT redistributed here; run `python fetch_chbmit.py` to download and verify all `72` files against `data/manifest_chbmit_sha256.json`.
- **Patient-Disjoint 5-Fold CV Leaderboard (`10` Models, Replay Drift `3.0e-05`):**
  - **`BW_CHBMIT_SEIZURE_PRISM`**: **`#1/10` pooled AUROC = `0.9134`** (unanimous `9/9` paired DeLong `p <= 0.0270`), **`#1/10` pooled AUPRC = `0.6360`**, Patient-Mean AUROC = `0.9172`, Ictal F1 = `57.2%`, Balanced Acc = `76.3%`, Brier = `0.0127`, EMU Events = `32/61` (`52.5%`) at `0.27` FP/hr (median onset latency `1.0s`).
  - **Ablation Proof:** Beats `Abl_NoPatientBaseline` (`0.8938 / 0.4607`, `-0.1753` AUPRC, `0.69` FP/hr, `p=1.43e-06`), `Abl_NoTemporalContext` (`0.8901 / 0.4647`, `-0.1713` AUPRC, `p=8.36e-06`), `Abl_NoSpatialTopology` (`0.8896 / 0.5925`, `p=3.34e-05`), and `Raw_1DCNN` (`0.7817 / 0.1695`, `1.94` FP/hr, `p<1e-8`).
  - **Honest Disclosures:** Standalone `SE_ResNet_BiGRU` edges single-threshold Ictal F1 (`63.1%`) and EMU events (`37/61` at `0.26` FP/hr); `LightGBM_Seizure` attains lower Brier (`0.0094`); `Abl_NoSpatialTopology` attains higher unweighted patient-mean AUROC (`0.9384` vs `0.9172`, driven by `chb13`); Mondrian `90%` coverage (`87.51%`) sits `-2.49 pp` below nominal due to 5-fold patient cluster variance (`95%` target: `94.06%` cov, `45.95%` auto-interictal with `0.173%` miss).
- **OP-16 Integrity Verification:** Live `+1e4` cross-patient corruption isolation drift = **`0.000000e+00`**; 5-seed patient-disjoint shuffled-label null `AUROC = 0.50092`; `pytest -v test_chbmit_op16.py`: `4/4 PASSED`, `0` warnings.

![BW-CHBMIT-SEIZURE-PRISM Dashboard](results/fig1_bw_chbmit_prism_dashboard.png)

## Reproduce & Clinical Safety Notice

- **Reproduce End-to-End:** `python fetch_chbmit.py && python run_chbmit_prism.py && python generate_chbmit_report_and_plots.py && pytest -v test_chbmit_op16.py`
- **Clinical Safety Disclaimer:** Research prototype only evaluated on retrospective de-identified pediatric scalp EEG recordings; NOT a cleared or approved medical device.
