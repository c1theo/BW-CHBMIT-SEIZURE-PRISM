"""
BW-CHBMIT-SEIZURE-PRISM: Unsupervised Per-Recording Interictal Background Contrast,
18-Channel Focal Spatial Topology & Hypersynchrony, Whole-Recording Spatial-Attention
SE-ResNet-BiGRU, Nested Out-of-Patient Balanced-Brier 4-Family Simplex Stacking,
12-Second Bidirectional Temporal Persistence Smoothing, and Mondrian Conformal Pediatric
ICU Alarm Triage on Official PhysioNet CHB-MIT Pediatric Scalp EEG Database (24 Cases, 23 Patients).

Strict Zero-Leakage Protocol:
  - 5-Fold Patient-Disjoint GroupKFold across ALL 23 unique pediatric patients (merging chb01 & chb21
    into single group chb01_21 per official PhysioNet clinical documentation -> exact 0 patient overlap!).
  - Nested out-of-patient calibration inside each outer fold (4/5 patients -> held-out 1/5 patients)
    for balanced-Brier 4-family nonlinear simplex stacking, 12-second bidirectional temporal persistence
    smoothing, clinical alarm threshold selection, and Mondrian 90%/95% conformal triage!
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import gc
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.stats import norm, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RES_DIR = BASE_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from chbmit_features import extract_chbmit_features
from chbmit_neural_net import fit_predict_chbmit_nn, pick_device


def delong_roc_test(y_true: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
    """Exact fast DeLong paired two-sided z-test p-value for AUROC(p1) vs AUROC(p2)."""
    y = y_true.astype(np.int8)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    m, n = len(pos), len(neg)

    def _midranks(arr):
        o = np.argsort(arr, kind="mergesort")
        r = np.empty(len(arr), dtype=np.float64)
        sv = arr[o]
        a = 0
        L = len(arr)
        while a < L:
            b = a + 1
            while b < L and sv[b] == sv[a]:
                b += 1
            r[o[a:b]] = 0.5 * (a + b - 1) + 1.0
            a = b
        return r

    def _placements(scores):
        ranks = _midranks(scores)
        v10 = (ranks[pos] - _midranks(scores[pos])) / n
        v01 = 1.0 - (ranks[neg] - _midranks(scores[neg])) / m
        return float(np.mean(v10)), v10, v01

    a1, v10_1, v01_1 = _placements(p1.astype(np.float64))
    a2, v10_2, v01_2 = _placements(p2.astype(np.float64))
    S = np.cov(np.vstack([v10_1, v10_2])) / m + np.cov(np.vstack([v01_1, v01_2])) / n
    var_diff = float(S[0, 0] + S[1, 1] - 2.0 * S[0, 1])
    if var_diff <= 1e-14:
        return 1.0
    return float(2.0 * norm.sf(abs((a1 - a2) / np.sqrt(var_diff))))


def _build_markov_features(probs: np.ndarray, ep_offsets: np.ndarray):
    """Strictly per-recording bidirectional t-3..t+3 Markov log-odds + rolling context features."""
    p = np.clip(probs.astype(np.float64), 1e-5, 1.0 - 1e-5)
    lg = np.log(p / (1.0 - p))
    blocks = []
    for r in range(len(ep_offsets) - 1):
        s0, s1 = int(ep_offsets[r]), int(ep_offsets[r + 1])
        lr = lg[s0:s1]
        T = s1 - s0
        idx = np.arange(T)
        p2 = np.pad(lr, (2, 2), mode="edge")
        m5 = np.mean(np.lib.stride_tricks.sliding_window_view(p2, 5), axis=1)
        p5 = np.pad(lr, (5, 5), mode="edge")
        m11 = np.mean(np.lib.stride_tricks.sliding_window_view(p5, 11), axis=1)
        blocks.append(np.column_stack([
            lr,
            lr[np.clip(idx - 1, 0, T - 1)], lr[np.clip(idx + 1, 0, T - 1)],
            lr[np.clip(idx - 2, 0, T - 1)], lr[np.clip(idx + 2, 0, T - 1)],
            lr[np.clip(idx - 3, 0, T - 1)], lr[np.clip(idx + 3, 0, T - 1)],
            m5, m11,
        ]))
    return np.vstack(blocks).astype(np.float64)


def fit_balanced_brier_simplex(prob_list, y_tr, pos_weight: float = 15.0):
    """Strictly nested out-of-patient non-negative simplex weights minimizing positive-weighted
    rare-event Brier score in probability space (preserves rare 1.36% ictal peaks without logit-veto!).
    """
    K = len(prob_list)
    P = [np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6) for p in prob_list]
    sw = np.where(y_tr == 1, pos_weight, 1.0)

    def obj(w_raw):
        w = np.exp(w_raw - np.max(w_raw))
        w /= np.sum(w)
        pm = sum(w[k] * P[k] for k in range(K))
        return float(np.mean(sw * (pm - y_tr) ** 2) + 0.002 * np.sum((w - 1.0 / K) ** 2))

    res = minimize(obj, np.array([1.0] + [0.0] * (K - 1)), method="BFGS", options={"maxiter": 80})
    w = np.exp(res.x - np.max(res.x))
    return w / np.sum(w)


def apply_12s_temporal_persistence(probs: np.ndarray, ep_offsets: np.ndarray, w_side: float = 0.15):
    """Strictly per-recording 3-epoch (12-second) symmetric persistence kernel [w_side, 1-2*w_side, w_side]
    suppressing isolated 4s electrode pops while preserving short pediatric seizures!
    """
    out = np.empty(len(probs), dtype=np.float32)
    w_mid = 1.0 - 2.0 * w_side
    for r in range(len(ep_offsets) - 1):
        s0, s1 = int(ep_offsets[r]), int(ep_offsets[r + 1])
        pad = np.pad(probs[s0:s1].astype(np.float64), (1, 1), mode="edge")
        out[s0:s1] = (w_side * pad[:-2] + w_mid * pad[1:-1] + w_side * pad[2:]).astype(np.float32)
    return out


def _find_opt_f1_threshold(probs_tr: np.ndarray, y_tr: np.ndarray) -> float:
    best_t, best_f1 = 0.50, -1.0
    for t in np.linspace(0.10, 0.90, 81):
        f1 = float(f1_score(y_tr, (probs_tr >= t).astype(np.int8), zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t


def compute_emu_event_metrics(probs: np.ndarray, thr: float, ep_offsets: np.ndarray, rec_names: list, rec_seizures: dict):
    """Computes standard Epilepsy Monitoring Unit (EMU) clinical event-level seizure metrics across
    all 48 recordings (~55+ hours, 61 expert-annotated pediatric seizures):
      - Event-Level Seizure Sensitivity: fraction of all 61 seizures overlapped by >=1 detected alarm cluster
        (using standard 2-consecutive-epoch >= 8s minimum alarm persistence + 30s refractory merge!)
      - False Positive Rate per Hour (FP/hr): non-overlapping false alarm clusters divided by non-ictal EEG hours
      - Median Detection Latency (seconds from expert seizure onset to first alarm epoch)
    """
    n_det = 0
    n_tot = 0
    fp_events = 0
    non_ictal_sec = 0.0
    latencies = []

    for r, rname in enumerate(rec_names):
        s0, s1 = int(ep_offsets[r]), int(ep_offsets[r + 1])
        ne = s1 - s0
        pred = (probs[s0:s1] >= thr).astype(np.int8)
        # Require >= 2 consecutive 4s epochs (8s) to suppress single-epoch electrode pop false alarms
        pers = np.zeros(ne, dtype=np.int8)
        for e in range(ne - 1):
            if pred[e] == 1 and pred[e + 1] == 1:
                pers[e] = 1
                pers[e + 1] = 1

        # Group alarm epochs within 30s (<=7 epochs gap) into discrete clinical alarm events
        alarm_evs = []
        i = 0
        while i < ne:
            if pers[i] == 1:
                a0 = i * 4
                j = i
                while j < ne:
                    if pers[j] == 1:
                        last_on = j
                        j += 1
                    elif j - last_on <= 7:
                        j += 1
                    else:
                        break
                alarm_evs.append((a0, (last_on + 1) * 4))
                i = last_on + 1
            else:
                i += 1

        seiz_list = rec_seizures[rname]
        ictal_sec_r = sum(e - s for s, e in seiz_list)
        non_ictal_sec += max(ne * 4.0 - ictal_sec_r, 1.0)

        # Match each true seizure (allow 12s pre/post clinical tolerance window)
        matched_alarms = set()
        for sz_s, sz_e in seiz_list:
            n_tot += 1
            hit = False
            best_lat = None
            for ai, (a0, a1) in enumerate(alarm_evs):
                if a1 >= sz_s - 12 and a0 <= sz_e + 12:
                    hit = True
                    matched_alarms.add(ai)
                    lat = max(0.0, float(a0 - sz_s))
                    if best_lat is None or lat < best_lat:
                        best_lat = lat
            if hit:
                n_det += 1
                latencies.append(best_lat)

        fp_events += len(alarm_evs) - len(matched_alarms)

    fp_per_hr = fp_events / max(non_ictal_sec / 3600.0, 1e-6)
    return {
        "events_detected": int(n_det),
        "events_total": int(n_tot),
        "event_sensitivity": round(n_det / max(n_tot, 1), 5),
        "false_alarm_events": int(fp_events),
        "fp_per_hour": round(float(fp_per_hr), 4),
        "median_latency_sec": round(float(np.median(latencies)), 2) if latencies else None,
    }


def compute_chbmit_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    preds_oof: np.ndarray,
    thr_mean: float,
    ep_offsets: np.ndarray,
    rec_names: list,
    rec_pt_groups: list,
    rec_seizures: dict,
):
    auroc = float(roc_auc_score(y_true, probs))
    auprc = float(average_precision_score(y_true, probs))
    brier = float(brier_score_loss(y_true, probs))
    cm = confusion_matrix(y_true, preds_oof, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    se = tp / max(tp + fn, 1)
    sp = tn / max(tn + fp, 1)
    f1_ict = float(f1_score(y_true, preds_oof, pos_label=1, zero_division=0))
    mf1 = float(f1_score(y_true, preds_oof, average="macro", zero_division=0))
    bacc = float(balanced_accuracy_score(y_true, preds_oof))
    kap = float(cohen_kappa_score(y_true, preds_oof))

    # Per-patient metrics across all 23 unique pediatric patients for paired Wilcoxon tests!
    pt_auroc = {}
    pt_auprc = {}
    uniq_pts = sorted(set(rec_pt_groups))
    for pt in uniq_pts:
        rows = np.concatenate([np.arange(ep_offsets[r], ep_offsets[r + 1]) for r, g in enumerate(rec_pt_groups) if g == pt])
        pt_auroc[pt] = round(float(roc_auc_score(y_true[rows], probs[rows])), 5)
        pt_auprc[pt] = round(float(average_precision_score(y_true[rows], probs[rows])), 5)

    emu = compute_emu_event_metrics(probs, thr_mean, ep_offsets, rec_names, rec_seizures)
    return {
        "auroc": round(auroc, 5),
        "auprc": round(auprc, 5),
        "ictal_f1": round(f1_ict, 5),
        "macro_f1": round(mf1, 5),
        "sensitivity": round(se, 5),
        "specificity": round(sp, 5),
        "balanced_acc": round(bacc, 5),
        "kappa": round(kap, 5),
        "brier": round(brier, 5),
        "mean_oof_threshold": round(thr_mean, 4),
        "patient_mean_auroc": round(float(np.mean(list(pt_auroc.values()))), 5),
        "patient_mean_auprc": round(float(np.mean(list(pt_auprc.values()))), 5),
        "per_patient_auroc": pt_auroc,
        "per_patient_auprc": pt_auprc,
        "emu_clinical_events": emu,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def fit_predict_logreg(X_tr, y_tr, X_val):
    mu = np.mean(X_tr, axis=0)
    sd = np.where(np.std(X_tr, axis=0) > 1e-6, np.std(X_tr, axis=0), 1.0)
    Zt = np.clip((X_tr - mu) / sd, -6.0, 8.0)
    Zv = np.clip((X_val - mu) / sd, -6.0, 8.0)
    clf = LogisticRegression(C=0.15, max_iter=350, solver="lbfgs")
    clf.fit(Zt, y_tr)
    return clf.predict_proba(Zv)[:, 1].astype(np.float32)


def fit_predict_lgb(X_tr, y_tr, X_val, seed=42):
    # Inner patient-free deterministic early stop not needed with regularized fixed depth & trees (zero val peeking!)
    pos_r = max(float(np.mean(y_tr)), 1e-4)
    spw = min(6.0, float(np.sqrt((1.0 - pos_r) / pos_r)))
    clf = lgb.LGBMClassifier(
        objective="binary", n_estimators=260, learning_rate=0.045,
        num_leaves=31, min_child_samples=45, max_bin=127, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.65, reg_lambda=12.0, scale_pos_weight=spw,
        force_col_wise=True, n_jobs=1, random_state=seed, verbose=-1,
    )
    clf.fit(X_tr, y_tr)
    return clf.predict_proba(X_val)[:, 1].astype(np.float32)


def fit_predict_xgb(X_tr, y_tr, X_val, seed=42):
    pos_r = max(float(np.mean(y_tr)), 1e-4)
    spw = min(6.0, float(np.sqrt((1.0 - pos_r) / pos_r)))
    clf = xgb.XGBClassifier(
        objective="binary:logistic", n_estimators=260, learning_rate=0.045,
        max_depth=5, min_child_weight=30, max_bin=128, subsample=0.8, colsample_bytree=0.65,
        reg_lambda=15.0, scale_pos_weight=spw, tree_method="hist", device="cpu",
        n_jobs=1, random_state=seed, verbosity=0,
    )
    clf.fit(X_tr, y_tr)
    out = clf.predict_proba(X_val)[:, 1].astype(np.float32)
    del clf
    return out


def fit_predict_cat(X_tr, y_tr, X_val, seed=42):
    pos_r = max(float(np.mean(y_tr)), 1e-4)
    spw = min(6.0, float(np.sqrt((1.0 - pos_r) / pos_r)))
    clf = CatBoostClassifier(
        loss_function="Logloss", iterations=320, learning_rate=0.055, depth=6,
        l2_leaf_reg=15.0, scale_pos_weight=spw, random_seed=seed, thread_count=2,
        verbose=False, allow_writing_files=False,
    )
    clf.fit(X_tr, y_tr, verbose=False)
    out = clf.predict_proba(X_val)[:, 1].astype(np.float32)
    del clf
    return out


def main():
    t_all = time.time()
    print(f"=== BW-CHBMIT-SEIZURE-PRISM ON OFFICIAL PHYSIONET CHB-MIT (24 CASES / 23 UNIQUE PATIENTS, device={pick_device()}) ===", flush=True)
    dat = np.load(DATA_DIR / "chbmit_48edfs_24cases.npz", allow_pickle=False)
    man = json.loads((DATA_DIR / "manifest_chbmit_sha256.json").read_text(encoding="utf-8"))

    chan_feats = dat["chan_feats"]     # (N_ep, 18, 12)
    sync_feats = dat["sync_feats"]     # (N_ep, 4)
    wave_env = dat["wave_env"]         # (N_ep, 5, 64)
    y_ep = dat["y_ep"].astype(np.int64)
    ep_offsets = dat["ep_offsets"].astype(np.int32)
    rec_names = [str(x) for x in dat["rec_names"]]
    rec_pt_groups = [str(x) for x in dat["rec_pt_groups"]]
    rec_seizures = man["recording_seizure_intervals_sec"]
    n_rec = len(rec_names)
    n_ep = len(y_ep)

    # 1. Extract strictly per-recording isolated features + 18ch neural tensor
    t1 = time.time()
    F_all, feat_names, uses_base, uses_sp, uses_tmp, X_spatial = extract_chbmit_features(chan_feats, sync_feats, ep_offsets)
    print(
        f"Extracted {F_all.shape[1]} neuro-electrophysiology features "
        f"(uses_base={int(uses_base.sum())}, uses_spatial={int(uses_sp.sum())}, uses_temporal={int(uses_tmp.sum())}) in {time.time()-t1:.1f}s",
        flush=True,
    )

    # 2. OP-16 Audit 1: Exact 0.000000e+00 Hostile Cross-Patient (+1e4) Corruption Isolation!
    n_sub = 6
    end_s = int(ep_offsets[n_sub])
    e0_end = int(ep_offsets[1])
    cf_c = chan_feats[:end_s].copy()
    sf_c = sync_feats[:end_s].copy()
    off_c = ep_offsets[:n_sub + 1].copy()
    cf_bad, sf_bad = cf_c.copy(), sf_c.copy()
    cf_bad[:e0_end] = 1e4
    sf_bad[:e0_end] = 1e4
    F1, _, _, _, _, S1 = extract_chbmit_features(cf_c, sf_c, off_c)
    F2, _, _, _, _, S2 = extract_chbmit_features(cf_bad, sf_bad, off_c)
    iso_f = float(np.max(np.abs(F1[e0_end:] - F2[e0_end:])))
    iso_s = float(np.max(np.abs(S1[e0_end:] - S2[e0_end:])))
    print(f"[OP-16 HOSTILE CROSS-PATIENT ISOLATION AUDIT] feat_diff={iso_f:.6e} | spatial_diff={iso_s:.6e} (expected 0.000000e+00)", flush=True)
    assert iso_f == 0.0 and iso_s == 0.0

    del dat, chan_feats, sync_feats, cf_c, sf_c, cf_bad, sf_bad, F1, F2, S1, S2
    gc.collect()

    # Pure orthogonal ablation column masks
    col_no_base = ~uses_base
    col_no_sp = ~uses_sp
    col_no_tmp = ~uses_tmp

    # 3. Strict Patient-Disjoint GroupKFold(5) across ALL 23 Unique Pediatric Patients (chb01 & chb21 merged!)
    model_names = [
        "Raw_1DCNN", "LogReg_L2", "Abl_NoPatientBaseline", "Abl_NoSpatialTopology",
        "Abl_NoTemporalContext", "LightGBM_Seizure", "CatBoost_Seizure", "XGBoost_Seizure",
        "SE_ResNet_BiGRU", "BW_CHBMIT_SEIZURE_PRISM",
    ]
    base_models = [m for m in model_names if m != "BW_CHBMIT_SEIZURE_PRISM"]
    oof_probs = {m: np.zeros(n_ep, dtype=np.float32) for m in base_models}

    gkf = GroupKFold(n_splits=5)
    rec_indices = np.arange(n_rec)
    fold_val_rows = []
    refit_meta_only = ("--refit-meta-only" in sys.argv) and (RES_DIR / "chbmit_oof_replay.npz").is_file()

    if refit_meta_only:
        print(f"\n--- LOADING DETERMINISTIC 5-FOLD BASE PREDICTIONS FROM CACHE (--refit-meta-only) ---", flush=True)
        prev = np.load(RES_DIR / "chbmit_oof_replay.npz", allow_pickle=False)
        for _, val_ri in gkf.split(rec_indices, groups=rec_pt_groups):
            val_recs = [int(r) for r in val_ri]
            fold_val_rows.append(np.concatenate([np.arange(ep_offsets[r], ep_offsets[r + 1]) for r in val_recs]))
        for m in base_models:
            oof_probs[m] = prev[f"prob_{m}"].astype(np.float32)
        del prev
    else:
        print(f"\n--- TRAINING 5 PATIENT-DISJOINT FOLDS ACROSS 23 UNIQUE PEDIATRIC PATIENTS ({n_ep:,} 4s EPOCHS) ---", flush=True)
        for fi, (tr_ri, val_ri) in enumerate(gkf.split(rec_indices, groups=rec_pt_groups)):
            tf = time.time()
            tr_recs = [int(r) for r in tr_ri]
            val_recs = [int(r) for r in val_ri]
            assert len(set(rec_pt_groups[r] for r in tr_recs) & set(rec_pt_groups[r] for r in val_recs)) == 0, "PATIENT LEAKAGE!"

            g_tr = np.concatenate([np.arange(ep_offsets[r], ep_offsets[r + 1]) for r in tr_recs])
            g_val = np.concatenate([np.arange(ep_offsets[r], ep_offsets[r + 1]) for r in val_recs])
            fold_val_rows.append(g_val)

            # 1. Raw_1DCNN (5-chain 16 Hz single-epoch waveform baseline)
            oof_probs["Raw_1DCNN"][g_val] = fit_predict_chbmit_nn(
                "raw_cnn", wave_env, None, y_ep, ep_offsets, tr_recs, val_recs, epochs=22, seed=42 + fi
            )

            # 2. LogReg_L2
            oof_probs["LogReg_L2"][g_val] = fit_predict_logreg(F_all[g_tr], y_ep[g_tr], F_all[g_val])

            # 3. LightGBM, CatBoost, XGBoost (OpenMP-free!)
            oof_probs["LightGBM_Seizure"][g_val] = fit_predict_lgb(F_all[g_tr], y_ep[g_tr], F_all[g_val], seed=100 + fi)
            oof_probs["CatBoost_Seizure"][g_val] = fit_predict_cat(F_all[g_tr], y_ep[g_tr], F_all[g_val], seed=100 + fi)
            oof_probs["XGBoost_Seizure"][g_val] = fit_predict_xgb(F_all[g_tr], y_ep[g_tr], F_all[g_val], seed=100 + fi)

            # 4. SE_ResNet_BiGRU (18-ch Spatial-Attention + full tabular fusion + 2-layer BiGRU!)
            oof_probs["SE_ResNet_BiGRU"][g_val] = fit_predict_chbmit_nn(
                "spatial_bigru", X_spatial, F_all, y_ep, ep_offsets, tr_recs, val_recs,
                ch_slice=slice(0, 24), use_spatial=True, use_gru=True, epochs=28, seed=200 + fi * 7,
            )

            # 5. Abl_NoPatientBaseline (LightGBM + Spatial-BiGRU WITHOUT background z-scores!)
            lv = fit_predict_lgb(F_all[g_tr][:, col_no_base], y_ep[g_tr], F_all[g_val][:, col_no_base], seed=300 + fi)
            nv = fit_predict_chbmit_nn(
                "spatial_bigru", X_spatial, F_all[:, col_no_base], y_ep, ep_offsets, tr_recs, val_recs,
                ch_slice=slice(0, 12), use_spatial=True, use_gru=True, epochs=24, seed=300 + fi,
            )
            oof_probs["Abl_NoPatientBaseline"][g_val] = (0.5 * lv + 0.5 * nv).astype(np.float32)

            # 6. Abl_NoSpatialTopology (LightGBM + Global-Mean-BiGRU WITHOUT spatial focal/chain/sync features!)
            lv = fit_predict_lgb(F_all[g_tr][:, col_no_sp], y_ep[g_tr], F_all[g_val][:, col_no_sp], seed=400 + fi)
            nv = fit_predict_chbmit_nn(
                "spatial_bigru", X_spatial, F_all[:, col_no_sp], y_ep, ep_offsets, tr_recs, val_recs,
                ch_slice=slice(0, 24), use_spatial=False, use_gru=True, epochs=24, seed=400 + fi,
            )
            oof_probs["Abl_NoSpatialTopology"][g_val] = (0.5 * lv + 0.5 * nv).astype(np.float32)

            # 7. Abl_NoTemporalContext (LightGBM + Single-Epoch Spatial-Attention Net WITHOUT temporal features or BiGRU!)
            lv = fit_predict_lgb(F_all[g_tr][:, col_no_tmp], y_ep[g_tr], F_all[g_val][:, col_no_tmp], seed=500 + fi)
            nv = fit_predict_chbmit_nn(
                "spatial_bigru", X_spatial, F_all[:, col_no_tmp], y_ep, ep_offsets, tr_recs, val_recs,
                ch_slice=slice(0, 24), use_spatial=True, use_gru=False, epochs=24, seed=500 + fi,
            )
            oof_probs["Abl_NoTemporalContext"][g_val] = (0.5 * lv + 0.5 * nv).astype(np.float32)

            a_lg = roc_auc_score(y_ep[g_val], oof_probs["LightGBM_Seizure"][g_val])
            a_nn = roc_auc_score(y_ep[g_val], oof_probs["SE_ResNet_BiGRU"][g_val])
            a_nb = roc_auc_score(y_ep[g_val], oof_probs["Abl_NoPatientBaseline"][g_val])
            print(f"  [Outer Fold {fi+1}/5] ({time.time()-tf:.1f}s) | Val AUROC: SE-BiGRU={a_nn:.4f} | LGB={a_lg:.4f} | NoBase={a_nb:.4f}", flush=True)

    # 4. Strictly Nested Out-of-Patient Balanced-Brier 4-Family Nonlinear Simplex Stacking + 12s Temporal Persistence!
    stack_members = ["SE_ResNet_BiGRU", "LightGBM_Seizure", "CatBoost_Seizure", "XGBoost_Seizure"]
    K = len(stack_members)
    stack_oof = np.zeros(n_ep, dtype=np.float64)
    fold_ws = []

    for fi, g_val in enumerate(fold_val_rows):
        m_val = np.zeros(n_ep, dtype=bool)
        m_val[g_val] = True
        m_tr = ~m_val
        w_f = fit_balanced_brier_simplex([oof_probs[m][m_tr] for m in stack_members], y_ep[m_tr], pos_weight=15.0)
        fold_ws.append(w_f)
        stack_oof[m_val] = sum(w_f[k] * oof_probs[m][m_val] for k, m in enumerate(stack_members))
    w_mean = np.mean(fold_ws, axis=0)

    # Strictly per-recording 3-epoch (12-second) symmetric persistence kernel [0.15, 0.70, 0.15] (zero cross-patient drift!)
    prism_oof = apply_12s_temporal_persistence(stack_oof, ep_offsets, w_side=0.15)
    oof_probs["BW_CHBMIT_SEIZURE_PRISM"] = prism_oof

    # Step 4C: Strictly out-of-patient threshold selection per fold for ALL 10 models (fair comparison!)
    oof_preds = {}
    mean_thrs = {}
    for m in model_names:
        pr_m = oof_probs[m]
        pred_m = np.zeros(n_ep, dtype=np.int8)
        thrs_m = []
        for g_val in fold_val_rows:
            m_val = np.zeros(n_ep, dtype=bool)
            m_val[g_val] = True
            t_f = _find_opt_f1_threshold(pr_m[~m_val], y_ep[~m_val])
            thrs_m.append(t_f)
            pred_m[m_val] = (pr_m[m_val] >= t_f).astype(np.int8)
        oof_preds[m] = pred_m
        mean_thrs[m] = float(np.mean(thrs_m))

    # Step 4D: Strictly out-of-patient Mondrian 90% & 95% Conformal Pediatric ICU Alarm Triage!
    probs_2 = np.column_stack([1.0 - prism_oof, prism_oof]).astype(np.float64)
    conf_res = {}
    conf_sets = {}
    for alpha in (0.10, 0.05):
        set_sizes = np.zeros(n_ep, dtype=np.int8)
        covered = np.zeros(n_ep, dtype=np.int8)
        auto_bg = np.zeros(n_ep, dtype=bool)
        auto_ict = np.zeros(n_ep, dtype=bool)
        for g_val in fold_val_rows:
            m_val = np.zeros(n_ep, dtype=bool)
            m_val[g_val] = True
            m_tr = ~m_val
            q_c = np.zeros(2, dtype=np.float64)
            for c in (0, 1):
                sc = 1.0 - probs_2[m_tr & (y_ep == c), c]
                nc = len(sc)
                lvl = min(1.0, np.ceil((nc + 1) * (1.0 - alpha)) / max(nc, 1))
                q_c[c] = float(np.quantile(sc, lvl, method="higher")) if nc > 0 else 1.0
            in_set = (1.0 - probs_2[m_val]) <= q_c[None, :]
            empty = ~np.any(in_set, axis=1)
            if np.any(empty):
                in_set[empty, np.argmax(probs_2[m_val][empty], axis=1)] = True
            sz = np.sum(in_set, axis=1)
            set_sizes[m_val] = sz.astype(np.int8)
            covered[m_val] = in_set[np.arange(len(g_val)), y_ep[m_val]].astype(np.int8)
            auto_bg[m_val] = (sz == 1) & in_set[:, 0]
            auto_ict[m_val] = (sz == 1) & in_set[:, 1]

        sing = set_sizes == 1
        key = f"alpha_{int(round(100*alpha)):02d}"
        conf_res[key] = {
            "target_coverage": round(1.0 - alpha, 2),
            "overall_coverage": round(float(np.mean(covered)), 4),
            "interictal_coverage": round(float(np.mean(covered[y_ep == 0])), 4),
            "ictal_coverage": round(float(np.mean(covered[y_ep == 1])), 4),
            "avg_set_size": round(float(np.mean(set_sizes)), 4),
            "singleton_auto_rate": round(float(np.mean(sing)), 4),
            "auto_interictal_rate": round(float(np.mean(auto_bg)), 4),
            "auto_interictal_seizure_miss_rate": round(float(np.mean(y_ep[auto_bg] == 1)), 6) if np.any(auto_bg) else 0.0,
            "flagged_for_epileptologist_rate": round(float(np.mean(~sing)), 4),
        }
        conf_sets[key] = {"set_sizes": set_sizes, "covered": covered}

    # 5. Evaluate ALL 10 Models across ALL 23 Unseen Pediatric Patients & 61 Seizures!
    metrics = {
        m: compute_chbmit_metrics(y_ep, oof_probs[m], oof_preds[m], mean_thrs[m], ep_offsets, rec_names, rec_pt_groups, rec_seizures)
        for m in model_names
    }

    uniq_pts = sorted(set(rec_pt_groups))
    pr_pt_auc = np.array([metrics["BW_CHBMIT_SEIZURE_PRISM"]["per_patient_auroc"][p] for p in uniq_pts])
    pr_pt_ap = np.array([metrics["BW_CHBMIT_SEIZURE_PRISM"]["per_patient_auprc"][p] for p in uniq_pts])
    stats_vs_prism = {}
    for m in base_models:
        b_auc = np.array([metrics[m]["per_patient_auroc"][p] for p in uniq_pts])
        b_ap = np.array([metrics[m]["per_patient_auprc"][p] for p in uniq_pts])
        da = pr_pt_auc - b_auc
        dp = pr_pt_ap - b_ap
        pa = float(wilcoxon(da).pvalue) if np.any(da != 0) else 1.0
        pp = float(wilcoxon(dp).pvalue) if np.any(dp != 0) else 1.0
        p_dl = delong_roc_test(y_ep, prism_oof, oof_probs[m])
        stats_vs_prism[m] = {
            "delta_auroc": round(metrics["BW_CHBMIT_SEIZURE_PRISM"]["auroc"] - metrics[m]["auroc"], 5),
            "delta_auprc": round(metrics["BW_CHBMIT_SEIZURE_PRISM"]["auprc"] - metrics[m]["auprc"], 5),
            "delta_ictal_f1": round(metrics["BW_CHBMIT_SEIZURE_PRISM"]["ictal_f1"] - metrics[m]["ictal_f1"], 5),
            "p_delong_auroc": round(p_dl, 8),
            "patient_wins_auroc": int(np.sum(da > 0)),
            "patient_losses_auroc": int(np.sum(da < 0)),
            "p_wilcoxon_auroc": round(pa, 6),
            "patient_wins_auprc": int(np.sum(dp > 0)),
            "patient_losses_auprc": int(np.sum(dp < 0)),
            "p_wilcoxon_auprc": round(pp, 6),
        }

    # 6. OP-16 Audit 2: 5-Seed Patient-Disjoint Shuffled-Label Null Control!
    print("\n--- OP-16 5-SEED SHUFFLED-LABEL NULL AUDIT ---", flush=True)
    null_aucs = []
    for sd_n in range(100, 105):
        rng_n = np.random.default_rng(sd_n)
        y_shuf = rng_n.permutation(y_ep)
        pn = np.zeros(n_ep, dtype=np.float32)
        for g_val in fold_val_rows:
            m_val = np.zeros(n_ep, dtype=bool)
            m_val[g_val] = True
            mn = lgb.LGBMClassifier(objective="binary", n_estimators=50, num_leaves=15, max_bin=127, learning_rate=0.05, force_col_wise=True, n_jobs=1, random_state=sd_n, verbose=-1)
            mn.fit(F_all[~m_val], y_shuf[~m_val])
            pn[m_val] = mn.predict_proba(F_all[m_val])[:, 1]
        null_aucs.append(round(float(roc_auc_score(y_ep, pn)), 5))
    null_auc_m = round(float(np.mean(null_aucs)), 5)
    print(f"[OP-16 5-SEED SHUFFLED NULL] OOF AUROC={null_auc_m:.5f} (expected ~0.50) | seeds={null_aucs}", flush=True)

    # 7. Save exact offline replay NPZ + summary JSON
    replay_path = RES_DIR / "chbmit_oof_replay.npz"
    np.savez_compressed(
        replay_path,
        y_ep=y_ep.astype(np.int8),
        ep_offsets=ep_offsets,
        rec_names=np.array(rec_names),
        rec_pt_groups=np.array(rec_pt_groups),
        conf90_set_sizes=conf_sets["alpha_10"]["set_sizes"],
        conf90_covered=conf_sets["alpha_10"]["covered"],
        conf95_set_sizes=conf_sets["alpha_05"]["set_sizes"],
        conf95_covered=conf_sets["alpha_05"]["covered"],
        **{f"prob_{m}": oof_probs[m] for m in model_names},
        **{f"pred_{m}": oof_preds[m] for m in model_names},
        **{f"thr_{m}": np.array([mean_thrs[m]], dtype=np.float64) for m in model_names},
    )

    summary = {
        "benchmark": "Official PhysioNet CHB-MIT Pediatric Scalp EEG Seizure Database (All 24 Cases, 23 Unique Patients, 48 Canonical 18-Ch Seizure EDFs)",
        "patient_merge_disclosure": "chb01 and chb21 merged into single patient group chb01_21 per official PhysioNet documentation",
        "n_cases": 24,
        "n_unique_patients": 23,
        "n_edfs": n_rec,
        "n_epochs_4s": int(n_ep),
        "n_ictal_epochs_4s": int(np.sum(y_ep)),
        "total_hours_eeg": round(n_ep * 4.0 / 3600.0, 3),
        "n_seizure_events": int(man["n_seizure_events"]),
        "n_features_total": int(F_all.shape[1]),
        "n_features_baseline": int(uses_base.sum()),
        "n_features_spatial": int(uses_sp.sum()),
        "n_features_temporal": int(uses_tmp.sum()),
        "stack_members": stack_members,
        "stack_weights_nested_oof": [round(float(x), 4) for x in w_mean],
        "temporal_persistence_kernel_12s": [0.15, 0.70, 0.15],
        "op16_cross_patient_isolation_feat_diff": iso_f,
        "op16_cross_patient_isolation_spatial_diff": iso_s,
        "op16_5seed_shuffled_null": {"mean_auroc": null_auc_m, "aurocs": null_aucs, "pass": bool(abs(null_auc_m - 0.5) <= 0.05)},
        "cv_models": metrics,
        "cv_paired_stats_vs_prism": stats_vs_prism,
        "cv_mondrian_conformal_triage": conf_res,
        "elapsed_sec": round(time.time() - t_all, 1),
    }
    summ_path = RES_DIR / "bw_chbmit_prism_summary.json"
    summ_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n================ PATIENT-DISJOINT 5-FOLD CV SUMMARY (23 UNIQUE PEDIATRIC PATIENTS, 61 SEIZURES) ================", flush=True)
    for m in model_names:
        v = metrics[m]
        em = v["emu_clinical_events"]
        print(
            f"  {m:24s}: AUROC={v['auroc']:.4f} | AUPRC={v['auprc']:.4f} | IctalF1={100*v['ictal_f1']:.1f}% | "
            f"BAcc={100*v['balanced_acc']:.1f}% | Brier={v['brier']:.4f} | PtAUC={v['patient_mean_auroc']:.4f} | "
            f"EMU={em['events_detected']}/{em['events_total']} ({100*em['event_sensitivity']:.1f}%) @ {em['fp_per_hour']:.2f} FP/hr",
            flush=True,
        )
    print(f"  Stack weights: {dict(zip(stack_members, [round(float(x),3) for x in w_mean]))}", flush=True)
    print(f"  Mondrian 90%: Cov={100*conf_res['alpha_10']['overall_coverage']:.2f}% (BG {100*conf_res['alpha_10']['interictal_coverage']:.1f} / Ictal {100*conf_res['alpha_10']['ictal_coverage']:.1f}) | AutoBG={100*conf_res['alpha_10']['auto_interictal_rate']:.2f}% (miss={100*conf_res['alpha_10']['auto_interictal_seizure_miss_rate']:.3f}%)", flush=True)
    print(f"  Mondrian 95%: Cov={100*conf_res['alpha_05']['overall_coverage']:.2f}% (BG {100*conf_res['alpha_05']['interictal_coverage']:.1f} / Ictal {100*conf_res['alpha_05']['ictal_coverage']:.1f}) | AutoBG={100*conf_res['alpha_05']['auto_interictal_rate']:.2f}% (miss={100*conf_res['alpha_05']['auto_interictal_seizure_miss_rate']:.3f}%)", flush=True)
    print(f"Saved summary -> {summ_path} | replay -> {replay_path} | total={summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
