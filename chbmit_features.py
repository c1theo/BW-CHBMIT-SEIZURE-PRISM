"""
Strictly Per-Recording Isolated Unsupervised Pediatric Ictal EEG Feature Engine
for Official PhysioNet CHB-MIT Pediatric Scalp EEG Seizure Database (24 Cases, 23 Unique Patients).

Zero-Leakage Guarantee:
  Every per-recording interictal background median/IQR contrast, focal hotspot extreme,
  inter-hemispheric asymmetry, and multi-epoch ictal evolution trajectory is computed EXCLUSIVELY
  from unlabeled EEG epochs within the SAME recording.
  Corrupting any other patient's recording to +1e4 produces exact 0.000000e+00 drift!

Three 100% Orthogonal Ablation Masks:
  - uses_baseline: True for any per-recording background contrast feature -> dropped in Abl_NoPatientBaseline
  - uses_spatial:  True for any focal/chain/asymmetry/synchrony feature   -> dropped in Abl_NoSpatialTopology
  - uses_temporal: True for any multi-epoch (12s/28s/60s or t+/-k) feature -> dropped in Abl_NoTemporalContext
"""

import numpy as np

# 12 per-channel descriptors from fetch_chbmit.py:
# 0:log_ll, 1:log_tk, 2:log_rms, 3:hj_mob, 4:hj_comp,
# 5:log_delta, 6:log_theta, 7:log_alpha, 8:log_beta, 9:log_lgamma, 10:log_hgamma, 11:spec_ent
CH_NAMES = [
    "ll", "tk", "rms", "hmob", "hcmp",
    "del", "the", "alp", "bet", "lgam", "hgam", "sent",
]
KEY_CH_IDX = [0, 1, 2, 3, 6, 7, 8, 9]  # ll, tk, rms, hmob, theta, alpha, beta, low-gamma

CHAINS = [
    ("lt", [0, 1, 2, 3]),     # Left Temporal
    ("lp", [4, 5, 6, 7]),     # Left Parasagittal
    ("rp", [8, 9, 10, 11]),   # Right Parasagittal
    ("rt", [12, 13, 14, 15]), # Right Temporal
    ("md", [16, 17]),         # Midline
]


def _rolling_temporal_block(vecs: list, names: list, n_ep: int):
    """Multi-scale ictal evolution features (12s, 28s, 60s rolling + onset surge) strictly within 1 recording."""
    arrs, nms = [], []
    idx = np.arange(n_ep)
    for v, vn in zip(vecs, names):
        p1 = np.pad(v, (1, 1), mode="edge")
        w3 = np.lib.stride_tricks.sliding_window_view(p1, 3)
        p3 = np.pad(v, (3, 3), mode="edge")
        w7 = np.lib.stride_tricks.sliding_window_view(p3, 7)
        p7 = np.pad(v, (7, 7), mode="edge")
        w15 = np.lib.stride_tricks.sliding_window_view(p7, 15)
        m3 = np.mean(w3, axis=1)
        m7 = np.mean(w7, axis=1)
        mx7 = np.max(w7, axis=1)
        m15 = np.mean(w15, axis=1)
        # Pre-ictal onset surge: current 12s mean minus preceding 20s..44s baseline!
        prev_base = np.mean(
            np.stack([v[np.clip(idx - k, 0, n_ep - 1)] for k in range(4, 10)], axis=0), axis=0
        )
        onset_surge = m3 - prev_base
        arrs.extend([
            m3, m7, mx7, m15, v - m15, onset_surge,
            v[np.clip(idx - 1, 0, n_ep - 1)], v[np.clip(idx + 1, 0, n_ep - 1)],
            v[np.clip(idx - 2, 0, n_ep - 1)], v[np.clip(idx + 2, 0, n_ep - 1)],
        ])
        nms.extend([
            f"{vn}_m3", f"{vn}_m7", f"{vn}_mx7", f"{vn}_m15", f"{vn}_dm15", f"{vn}_surge",
            f"{vn}_tm1", f"{vn}_tp1", f"{vn}_tm2", f"{vn}_tp2",
        ])
    return arrs, nms


def extract_chbmit_features(chan_feats: np.ndarray, sync_feats: np.ndarray, ep_offsets: np.ndarray):
    """Extracts complete per-recording isolated feature matrix F_all [N_ep, D], exact orthogonal
    ablation masks (uses_baseline, uses_spatial, uses_temporal), and neural per-epoch spatial tensor
    X_spatial [N_ep, 18, 24] (0..11 raw, 12..23 per-recording channel z-score).
    """
    n_rec = len(ep_offsets) - 1
    n_ep_tot = int(ep_offsets[-1])
    X_spatial = np.zeros((n_ep_tot, 18, 24), dtype=np.float32)

    all_rows = []
    feat_names = []
    uses_baseline = []
    uses_spatial = []
    uses_temporal = []

    def _add(cols_list, arrs, nms, fb, fs, ft, build_meta):
        cols_list.extend(arrs)
        if build_meta:
            feat_names.extend(nms)
            uses_baseline.extend([fb] * len(nms))
            uses_spatial.extend([fs] * len(nms))
            uses_temporal.extend([ft] * len(nms))

    for r in range(n_rec):
        s0, s1 = int(ep_offsets[r]), int(ep_offsets[r + 1])
        ne = s1 - s0
        build_meta = (r == 0)

        cf = chan_feats[s0:s1].astype(np.float64)   # (ne, 18, 12)
        sf = sync_feats[s0:s1].astype(np.float64)   # (ne, 4)

        # Unsupervised per-recording per-channel interictal background median & IQR (ZERO labels!)
        q50_ch = np.median(cf, axis=0, keepdims=True)  # (1, 18, 12)
        iqr_ch = np.maximum(
            np.percentile(cf, 75, axis=0, keepdims=True) - np.percentile(cf, 25, axis=0, keepdims=True),
            0.08,
        )
        cf_z = np.clip((cf - q50_ch) / iqr_ch, -6.0, 12.0)  # (ne, 18, 12)
        cf_d = np.clip(cf - q50_ch, -6.0, 8.0)              # (ne, 18, 12)

        # Populate neural spatial-spectral sequence tensor (18 ch x 24 features)
        X_spatial[s0:s1, :, 0:12] = np.clip(cf, -8.0, 12.0).astype(np.float32)
        X_spatial[s0:s1, :, 12:24] = cf_z.astype(np.float32)

        cols = []

        # === BLOCK A: Global Mean Raw Single-Epoch Neuro-Spectral (NO baseline, NO spatial, NO temporal) ===
        g_raw = np.mean(cf, axis=1)  # (ne, 12)
        rat_mid_del = (g_raw[:, 6] + g_raw[:, 7] + g_raw[:, 8]) - 3.0 * g_raw[:, 5]
        rat_hi_del = (g_raw[:, 8] + g_raw[:, 9]) - 2.0 * g_raw[:, 5]
        blk_a = [g_raw[:, k] for k in range(12)] + [rat_mid_del, rat_hi_del]
        blk_a_nm = [f"graw_{c}" for c in CH_NAMES] + ["graw_mid_del", "graw_hi_del"]
        _add(cols, blk_a, blk_a_nm, False, False, False, build_meta)

        # === BLOCK B: Raw Spatial Focal Hotspots + Chain Topology + Hemispheric Asymmetry + Synchrony (NO baseline, NO temporal) ===
        b_arr, b_nm = [], []
        for ki in KEY_CH_IDX:
            cn = CH_NAMES[ki]
            vals = cf[:, :, ki]  # (ne, 18)
            sv = np.sort(vals, axis=1)
            mx = sv[:, -1]
            top3 = np.mean(sv[:, -3:], axis=1)
            med = np.median(vals, axis=1)
            sd = np.std(vals, axis=1)
            b_arr.extend([mx, top3, sd, mx - med])
            b_nm.extend([f"spraw_mx_{cn}", f"spraw_t3_{cn}", f"spraw_sd_{cn}", f"spraw_foc_{cn}"])
        # Chain means & Left-Right hemispheric asymmetry on LL, TK, Theta, Alpha, Beta
        for ki in (0, 1, 6, 7, 8):
            cn = CH_NAMES[ki]
            ch_m = {cnm: np.mean(cf[:, cidx, ki], axis=1) for cnm, cidx in CHAINS}
            b_arr.extend([
                ch_m["lt"], ch_m["lp"], ch_m["rp"], ch_m["rt"], ch_m["md"],
                np.abs(ch_m["lt"] - ch_m["rt"]), np.abs(ch_m["lp"] - ch_m["rp"]),
            ])
            b_nm.extend([
                f"chraw_{cn}_lt", f"chraw_{cn}_lp", f"chraw_{cn}_rp", f"chraw_{cn}_rt", f"chraw_{cn}_md",
                f"asymraw_{cn}_temp", f"asymraw_{cn}_para",
            ])
        b_arr.extend([sf[:, 0], sf[:, 1], sf[:, 2], sf[:, 3]])
        b_nm.extend(["sync_abscorr", "sync_eig1", "sync_eig3", "sync_hemi"])
        _add(cols, b_arr, b_nm, False, True, False, build_meta)

        # === BLOCK C1: Global Interictal Background Z-Score & Lift (uses_baseline=True, NO spatial, NO temporal) ===
        g_q50 = np.median(g_raw, axis=0, keepdims=True)
        g_iqr = np.maximum(np.percentile(g_raw, 75, axis=0, keepdims=True) - np.percentile(g_raw, 25, axis=0, keepdims=True), 0.05)
        g_z = np.clip((g_raw - g_q50) / g_iqr, -6.0, 12.0)
        g_d = np.clip(g_raw - g_q50, -6.0, 8.0)
        c1_arr = [g_z[:, k] for k in range(12)] + [g_d[:, k] for k in KEY_CH_IDX]
        c1_nm = [f"gz_{c}" for c in CH_NAMES] + [f"gd_{CH_NAMES[k]}" for k in KEY_CH_IDX]
        _add(cols, c1_arr, c1_nm, True, False, False, build_meta)

        # === BLOCK C2: Channel-Wise Background-Normalized Spatial Focal Extremes & Asymmetry (uses_baseline=True, uses_spatial=True) ===
        c2_arr, c2_nm = [], []
        top_z_signals = {}
        for ki in KEY_CH_IDX:
            cn = CH_NAMES[ki]
            zv = cf_z[:, :, ki]  # (ne, 18)
            sv = np.sort(zv, axis=1)
            mx = sv[:, -1]
            top3 = np.mean(sv[:, -3:], axis=1)
            top6 = np.mean(sv[:, -6:], axis=1)
            sd = np.std(zv, axis=1)
            n_gt25 = np.mean(zv > 2.5, axis=1)
            n_gt40 = np.mean(zv > 4.0, axis=1)
            top_z_signals[cn] = top3
            c2_arr.extend([mx, top3, top6, sd, n_gt25, n_gt40])
            c2_nm.extend([f"spz_mx_{cn}", f"spz_t3_{cn}", f"spz_t6_{cn}", f"spz_sd_{cn}", f"spz_f25_{cn}", f"spz_f40_{cn}"])
        # Chain background z-scores + focal hemispheric z-asymmetry + sync z-scores
        for ki in (0, 1, 6, 7, 8):
            cn = CH_NAMES[ki]
            cm = {cnm: np.mean(cf_z[:, cidx, ki], axis=1) for cnm, cidx in CHAINS}
            c2_arr.extend([
                np.max(np.stack(list(cm.values()), axis=1), axis=1),
                np.abs(cm["lt"] - cm["rt"]),
                np.abs(cm["lp"] - cm["rp"]),
            ])
            c2_nm.extend([f"chz_max_{cn}", f"asymz_{cn}_temp", f"asymz_{cn}_para"])
        sf_q50 = np.median(sf, axis=0, keepdims=True)
        sf_iqr = np.maximum(np.percentile(sf, 75, axis=0, keepdims=True) - np.percentile(sf, 25, axis=0, keepdims=True), 0.03)
        sf_z = np.clip((sf - sf_q50) / sf_iqr, -6.0, 10.0)
        c2_arr.extend([sf_z[:, 0], sf_z[:, 1], sf_z[:, 2], sf_z[:, 3]])
        c2_nm.extend(["syncz_abscorr", "syncz_eig1", "syncz_eig3", "syncz_hemi"])
        _add(cols, c2_arr, c2_nm, True, True, False, build_meta)

        # === BLOCK D1: Temporal Evolution on Global Raw (uses_temporal=True ONLY) ===
        d1_arr, d1_nm = _rolling_temporal_block(
            [g_raw[:, 0], g_raw[:, 1], g_raw[:, 6], g_raw[:, 7], g_raw[:, 8], g_raw[:, 11]],
            ["graw_ll", "graw_tk", "graw_the", "graw_alp", "graw_bet", "graw_sent"], ne,
        )
        _add(cols, d1_arr, d1_nm, False, False, True, build_meta)

        # === BLOCK D2: Temporal Evolution on Global Baseline-Z (uses_baseline=True, uses_temporal=True) ===
        d2_arr, d2_nm = _rolling_temporal_block(
            [g_z[:, 0], g_z[:, 1], g_z[:, 6], g_z[:, 7], g_z[:, 8]],
            ["gz_ll", "gz_tk", "gz_the", "gz_alp", "gz_bet"], ne,
        )
        _add(cols, d2_arr, d2_nm, True, False, True, build_meta)

        # === BLOCK D3: Temporal Evolution on Raw Spatial Focal & Sync (uses_spatial=True, uses_temporal=True) ===
        t3_ll_raw = np.mean(np.sort(cf[:, :, 0], axis=1)[:, -3:], axis=1)
        t3_tk_raw = np.mean(np.sort(cf[:, :, 1], axis=1)[:, -3:], axis=1)
        t3_bet_raw = np.mean(np.sort(cf[:, :, 8], axis=1)[:, -3:], axis=1)
        d3_arr, d3_nm = _rolling_temporal_block(
            [t3_ll_raw, t3_tk_raw, t3_bet_raw, sf[:, 1]],
            ["spraw_t3_ll", "spraw_t3_tk", "spraw_t3_bet", "sync_eig1"], ne,
        )
        _add(cols, d3_arr, d3_nm, False, True, True, build_meta)

        # === BLOCK D4: Temporal Evolution on Background-Z Spatial Focal Hotspots (uses_baseline=True, uses_spatial=True, uses_temporal=True) ===
        d4_arr, d4_nm = _rolling_temporal_block(
            [top_z_signals["ll"], top_z_signals["tk"], top_z_signals["the"], top_z_signals["alp"], top_z_signals["bet"], sf_z[:, 1]],
            ["spz_t3_ll", "spz_t3_tk", "spz_t3_the", "spz_t3_alp", "spz_t3_bet", "syncz_eig1"], ne,
        )
        _add(cols, d4_arr, d4_nm, True, True, True, build_meta)

        mat_r = np.column_stack(cols).astype(np.float32)
        mat_r = np.nan_to_num(mat_r, nan=0.0, posinf=12.0, neginf=-6.0)
        all_rows.append(mat_r)

    F_all = np.vstack(all_rows).astype(np.float32)
    return (
        F_all,
        feat_names,
        np.array(uses_baseline, dtype=bool),
        np.array(uses_spatial, dtype=bool),
        np.array(uses_temporal, dtype=bool),
        X_spatial,
    )
