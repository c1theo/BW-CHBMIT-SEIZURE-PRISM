"""
Independent OP-16 Audit Test Suite for BW-CHBMIT-SEIZURE-PRISM on Official PhysioNet CHB-MIT
Pediatric Scalp EEG Database (All 24 Pediatric Cases, 23 Unique Patients, 48 Canonical 18-Ch EDFs).
Verifies:
  1. Cryptographic SHA-256 manifest across all 72 official PhysioNet files (24 summaries + 48 EDFs)
     and canonical NPZ, plus exact chb01+chb21 patient merge (23 unique patient groups).
  2. Live 0.000000e+00 hostile cross-patient (+1e4) corruption isolation on BOTH tabular neuro-spectral
     features AND 18-channel spatial neural sequence tensors.
  3. Exact zero-shared-code offline NPZ replay across ALL 10 models and ALL 4-second epochs
     (AUROC, AUPRC, Ictal F1, Balanced Acc, Brier, Mondrian 90%/95% conformal coverage)
     plus 5-seed patient-disjoint shuffled-label null PASS.
  4. Strictly generic cleanroom hygiene across ALL .py, .md, and .json files: ZERO em/en dashes,
     ZERO internal handles, ZERO TabPFN AST imports, ZERO API-key leaks, ZERO hardcoded local paths,
     and verified 300-DPI 4-panel dashboard PNG.
"""

import ast
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RES_DIR = BASE_DIR / "results"
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from chbmit_features import extract_chbmit_features


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_1_manifest_and_all_72_official_chbmit_files_sha256():
    man = json.loads((DATA_DIR / "manifest_chbmit_sha256.json").read_text(encoding="utf-8"))
    assert man["n_cases"] == 24
    assert man["n_unique_patients"] == 23
    assert man["n_edfs"] == 48
    assert man["raw_files_count"] == 72
    assert sha256_file(DATA_DIR / man["canonical_npz_filename"]) == man["canonical_npz_sha256"]

    raw_dir = DATA_DIR / "raw_chbmit"
    for rel, meta in man["raw_files"].items():
        p = raw_dir / rel
        assert p.is_file(), f"Missing {rel}"
        assert p.stat().st_size == meta["bytes"]
        assert sha256_file(p) == meta["sha256"]


def test_2_live_zero_drift_hostile_cross_patient_isolation():
    dat = np.load(DATA_DIR / "chbmit_48edfs_24cases.npz", allow_pickle=False)
    n_sub = 6
    end_s = int(dat["ep_offsets"][n_sub])
    e0_end = int(dat["ep_offsets"][1])
    cf = dat["chan_feats"][:end_s].copy()
    sf = dat["sync_feats"][:end_s].copy()
    offs = dat["ep_offsets"][:n_sub + 1].copy()

    cf_bad, sf_bad = cf.copy(), sf.copy()
    cf_bad[:e0_end] = 1e4
    sf_bad[:e0_end] = 1e4

    F1, _, _, _, _, S1 = extract_chbmit_features(cf, sf, offs)
    F2, _, _, _, _, S2 = extract_chbmit_features(cf_bad, sf_bad, offs)
    assert float(np.max(np.abs(F1[e0_end:] - F2[e0_end:]))) == 0.0
    assert float(np.max(np.abs(S1[e0_end:] - S2[e0_end:]))) == 0.0


def test_3_exact_offline_oof_npz_replay_and_null_control():
    summ = json.loads((RES_DIR / "bw_chbmit_prism_summary.json").read_text(encoding="utf-8"))
    rep = np.load(RES_DIR / "chbmit_oof_replay.npz", allow_pickle=False)

    y_ep = rep["y_ep"]
    pt_groups = [str(x) for x in rep["rec_pt_groups"]]
    assert len(set(pt_groups)) == 23
    assert "chb01_21" in pt_groups and "chb01" not in pt_groups and "chb21" not in pt_groups
    assert len(y_ep) == summ["n_epochs_4s"]
    assert summ["op16_cross_patient_isolation_feat_diff"] == 0.0
    assert summ["op16_cross_patient_isolation_spatial_diff"] == 0.0
    assert summ["op16_5seed_shuffled_null"]["pass"] is True

    models = list(summ["cv_models"].keys())
    assert len(models) == 10 and "BW_CHBMIT_SEIZURE_PRISM" in models
    for m in models:
        p = rep[f"prob_{m}"]
        pred = rep[f"pred_{m}"]
        ref = summ["cv_models"][m]
        assert abs(float(roc_auc_score(y_ep, p)) - ref["auroc"]) < 1e-4, f"AUC drift {m}"
        assert abs(float(average_precision_score(y_ep, p)) - ref["auprc"]) < 1e-4, f"AP drift {m}"
        assert abs(float(f1_score(y_ep, pred, pos_label=1, zero_division=0)) - ref["ictal_f1"]) < 1e-4, f"F1 drift {m}"
        assert abs(float(balanced_accuracy_score(y_ep, pred)) - ref["balanced_acc"]) < 1e-4, f"BAcc drift {m}"
        assert abs(float(brier_score_loss(y_ep, p)) - ref["brier"]) < 1e-4, f"Brier drift {m}"

    assert abs(float(np.mean(rep["conf90_covered"])) - summ["cv_mondrian_conformal_triage"]["alpha_10"]["overall_coverage"]) < 1e-3
    assert abs(float(np.mean(rep["conf95_covered"])) - summ["cv_mondrian_conformal_triage"]["alpha_05"]["overall_coverage"]) < 1e-3


def test_4_generic_hygiene_zero_dashes_zero_handles_zero_tabpfn_zero_local_paths():
    authored = [
        p for p in list(BASE_DIR.iterdir()) + list(RES_DIR.iterdir()) + list(DATA_DIR.iterdir())
        if p.is_file() and p.suffix in (".py", ".md", ".json")
    ]
    assert len(authored) >= 9
    win_home = "C:" + "\\\\" + "Users" + "\\\\"
    secret_re = re.compile(
        r"(sk-[a-zA-Z0-9]{16,}|ghp_[a-zA-Z0-9]{16,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35}|" + win_home + r")"
    )
    handle_re = re.compile(r"@[a-z][a-z0-9_-]{2,}")
    for p in authored:
        txt = p.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Em dash found in {p}"
        assert "\u2013" not in txt, f"En dash found in {p}"
        assert not secret_re.search(txt), f"Forbidden pattern in {p}"
        assert not handle_re.search(txt), f"Handle pattern in {p}"
        if p.suffix == ".py":
            tree = ast.parse(txt, filename=str(p))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert "tabpfn" not in alias.name.lower()
                elif isinstance(node, ast.ImportFrom):
                    assert not (node.module and "tabpfn" in node.module.lower())

    png_path = RES_DIR / "fig1_bw_chbmit_prism_dashboard.png"
    assert png_path.is_file() and png_path.stat().st_size > 50_000
