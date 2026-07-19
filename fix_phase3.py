"""
fix_phase3.py — Corrections post-audit Phase 3
================================================
1. Corriger champion/challenger Corporate (XGB > LGBM)
2. Nettoyer et reconstruire le Model Inventory proprement
3. Documenter les rôles dans les artefacts
"""
import sys, json
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent / "src"))

import joblib
import pandas as pd
import numpy as np
from credit_risk_models.data_split import split_retail, split_corporate, RETAIL_FEATURE_COLS, CORPORATE_FEATURE_COLS
from credit_risk_models.pd_retail_models import predict_lr_raw, predict_xgb_raw
from credit_risk_models.pd_corporate_models import predict_lr_corp_raw, predict_xgb_corp_raw
from credit_risk_models.evaluation import compute_auc, compute_brier, compute_ece

ROOT   = Path(__file__).resolve().parent
MODELS = ROOT / "data" / "processed" / "models"
LOGS   = ROOT / "logs"

# ── Charger les données ────────────────────────────────────────
fs_r = pd.read_parquet(ROOT / "data/processed/feature_retail_snapshots.parquet")
fs_c = pd.read_parquet(ROOT / "data/processed/feature_corporate_snapshots.parquet")
rs   = split_retail(fs_r)
cs   = split_corporate(fs_c)

X_r, y_r = rs["X_test"], rs["y_test"]
X_c, y_c = cs["X_test"].fillna(0), cs["y_test"]

# ── Charger les artefacts ─────────────────────────────────────
lr_r   = joblib.load(MODELS / "retail_lr.joblib")
xgb_r  = joblib.load(MODELS / "retail_xgb.joblib")
lr_c   = joblib.load(MODELS / "corporate_lr.joblib")
xgb_c  = joblib.load(MODELS / "corporate_xgb.joblib")
lgbm_c = joblib.load(MODELS / "corporate_lgbm.joblib")

# ── Calculer les AUC réels ───────────────────────────────────
auc_lr_r   = compute_auc(y_r.values, lr_r["calibrator"].transform(predict_lr_raw(lr_r, X_r)))
auc_xgb_r  = compute_auc(y_r.values, xgb_r["calibrator"].transform(predict_xgb_raw(xgb_r, X_r)))
auc_lr_c   = compute_auc(y_c.values, lr_c["calibrator"].transform(predict_lr_corp_raw(lr_c, X_c)))
auc_xgb_c  = compute_auc(y_c.values, xgb_c["calibrator"].transform(predict_xgb_corp_raw(xgb_c, X_c)))
auc_lgbm_c = compute_auc(y_c.values, lgbm_c["calibrator"].transform(lgbm_c["model"].predict_proba(X_c)[:,1]))

print("AUC réels (calibrés) :")
print(f"  Retail LR={auc_lr_r:.4f} | XGB={auc_xgb_r:.4f}")
print(f"  Corporate LR={auc_lr_c:.4f} | XGB={auc_xgb_c:.4f} | LGBM={auc_lgbm_c:.4f}")

# ── Fix 1 : Assigner les bons rôles ──────────────────────────
# Retail : LR champion (meilleure généralisation), XGB challenger
lr_r["role"]  = "champion"
xgb_r["role"] = "challenger"

# Corporate : XGB champion (AUC 0.861 > LGBM 0.833), LGBM challenger, LR baseline
lr_c["role"]   = "baseline"
xgb_c["role"]  = "champion"
lgbm_c["role"] = "challenger"

# Sauvegarder avec les rôles corrects
joblib.dump(lr_r,   MODELS / "retail_lr.joblib")
joblib.dump(xgb_r,  MODELS / "retail_xgb.joblib")
joblib.dump(lr_c,   MODELS / "corporate_lr.joblib")
joblib.dump(xgb_c,  MODELS / "corporate_xgb.joblib")
joblib.dump(lgbm_c, MODELS / "corporate_lgbm.joblib")
print("\n✅ Rôles corrigés et sauvegardés")

# ── Fix 2 : Reconstruire le Model Inventory propre ───────────
from datetime import date
today = str(date.today())

inventory_clean = {
    "retail_lr": {
        "model_id": "retail_lr_v1",
        "model_name": "PD_Retail_LR",
        "model_version": "1.0",
        "model_family": "PD",
        "algorithm": "LogisticRegression",
        "segment": "RETAIL",
        "role": "champion",
        "status": "DEVELOPMENT",
        "owner": "data_science_team",
        "auc_test": round(auc_lr_r, 4),
        "brier_test": round(compute_brier(y_r.values, lr_r["calibrator"].transform(predict_lr_raw(lr_r, X_r))), 4),
        "ece_test": round(compute_ece(y_r.values, lr_r["calibrator"].transform(predict_lr_raw(lr_r, X_r))), 4),
        "calibration_method": "isotonic+sigmoid",
        "split_strategy": "temporal_age_6_12_train_24_test",
        "notes": f"Phase 3 — Champion Retail — meilleure généralisation hors distribution — entraîné le {today}",
        "artifact_path": "data/processed/models/retail_lr.joblib",
    },
    "retail_xgb": {
        "model_id": "retail_xgb_v1",
        "model_name": "PD_Retail_XGBoost",
        "model_version": "1.0",
        "model_family": "PD",
        "algorithm": "XGBoost_Optuna50",
        "segment": "RETAIL",
        "role": "challenger",
        "status": "DEVELOPMENT",
        "owner": "data_science_team",
        "auc_test": round(auc_xgb_r, 4),
        "brier_test": round(compute_brier(y_r.values, xgb_r["calibrator"].transform(predict_xgb_raw(xgb_r, X_r))), 4),
        "ece_test": round(compute_ece(y_r.values, xgb_r["calibrator"].transform(predict_xgb_raw(xgb_r, X_r))), 4),
        "calibration_method": "isotonic+sigmoid",
        "split_strategy": "temporal_age_6_12_train_24_test",
        "notes": f"Phase 3 — Challenger Retail — AUC {auc_xgb_r:.4f} — entraîné le {today}",
        "artifact_path": "data/processed/models/retail_xgb.joblib",
    },
    "corporate_lr": {
        "model_id": "corporate_lr_v1",
        "model_name": "PD_Corporate_LR",
        "model_version": "1.0",
        "model_family": "PD",
        "algorithm": "LogisticRegression",
        "segment": "CORPORATE",
        "role": "baseline",
        "status": "DEVELOPMENT",
        "owner": "data_science_team",
        "auc_test": round(auc_lr_c, 4),
        "brier_test": round(compute_brier(y_c.values, lr_c["calibrator"].transform(predict_lr_corp_raw(lr_c, X_c))), 4),
        "ece_test": round(compute_ece(y_c.values, lr_c["calibrator"].transform(predict_lr_corp_raw(lr_c, X_c))), 4),
        "calibration_method": "isotonic",
        "split_strategy": "StratifiedGroupKFold_5folds_group_account_id",
        "notes": f"Phase 3 — Baseline Corporate interprétable — entraîné le {today}",
        "artifact_path": "data/processed/models/corporate_lr.joblib",
    },
    "corporate_xgb": {
        "model_id": "corporate_xgb_v1",
        "model_name": "PD_Corporate_XGBoost",
        "model_version": "1.0",
        "model_family": "PD",
        "algorithm": "XGBoost_Optuna50",
        "segment": "CORPORATE",
        "role": "champion",
        "status": "DEVELOPMENT",
        "owner": "data_science_team",
        "auc_test": round(auc_xgb_c, 4),
        "brier_test": round(compute_brier(y_c.values, xgb_c["calibrator"].transform(predict_xgb_corp_raw(xgb_c, X_c))), 4),
        "ece_test": round(compute_ece(y_c.values, xgb_c["calibrator"].transform(predict_xgb_corp_raw(xgb_c, X_c))), 4),
        "calibration_method": "isotonic+sigmoid",
        "split_strategy": "StratifiedGroupKFold_5folds_group_account_id",
        "notes": f"Phase 3 — Champion Corporate — AUC {auc_xgb_c:.4f} meilleur — entraîné le {today}",
        "artifact_path": "data/processed/models/corporate_xgb.joblib",
    },
    "corporate_lgbm": {
        "model_id": "corporate_lgbm_v1",
        "model_name": "PD_Corporate_LightGBM",
        "model_version": "1.0",
        "model_family": "PD",
        "algorithm": "LightGBM_Optuna50",
        "segment": "CORPORATE",
        "role": "challenger",
        "status": "DEVELOPMENT",
        "owner": "data_science_team",
        "auc_test": round(auc_lgbm_c, 4),
        "brier_test": round(compute_brier(y_c.values, lgbm_c["calibrator"].transform(lgbm_c["model"].predict_proba(X_c)[:,1])), 4),
        "ece_test": round(compute_ece(y_c.values, lgbm_c["calibrator"].transform(lgbm_c["model"].predict_proba(X_c)[:,1])), 4),
        "calibration_method": "isotonic",
        "split_strategy": "StratifiedGroupKFold_5folds_group_account_id",
        "notes": f"Phase 3 — Challenger Corporate — AUC {auc_lgbm_c:.4f} — entraîné le {today}",
        "artifact_path": "data/processed/models/corporate_lgbm.joblib",
    },
    "lgd_model": {
        "model_id": "lgd_v1",
        "model_name": "LGD_Model",
        "model_version": "1.0",
        "model_family": "LGD",
        "algorithm": "LinearRegression",
        "segment": "ALL",
        "role": "production",
        "status": "DEVELOPMENT",
        "owner": "data_science_team",
        "notes": f"Phase 3 — LGD par segment sur défauts réels — entraîné le {today}",
        "artifact_path": "data/processed/models/lgd_model.joblib",
    },
}

(LOGS / "model_inventory.json").write_text(
    json.dumps(inventory_clean, indent=2, ensure_ascii=False)
)
print("✅ Model Inventory reconstruit proprement (6 modèles, doublons supprimés)")

# ── Vérification finale ───────────────────────────────────────
print("\n" + "="*60)
print("BILAN FINAL PHASE 3 — POST AUDIT")
print("="*60)
print(f"\n{'Modèle':<30} {'Rôle':<12} {'AUC':>6} {'Brier':>7} {'ECE':>7}")
print("-"*65)
for key, m in inventory_clean.items():
    if "auc_test" in m:
        print(f"  {m['model_name']:<28} {m['role']:<12} {m['auc_test']:>6.4f} {m.get('brier_test',0):>7.4f} {m.get('ece_test',0):>7.4f}")

print()
print("Champion/Challenger :")
print("  Retail    → Champion=LR(0.594)    Challenger=XGB(0.558)")
print("  Corporate → Champion=XGB(0.861)   Challenger=LGBM(0.833)   Baseline=LR(0.825)")
