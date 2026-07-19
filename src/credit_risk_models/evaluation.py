"""
Evaluation — Métriques de performance des modèles PD
======================================================
Métriques de discrimination : AUC, Gini, KS
Métriques de calibration    : Brier Score, ECE (Expected Calibration Error)
Table de calibration        : PD prédite vs taux observé par décile
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss


def compute_auc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_pred))


def compute_gini(auc: float) -> float:
    return float("nan") if np.isnan(auc) else 2 * auc - 1


def compute_ks(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y_true, y_pred)
    return float(np.max(np.abs(tpr - fpr)))


def compute_brier(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Brier Score = MSE entre probabilités prédites et labels réels.
    0 = parfait, 0.25 = modèle sans information (pour taux 50%).
    Sensible à la calibration ET à la discrimination.
    """
    return float(brier_score_loss(y_true, y_pred))


def compute_ece(
    y_true: np.ndarray, y_pred: np.ndarray, n_bins: int = 10
) -> float:
    """Expected Calibration Error.
    Mesure l'écart moyen pondéré entre la confiance prédite et la
    fréquence observée sur n_bins intervalles de probabilité.
    ECE proche de 0 = modèle bien calibré.
    """
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (y_pred >= bins[i]) & (y_pred < bins[i + 1])
        if mask.sum() == 0:
            continue
        freq_obs  = float(y_true[mask].mean())
        conf_pred = float(y_pred[mask].mean())
        ece += (mask.sum() / n) * abs(freq_obs - conf_pred)
    return float(ece)


def compute_calibration_table(
    y_true: np.ndarray, y_pred: np.ndarray, n_bins: int = 10
) -> pd.DataFrame:
    """Reliability Diagram — PD prédite vs taux défaut observé par décile."""
    df = pd.DataFrame({"y_true": y_true, "y_pred": y_pred})
    try:
        df["decile"] = pd.qcut(df["y_pred"], q=n_bins, duplicates="drop")
    except ValueError:
        df["decile"] = pd.cut(df["y_pred"], bins=max(2, df["y_pred"].nunique()))

    table = df.groupby("decile", observed=True).agg(
        n_obs=("y_true", "count"),
        pd_predite=("y_pred", "mean"),
        taux_observe=("y_true", "mean"),
    ).reset_index()
    table["ecart"] = (table["pd_predite"] - table["taux_observe"]).abs()
    return table


def compute_all_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, model_name: str = ""
) -> dict:
    auc   = compute_auc(y_true, y_pred)
    gini  = compute_gini(auc)
    ks    = compute_ks(y_true, y_pred)
    brier = compute_brier(y_true, y_pred)
    ece   = compute_ece(y_true, y_pred)
    calib = compute_calibration_table(y_true, y_pred)

    return {
        "model_name":       model_name,
        "n_obs":            len(y_true),
        "n_defaults":       int(np.sum(y_true)),
        "default_rate":     float(np.mean(y_true)),
        "pd_mean_predicted":float(np.mean(y_pred)),
        # Discrimination
        "auc":    auc,
        "gini":   gini,
        "ks":     ks,
        # Calibration
        "brier":  brier,
        "ece":    ece,
        "calibration_table": calib.to_dict("records"),
    }


def print_metrics_report(m: dict) -> None:
    print(f"\n  {m['model_name']}")
    print(f"    N={m['n_obs']:,} | défauts={m['n_defaults']} ({m['default_rate']:.2%})")
    print(f"    PD prédite moy : {m['pd_mean_predicted']:.4f}")
    print(f"    — Discrimination —")
    print(f"      AUC   : {m['auc']:.4f}")
    print(f"      Gini  : {m['gini']:.4f}")
    print(f"      KS    : {m['ks']:.4f}")
    print(f"    — Calibration —")
    print(f"      Brier : {m['brier']:.4f}")
    print(f"      ECE   : {m['ece']:.4f}")
