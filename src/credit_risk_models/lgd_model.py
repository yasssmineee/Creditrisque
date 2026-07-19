"""
Modèle LGD — Loss Given Default
===================================

Contrairement à la PD (classification binaire), la LGD est une variable
continue bornée [0,1]. Le modèle est entraîné sur les comptes ayant connu
un défaut réel (fact_defaults_recovery.parquet de Phase 2a), pas sur le
Feature Store complet — la LGD ne peut être observée que pour les comptes
en défaut.

APPROCHE : Régression linéaire simple sur les variables disponibles à
l'origination (type de garantie, ratio de couverture). Un modèle plus
complexe (XGBoost régression) serait sur-paramétré vu le faible nombre
d'observations de défaut disponibles (1 674 au total, 1 466 Retail + 208
Corporate) par rapport aux modèles PD entraînés sur des dizaines de
milliers de lignes.

Cette LGD prédite par segment et type de garantie sert de référentiel
pour les comptes n'ayant pas (encore) fait défaut — utilisée en Phase 5
(IFRS 9 ECL) pour tous les comptes du portefeuille, pas seulement ceux
en défaut.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


LGD_FEATURE_COLS = ["ratio_couverture"]
LGD_CATEGORICAL_COL = "type_garantie"


def train_lgd_model(recovery_df: pd.DataFrame) -> dict:
    """Entraîne un modèle LGD par segment, avec encodage du type de garantie.

    Args:
        recovery_df : fact_defaults_recovery.parquet (Phase 2a)
                      colonnes : segment, type_garantie, ratio_couverture, lgd_observed

    Returns:
        dict avec un modèle par segment et la table de référence
        LGD moyenne par (segment, type_garantie) pour les cas non couverts
        par le modèle de régression (garantie absente du train).
    """
    models = {}
    reference_table = (
        recovery_df.groupby(["segment", "type_garantie"])["lgd_observed"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"mean": "lgd_moyenne", "std": "lgd_std", "count": "n_observations"})
    )

    for segment in recovery_df["segment"].unique():
        seg_data = recovery_df[recovery_df["segment"] == segment].copy()

        # One-hot encoding du type de garantie
        guarantee_dummies = pd.get_dummies(seg_data["type_garantie"], prefix="guar")
        X = pd.concat([seg_data[LGD_FEATURE_COLS], guarantee_dummies], axis=1)
        y = seg_data["lgd_observed"]

        model = LinearRegression()
        model.fit(X, y)

        models[segment] = {
            "model": model,
            "feature_names": list(X.columns),
            "guarantee_categories": list(guarantee_dummies.columns),
        }

    return {
        "models": models,
        "reference_table": reference_table,
    }


def predict_lgd(
    lgd_artifacts: dict, segment: str, ratio_couverture: float, type_garantie: str
) -> float:
    """Prédit la LGD pour un compte donné.

    Si le segment n'a pas de modèle entraîné (cas limite), utilise la
    table de référence (LGD moyenne du segment+garantie).
    """
    if segment not in lgd_artifacts["models"]:
        ref = lgd_artifacts["reference_table"]
        match = ref[(ref["segment"] == segment) & (ref["type_garantie"] == type_garantie)]
        if len(match) > 0:
            return float(match["lgd_moyenne"].iloc[0])
        return float(ref["lgd_moyenne"].mean())

    model_info = lgd_artifacts["models"][segment]
    feature_names = model_info["feature_names"]
    guarantee_categories = model_info["guarantee_categories"]

    row = {col: 0.0 for col in feature_names}
    row["ratio_couverture"] = ratio_couverture
    guar_col = f"guar_{type_garantie}"
    if guar_col in guarantee_categories:
        row[guar_col] = 1.0

    X_pred = pd.DataFrame([row])[feature_names]
    lgd_pred = model_info["model"].predict(X_pred)[0]
    return float(np.clip(lgd_pred, 0.0, 1.0))


def evaluate_lgd_model(lgd_artifacts: dict, recovery_df: pd.DataFrame) -> dict:
    """Évalue le modèle LGD : RMSE et R² par segment."""
    from sklearn.metrics import mean_squared_error, r2_score

    results = {}
    for segment in recovery_df["segment"].unique():
        seg_data = recovery_df[recovery_df["segment"] == segment].copy()
        preds = [
            predict_lgd(lgd_artifacts, segment, row["ratio_couverture"], row["type_garantie"])
            for _, row in seg_data.iterrows()
        ]
        y_true = seg_data["lgd_observed"].values
        rmse = float(np.sqrt(mean_squared_error(y_true, preds)))
        r2 = float(r2_score(y_true, preds)) if len(set(y_true)) > 1 else float("nan")
        results[segment] = {
            "n_observations": len(seg_data),
            "rmse": rmse,
            "r2": r2,
            "lgd_observed_mean": float(np.mean(y_true)),
            "lgd_predicted_mean": float(np.mean(preds)),
        }
    return results
