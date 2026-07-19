"""
Modèles PD Retail — Logistic Regression + XGBoost
=====================================================

Entraîne les deux modèles de prédiction du défaut Retail sur le split
temporel (Train: âges 6+12 mois, Test: âge 24 mois).

PIPELINE D'ENTRAÎNEMENT (strictement séparé de l'inférence) :
  1. Standardisation des features numériques (fit sur train uniquement)
  2. Entraînement LR avec class_weight='balanced' (déséquilibre de classes)
  3. Entraînement XGBoost avec scale_pos_weight calibré
  4. Évaluation sur train ET test (détection d'overfitting)

Le déséquilibre de classes (taux de défaut ~2,3% Retail) est traité par :
  - LR  : class_weight='balanced'
  - XGB : scale_pos_weight = n_negatifs / n_positifs
Pas de SMOTE ni de sur-échantillonnage — ces techniques créent des
observations synthétiques dont la validité économique n'est pas garantie
pour des features causalement structurées comme les nôtres.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from credit_risk_models.evaluation import compute_all_metrics, print_metrics_report

RANDOM_STATE = 42


def train_logistic_regression(X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    """Entraîne une Logistic Regression Retail avec standardisation.

    Retourne le modèle, le scaler (nécessaire pour l'inférence), et
    les coefficients pour interprétabilité directe.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    model = LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=RANDOM_STATE,
        C=1.0,
    )
    model.fit(X_train_scaled, y_train)

    coefficients = pd.DataFrame({
        "feature": X_train.columns,
        "coefficient": model.coef_[0],
    }).sort_values("coefficient", key=abs, ascending=False)

    return {
        "model": model,
        "scaler": scaler,
        "coefficients": coefficients,
        "feature_names": list(X_train.columns),
    }


def train_xgboost(
    X_train: pd.DataFrame, y_train: pd.Series,
    n_estimators: int = 80, max_depth: int = 2, learning_rate: float = 0.03,
) -> dict:
    """Entraîne un XGBoost Retail avec gestion du déséquilibre de classes.

    Hyperparamètres volontairement conservateurs (faible profondeur,
    peu d'arbres, régularisation forte) : le signal causal du générateur
    Phase 2a est concentré sur un petit nombre de variables (DTI,
    restructurations, DPD historique), un arbre profond capture du bruit
    plutôt que du signal et dégrade la généralisation hors échantillon.
    """
    n_pos = int(y_train.sum())
    n_neg = int(len(y_train) - n_pos)
    scale_pos_weight = n_neg / max(n_pos, 1)

    model = xgb.XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        eval_metric="logloss",
        subsample=0.7,
        colsample_bytree=0.7,
        reg_alpha=1.0,
        reg_lambda=2.0,
        min_child_weight=20,
    )
    model.fit(X_train, y_train)

    importance = pd.DataFrame({
        "feature": X_train.columns,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)

    return {
        "model": model,
        "feature_importance": importance,
        "feature_names": list(X_train.columns),
        "scale_pos_weight": scale_pos_weight,
    }


def predict_lr(lr_artifacts: dict, X: pd.DataFrame) -> np.ndarray:
    """Prédit les probabilités de défaut avec le modèle LR.
    Utilise le scaler fit sur train — jamais re-fit sur de nouvelles données.
    """
    X_scaled = lr_artifacts["scaler"].transform(X)
    return lr_artifacts["model"].predict_proba(X_scaled)[:, 1]


def predict_xgb(xgb_artifacts: dict, X: pd.DataFrame) -> np.ndarray:
    return xgb_artifacts["model"].predict_proba(X)[:, 1]


def train_and_evaluate_retail(split_data: dict) -> dict:
    """Pipeline complet Retail : entraînement + évaluation des 2 modèles."""
    X_train, y_train = split_data["X_train"], split_data["y_train"]
    X_test, y_test   = split_data["X_test"], split_data["y_test"]

    print("\n  Entraînement Logistic Regression Retail ...")
    lr_artifacts = train_logistic_regression(X_train, y_train)
    lr_pred_train = predict_lr(lr_artifacts, X_train)
    lr_pred_test  = predict_lr(lr_artifacts, X_test)
    lr_metrics_train = compute_all_metrics(y_train.values, lr_pred_train, "Retail LR — Train")
    lr_metrics_test  = compute_all_metrics(y_test.values, lr_pred_test, "Retail LR — Test")
    print_metrics_report(lr_metrics_train)
    print_metrics_report(lr_metrics_test)

    print("\n  Entraînement XGBoost Retail ...")
    xgb_artifacts = train_xgboost(X_train, y_train)
    xgb_pred_train = predict_xgb(xgb_artifacts, X_train)
    xgb_pred_test  = predict_xgb(xgb_artifacts, X_test)
    xgb_metrics_train = compute_all_metrics(y_train.values, xgb_pred_train, "Retail XGBoost — Train")
    xgb_metrics_test  = compute_all_metrics(y_test.values, xgb_pred_test, "Retail XGBoost — Test")
    print_metrics_report(xgb_metrics_train)
    print_metrics_report(xgb_metrics_test)

    return {
        "lr_artifacts": lr_artifacts,
        "xgb_artifacts": xgb_artifacts,
        "lr_metrics_train": lr_metrics_train,
        "lr_metrics_test": lr_metrics_test,
        "xgb_metrics_train": xgb_metrics_train,
        "xgb_metrics_test": xgb_metrics_test,
        "lr_pred_test": lr_pred_test,
        "xgb_pred_test": xgb_pred_test,
    }
