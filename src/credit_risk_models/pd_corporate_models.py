"""
Modèles PD Corporate — Logistic Regression + XGBoost
========================================================

Entraîne sur le split StratifiedGroupKFold (dernier fold = holdout test).
Calcule en plus les métriques moyennes sur les 5 folds pour évaluer la
stabilité du modèle (écart-type des AUC entre folds).
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from credit_risk_models.evaluation import compute_all_metrics, compute_auc, print_metrics_report

RANDOM_STATE = 42


def train_logistic_regression_corp(X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    # Imputation des NaN : util_mean/util_last sont NULL pour les comptes
    # INVESTISSEMENT (pas de notion d'utilisation BFR) — imputés à 0,
    # ce qui est économiquement cohérent (pas de ligne revolving tirée)
    X_train = X_train.fillna(0.0)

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
        "model": model, "scaler": scaler,
        "coefficients": coefficients,
        "feature_names": list(X_train.columns),
    }


def train_xgboost_corp(
    X_train: pd.DataFrame, y_train: pd.Series,
    n_estimators: int = 150, max_depth: int = 3, learning_rate: float = 0.05,
) -> dict:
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
        subsample=0.8,
        colsample_bytree=0.8,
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


def predict_lr_corp(lr_artifacts: dict, X: pd.DataFrame) -> np.ndarray:
    X = X.fillna(0.0)
    X_scaled = lr_artifacts["scaler"].transform(X)
    return lr_artifacts["model"].predict_proba(X_scaled)[:, 1]


def predict_xgb_corp(xgb_artifacts: dict, X: pd.DataFrame) -> np.ndarray:
    return xgb_artifacts["model"].predict_proba(X)[:, 1]


def cross_validate_stability(split_data: dict, model_type: str = "xgb") -> dict:
    """Évalue la stabilité du modèle sur les 5 folds StratifiedGroupKFold.

    Entraîne un modèle indépendant sur chaque fold et calcule l'AUC de
    validation — l'écart-type entre folds indique la sensibilité du
    modèle au sous-échantillonnage (important vu le faible volume Corporate).
    """
    X, y = split_data["X"], split_data["y"]
    fold_aucs = []

    for fold in split_data["folds"]:
        X_tr, y_tr = X.iloc[fold["train_idx"]], y.iloc[fold["train_idx"]]
        X_val, y_val = X.iloc[fold["val_idx"]], y.iloc[fold["val_idx"]]

        if model_type == "xgb":
            artifacts = train_xgboost_corp(X_tr, y_tr)
            pred = predict_xgb_corp(artifacts, X_val)
        else:
            artifacts = train_logistic_regression_corp(X_tr, y_tr)
            pred = predict_lr_corp(artifacts, X_val)

        auc = compute_auc(y_val.values, pred)
        fold_aucs.append(auc)

    fold_aucs = [a for a in fold_aucs if not np.isnan(a)]
    return {
        "fold_aucs": fold_aucs,
        "mean_auc": float(np.mean(fold_aucs)) if fold_aucs else float("nan"),
        "std_auc": float(np.std(fold_aucs)) if fold_aucs else float("nan"),
    }


def train_and_evaluate_corporate(split_data: dict) -> dict:
    """Pipeline complet Corporate : CV stabilité + entraînement final + évaluation holdout."""
    X_train, y_train = split_data["X_train"], split_data["y_train"]
    X_test, y_test   = split_data["X_test"], split_data["y_test"]

    print("\n  Évaluation de stabilité (5-fold CV) — XGBoost Corporate ...")
    stability_xgb = cross_validate_stability(split_data, "xgb")
    print(f"    AUC moyen : {stability_xgb['mean_auc']:.4f} ± {stability_xgb['std_auc']:.4f}")
    print(f"    AUC par fold : {[round(a,3) for a in stability_xgb['fold_aucs']]}")

    print("\n  Évaluation de stabilité (5-fold CV) — LR Corporate ...")
    stability_lr = cross_validate_stability(split_data, "lr")
    print(f"    AUC moyen : {stability_lr['mean_auc']:.4f} ± {stability_lr['std_auc']:.4f}")

    print("\n  Entraînement final sur holdout (dernier fold) — Logistic Regression ...")
    lr_artifacts = train_logistic_regression_corp(X_train, y_train)
    lr_pred_train = predict_lr_corp(lr_artifacts, X_train)
    lr_pred_test  = predict_lr_corp(lr_artifacts, X_test)
    lr_metrics_train = compute_all_metrics(y_train.values, lr_pred_train, "Corporate LR — Train")
    lr_metrics_test  = compute_all_metrics(y_test.values, lr_pred_test, "Corporate LR — Test")
    print_metrics_report(lr_metrics_train)
    print_metrics_report(lr_metrics_test)

    print("\n  Entraînement final sur holdout (dernier fold) — XGBoost ...")
    xgb_artifacts = train_xgboost_corp(X_train, y_train)
    xgb_pred_train = predict_xgb_corp(xgb_artifacts, X_train)
    xgb_pred_test  = predict_xgb_corp(xgb_artifacts, X_test)
    xgb_metrics_train = compute_all_metrics(y_train.values, xgb_pred_train, "Corporate XGBoost — Train")
    xgb_metrics_test  = compute_all_metrics(y_test.values, xgb_pred_test, "Corporate XGBoost — Test")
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
        "stability_xgb": stability_xgb,
        "stability_lr": stability_lr,
    }
