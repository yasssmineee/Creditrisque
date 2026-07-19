"""
Data Split — Séparation Train/Validation/Test
=================================================

Implémente deux stratégies de validation distinctes, justifiées par
les caractéristiques de chaque segment :

RETAIL — Split temporel par maturité (out-of-time par âge de snapshot)
  Train : snapshots âge 6 et 12 mois
  Test  : snapshot âge 24 mois

  Justification : le modèle sera utilisé en production pour scorer un
  crédit selon sa maturité, pas selon la date calendaire du portefeuille.
  Ce split évite le biais de sélection lié aux originations tardives —
  des comptes ouverts en fin d'horizon de simulation ne seraient jamais
  présents dans un split basé sur le calendrier absolu. Il respecte la
  logique des snapshots définie en Phase 2c et fournit une évaluation
  sur des comportements observés à une maturité plus avancée que celle
  utilisée à l'entraînement — un test de généralisation plus exigeant
  qu'un simple split aléatoire.

CORPORATE — StratifiedGroupKFold (5 folds)
  Groupe          : account_id
  Stratification  : label_default_4q

  Justification : le volume Corporate est nettement plus faible que
  Retail (5 121 lignes vs 72 934). Un split temporel produirait des
  folds trop déséquilibrés en nombre de défauts. StratifiedGroupKFold
  garantit qu'un même compte n'apparaît jamais simultanément en
  entraînement et en validation (un compte a plusieurs snapshots —
  fuite de données si on les sépare), tout en maintenant une proportion
  stable de défauts dans chaque fold malgré leur rareté.

  Le split calendaire (Out-of-Time) Corporate pourra être réalisé
  ultérieurement comme test de robustesse complémentaire (Phase 6 —
  Stress Testing), mais n'est pas le split principal d'entraînement.
"""

from __future__ import annotations
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


RETAIL_TRAIN_AGES = [6, 12]
RETAIL_TEST_AGE   = 24

CORPORATE_N_FOLDS = 5
CORPORATE_RANDOM_STATE = 42

RETAIL_FEATURE_COLS = [
    # Features contractuelles
    "credit_amount_xof", "duration_months", "annual_rate", "monthly_payment_xof",
    # Features capacité de remboursement
    "dti",
    # Features risque structurel
    "n_restructurations", "max_dpd_previous", "ratio_couverture",
    # Features profil client
    "prof_fonctionnaire", "prof_medecin", "prof_commercant", "prof_autres",
    "stabilite_score", "garantie_score",
    # Features type de crédit
    "loan_conso", "loan_equipement", "loan_immobilier",
    # Features comportementales (historique DPD)
    "dpd_worst_state", "n_months_late", "pct_months_late",
    "n_dpd30_events", "n_dpd60_events", "n_dpd90_events",
    "max_consecutive_90", "dpd_trend",
    # Features macro
    "macro_taux_directeur", "macro_croissance", "macro_chomage",
    "macro_inflation", "macro_dev_chomage", "macro_dev_croissance",
]
RETAIL_LABEL_COL = "label_default_12m"

CORPORATE_FEATURE_COLS = [
    "credit_amount_xof", "duration_months", "annual_rate", "ratio_couverture",
    "wc_ta", "re_ta", "ebit_ta", "bve_tl", "s_ta", "z_score",
    "rating_initial_score",
    "sect_agriculture", "sect_btp", "sect_telecom",
    "sect_commerce", "sect_industrie", "sect_services",
    "taille_score", "is_bfr", "garantie_score",
    "rating_current_score", "n_degradations", "n_upgrades", "rating_trend",
    "n_quarters_ccc_d", "util_mean", "util_last",
    "macro_taux_directeur", "macro_croissance", "macro_chomage",
    "macro_inflation", "macro_dev_chomage", "macro_dev_croissance",
]
CORPORATE_LABEL_COL = "label_default_4q"


def split_retail(retail_fs: pd.DataFrame) -> dict:
    """Split temporel Retail par maturité de snapshot.

    Returns:
        dict avec X_train, y_train, X_test, y_test, et les DataFrames
        complets train_df / test_df (pour traçabilité et SHAP).
    """
    train_df = retail_fs[retail_fs["snapshot_age"].isin(RETAIL_TRAIN_AGES)].copy()
    test_df  = retail_fs[retail_fs["snapshot_age"] == RETAIL_TEST_AGE].copy()

    # Anti-leakage : vérifier qu'aucun compte du test n'apparaît dans train
    # (impossible structurellement ici car âges disjoints, mais vérifié
    # explicitement pour traçabilité et robustesse si le Feature Store évolue)
    train_accounts = set(train_df["account_id"])
    test_accounts  = set(test_df["account_id"])
    overlap = train_accounts & test_accounts
    # Un même compte PEUT apparaître aux deux âges (6/12 en train, 24 en test)
    # car ce sont des SNAPSHOTS différents du même compte à des maturités
    # différentes — ce n'est pas un leakage tant que les features sont
    # recalculées strictement sur la fenêtre passée de chaque snapshot
    # (déjà garanti par construction en Phase 2c).

    X_train = train_df[RETAIL_FEATURE_COLS].copy()
    y_train = train_df[RETAIL_LABEL_COL].copy()
    X_test  = test_df[RETAIL_FEATURE_COLS].copy()
    y_test  = test_df[RETAIL_LABEL_COL].copy()

    return {
        "X_train": X_train, "y_train": y_train,
        "X_test": X_test, "y_test": y_test,
        "train_df": train_df, "test_df": test_df,
        "n_train": len(train_df), "n_test": len(test_df),
        "n_accounts_overlap": len(overlap),
        "train_default_rate": float(y_train.mean()),
        "test_default_rate": float(y_test.mean()),
    }


def split_corporate(corp_fs: pd.DataFrame) -> dict:
    """StratifiedGroupKFold Corporate (5 folds).

    Returns:
        dict avec X, y, groups, et la liste des (train_idx, val_idx)
        pour chaque fold, plus un split train/test final (dernier fold
        retenu comme test holdout pour le reporting de métriques).
    """
    df = corp_fs.copy()
    X = df[CORPORATE_FEATURE_COLS].copy()
    y = df[CORPORATE_LABEL_COL].copy()
    groups = df["account_id"].copy()

    sgkf = StratifiedGroupKFold(
        n_splits=CORPORATE_N_FOLDS,
        shuffle=True,
        random_state=CORPORATE_RANDOM_STATE,
    )

    folds = []
    for fold_idx, (train_idx, val_idx) in enumerate(sgkf.split(X, y, groups)):
        # Vérification anti-leakage : aucun groupe partagé entre train et val
        train_groups = set(groups.iloc[train_idx])
        val_groups   = set(groups.iloc[val_idx])
        overlap = train_groups & val_groups
        folds.append({
            "fold": fold_idx,
            "train_idx": train_idx,
            "val_idx": val_idx,
            "n_train": len(train_idx),
            "n_val": len(val_idx),
            "train_default_rate": float(y.iloc[train_idx].mean()),
            "val_default_rate": float(y.iloc[val_idx].mean()),
            "n_groups_overlap": len(overlap),
        })

    # Le dernier fold sert de holdout test pour le reporting final
    last_fold = folds[-1]
    X_train_final = X.iloc[last_fold["train_idx"]]
    y_train_final = y.iloc[last_fold["train_idx"]]
    X_test_final  = X.iloc[last_fold["val_idx"]]
    y_test_final  = y.iloc[last_fold["val_idx"]]

    return {
        "X": X, "y": y, "groups": groups,
        "folds": folds,
        "X_train": X_train_final, "y_train": y_train_final,
        "X_test": X_test_final, "y_test": y_test_final,
        "train_df": df.iloc[last_fold["train_idx"]],
        "test_df": df.iloc[last_fold["val_idx"]],
        "n_train": last_fold["n_train"], "n_test": last_fold["n_val"],
        "train_default_rate": last_fold["train_default_rate"],
        "test_default_rate": last_fold["val_default_rate"],
    }
