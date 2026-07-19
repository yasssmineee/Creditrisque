"""
Feature Store — Orchestrateur
================================

Produit les snapshots multi-âges pour Retail et Corporate,
concatène les snapshots par segment, sauvegarde en parquet.

Retail  : snapshots aux mois d'âge 6, 12, 24
Corporate : snapshots aux trimestres d'âge 2, 4, 6, 8

Chaque snapshot est étiqueté avec son âge (snapshot_age) pour permettre
à la Phase 3 d'entraîner un modèle par maturité ou un modèle multi-âge.
"""

from __future__ import annotations
import pandas as pd
from pathlib import Path
from feature_store.retail_features import compute_retail_snapshot
from feature_store.corporate_features import compute_corporate_snapshot

RETAIL_SNAPSHOT_AGES    = [6, 12, 24]
CORPORATE_SNAPSHOT_AGES = [2, 4, 6, 8]


def build_retail_feature_store(
    accounts_df: pd.DataFrame,
    panel_df: pd.DataFrame,
    macro_df: pd.DataFrame,
) -> pd.DataFrame:
    """Construit le Feature Store Retail (tous snapshots concaténés)."""
    dfs = []
    for age in RETAIL_SNAPSHOT_AGES:
        df = compute_retail_snapshot(accounts_df, panel_df, macro_df, age)
        dfs.append(df)
        print(f"    Snapshot âge {age:2d} mois : {len(df):>6,} lignes")
    return pd.concat(dfs, ignore_index=True)


def build_corporate_feature_store(
    accounts_df: pd.DataFrame,
    panel_df: pd.DataFrame,
    macro_df: pd.DataFrame,
) -> pd.DataFrame:
    """Construit le Feature Store Corporate (tous snapshots concaténés)."""
    dfs = []
    for age in CORPORATE_SNAPSHOT_AGES:
        df = compute_corporate_snapshot(accounts_df, panel_df, macro_df, age)
        dfs.append(df)
        print(f"    Snapshot âge {age:2d} trimestres : {len(df):>6,} lignes")
    return pd.concat(dfs, ignore_index=True)
