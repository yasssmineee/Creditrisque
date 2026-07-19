"""
Features Retail — Feature Store
=================================

Calcule les features pour le segment Retail (simulé) à un instant donné
(snapshot_age_months), en respectant la séparation temporelle stricte :

  FEATURES STATIQUES  : variables connues à l'origination
  FEATURES COMPORTEMENTALES : historique DPD observé jusqu'au snapshot
  FEATURES MACRO : variables macro au mois du snapshot
  LABEL : défaut dans les 12 mois strictement postérieurs au snapshot

RÈGLES ANTI-LEAKAGE :
  - pd_initiale exclue systématiquement
  - Label calculé sur fenêtre STRICTEMENT FUTURE (snapshot+1 → snapshot+12)
  - Features comportementales limitées aux mois <= snapshot_month
  - Comptes déjà en défaut au snapshot exclus (label non défini)
"""

from __future__ import annotations
import pandas as pd
import numpy as np

LABEL_HORIZON_MONTHS = 12
FORBIDDEN_FEATURES   = {"pd_initiale"}


def _encode_profession(profession: str) -> dict:
    professions = ["Fonctionnaire", "Medecin", "Commercant", "Autres"]
    return {f"prof_{p.lower()}": int(profession == p) for p in professions}

def _encode_garantie(garantie: str) -> dict:
    ordre = {"hypotheque": 3, "nantissement": 2, "caution": 1, "sans": 0}
    return {"garantie_score": ordre.get(garantie, 0)}

def _encode_stabilite(stabilite: str) -> dict:
    ordre = {"tres_stable": 3, "stable": 2, "moyen": 1, "faible": 0}
    return {"stabilite_score": ordre.get(stabilite, 1)}

def _encode_loan_type(loan_type: str) -> dict:
    types = ["CONSO", "EQUIPEMENT", "IMMOBILIER"]
    return {f"loan_{t.lower()}": int(loan_type == t) for t in types}


def compute_retail_snapshot(
    accounts_df: pd.DataFrame,
    panel_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    snapshot_age_months: int,
) -> pd.DataFrame:
    """Calcule les features Retail pour un snapshot donné.

    Args:
        accounts_df         : retail_credit_accounts.parquet (sans pd_initiale)
        panel_df            : retail_credit_monthly_panel.parquet
        macro_df            : macro_baseline.parquet
        snapshot_age_months : âge du compte au snapshot (6, 12 ou 24)

    Returns:
        DataFrame, une ligne par compte éligible. Colonnes :
        account_id, snapshot_month, snapshot_age,
        features statiques (15), comportementales (9), macro (6),
        label_default_12m
    """
    for col in FORBIDDEN_FEATURES:
        if col in accounts_df.columns:
            accounts_df = accounts_df.drop(columns=[col])

    macro_by_month = macro_df.set_index("month").to_dict("index")

    # Pré-indexer le panel par account_id pour la performance
    panel_idx = panel_df.set_index("account_id")

    rows = []
    for _, acc in accounts_df.iterrows():
        account_id    = acc["account_id"]
        orig_month    = int(acc["origination_month"])
        snapshot_month = orig_month + snapshot_age_months

        if snapshot_month > 60:
            continue

        # ── Features statiques ──────────────────────────────────────
        static = {
            "account_id":          account_id,
            "snapshot_month":      snapshot_month,
            "snapshot_age":        snapshot_age_months,
            "credit_amount_xof":   float(acc["credit_amount_xof"]),
            "duration_months":     int(acc["duration_months"]),
            "annual_rate":         float(acc["annual_rate"]),
            "monthly_payment_xof": float(acc["monthly_payment_xof"]),
            "dti":                 float(acc["dti"]),
            "n_restructurations":  int(acc["n_restructurations"]),
            "max_dpd_previous":    int(acc["max_dpd_previous"]),
            "ratio_couverture":    float(acc["ratio_couverture"]),
        }
        static.update(_encode_profession(acc["profession"]))
        static.update(_encode_stabilite(acc["stabilite_profil"]))
        static.update(_encode_garantie(acc["type_garantie"]))
        static.update(_encode_loan_type(acc["loan_type"]))

        # ── Features comportementales (fenêtre passée) ─────────────
        try:
            acc_panel = panel_idx.loc[[account_id]]
        except KeyError:
            continue

        hist = acc_panel[
            (acc_panel["month"] >= orig_month) &
            (acc_panel["month"] <= snapshot_month)
        ].sort_values("month")

        if len(hist) == 0:
            continue

        n_obs         = len(hist)
        dpd_states    = hist["dpd_state"].values
        n_months_late = int((hist["dpd_state"] > 0).sum())
        dpd_worst     = int(hist["dpd_state"].replace(-1, 90).max())
        n_dpd30       = int((hist["dpd_state"] == 30).sum())
        n_dpd60       = int((hist["dpd_state"] == 60).sum())
        n_dpd90       = int((hist["dpd_state"] == 90).sum())
        is_default_now = bool(hist.iloc[-1]["is_default"])
        max_consec_90  = int(hist["consecutive_90plus"].max())
        pct_late       = n_months_late / n_obs

        if n_obs >= 3:
            x = np.arange(n_obs)
            y = np.where(dpd_states == -1, 90, dpd_states).astype(float)
            dpd_trend = float(np.polyfit(x, y, 1)[0])
        else:
            dpd_trend = 0.0

        behavioural = {
            "dpd_worst_state":      dpd_worst,
            "n_months_late":        n_months_late,
            "pct_months_late":      round(pct_late, 4),
            "n_dpd30_events":       n_dpd30,
            "n_dpd60_events":       n_dpd60,
            "n_dpd90_events":       n_dpd90,
            "max_consecutive_90":   max_consec_90,
            "dpd_trend":            round(dpd_trend, 6),
            "is_currently_default": int(is_default_now),
        }

        # ── Features macro au snapshot ─────────────────────────────
        m = macro_by_month.get(snapshot_month, macro_by_month.get(60, {}))
        macro_feats = {
            "macro_taux_directeur": round(float(m.get("taux_directeur_bceao", 0.055)), 6),
            "macro_croissance":     round(float(m.get("croissance_pib_annualisee", 0.055)), 6),
            "macro_chomage":        round(float(m.get("taux_chomage", 0.068)), 6),
            "macro_inflation":      round(float(m.get("inflation_yoy", 0.038)), 6),
            "macro_dev_chomage":    round(float(m.get("dev_chomage", 0.0)), 6),
            "macro_dev_croissance": round(float(m.get("dev_croissance", 0.0)), 6),
        }

        # ── Label (fenêtre strictement future) ────────────────────
        if is_default_now:
            continue  # label non défini pour un compte déjà en défaut

        future = acc_panel[
            (acc_panel["month"] > snapshot_month) &
            (acc_panel["month"] <= snapshot_month + LABEL_HORIZON_MONTHS)
        ]
        label = int(future["is_default"].any()) if len(future) > 0 else 0

        rows.append({**static, **behavioural, **macro_feats, "label_default_12m": label})

    return pd.DataFrame(rows)
