"""
Features Corporate — Feature Store
=====================================

Calcule les features pour le segment Corporate (simulé) à un trimestre donné.

  FEATURES STATIQUES  : ratios financiers initiaux, Z"-Score, secteur, taille
  FEATURES DE MIGRATION : trajectoire de rating sur la fenêtre passée
  FEATURES MACRO : variables macro au trimestre du snapshot
  LABEL : défaut dans les 4 trimestres strictement postérieurs au snapshot

RÈGLES ANTI-LEAKAGE :
  - pd_initiale exclue systématiquement
  - Label calculé sur fenêtre STRICTEMENT FUTURE (snapshot+1 → snapshot+4)
  - Features de migration limitées aux trimestres <= snapshot_quarter
  - Comptes déjà en défaut au snapshot exclus
"""

from __future__ import annotations
import pandas as pd
import numpy as np

LABEL_HORIZON_QUARTERS = 4
FORBIDDEN_FEATURES     = {"pd_initiale"}

RATING_ORDER = {"AAA": 7, "AA": 6, "A": 5, "BBB": 4, "BB": 3, "B": 2, "CCC": 1, "CCC_D": 0}


def _encode_secteur(secteur: str) -> dict:
    secteurs = ["Agriculture", "BTP", "Telecom", "Commerce", "Industrie", "Services"]
    return {f"sect_{s.lower()}": int(secteur == s) for s in secteurs}

def _encode_taille(taille: str) -> dict:
    ordre = {"Grande": 2, "ETI": 1, "PME": 0}
    return {"taille_score": ordre.get(taille, 0)}

def _encode_loan_type_corp(loan_type: str) -> dict:
    return {"is_bfr": int(loan_type == "BFR")}

def _encode_garantie_corp(garantie: str) -> dict:
    ordre = {"hypotheque": 3, "nantissement": 2, "caution": 1, "sans": 0}
    return {"garantie_score": ordre.get(garantie, 0)}

def _rating_to_score(rating: str) -> int:
    return RATING_ORDER.get(rating, 0)


def compute_corporate_snapshot(
    accounts_df: pd.DataFrame,
    panel_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    snapshot_age_quarters: int,
) -> pd.DataFrame:
    """Calcule les features Corporate pour un snapshot donné.

    Args:
        accounts_df           : corporate_credit_accounts.parquet (sans pd_initiale)
        panel_df              : corporate_rating_quarterly_panel.parquet
        macro_df              : macro_baseline.parquet
        snapshot_age_quarters : âge du compte au snapshot (2, 4, 6 ou 8)

    Returns:
        DataFrame, une ligne par compte éligible. Colonnes :
        account_id, snapshot_quarter, snapshot_age,
        features statiques (ratios + Z-Score + encodages),
        features de migration (rating courant, tendance, nb dégradations),
        features macro (6), label_default_4q
    """
    for col in FORBIDDEN_FEATURES:
        if col in accounts_df.columns:
            accounts_df = accounts_df.drop(columns=[col])

    # Macro trimestrielle : prendre le dernier mois de chaque trimestre
    macro_q = {}
    for _, row in macro_df.iterrows():
        q = int(row["month"]) // 3
        macro_q[q] = row.to_dict()

    panel_idx = panel_df.set_index("account_id")

    rows = []
    for _, acc in accounts_df.iterrows():
        account_id      = acc["account_id"]
        orig_quarter    = int(acc["origination_quarter"])
        snapshot_quarter = orig_quarter + snapshot_age_quarters

        if snapshot_quarter > 20:
            continue

        # ── Features statiques ──────────────────────────────────────
        static = {
            "account_id":        account_id,
            "snapshot_quarter":  snapshot_quarter,
            "snapshot_age":      snapshot_age_quarters,
            "credit_amount_xof": float(acc["credit_amount_xof"]),
            "duration_months":   int(acc["duration_months"]),
            "annual_rate":       float(acc["annual_rate"]),
            "ratio_couverture":  float(acc["ratio_couverture"]),
            # Ratios financiers initiaux (Altman Z"-Score)
            "wc_ta":             float(acc["WC_TA_initial"]),
            "re_ta":             float(acc["RE_TA_initial"]),
            "ebit_ta":           float(acc["EBIT_TA_initial"]),
            "bve_tl":            float(acc["BVE_TL_initial"]),
            "s_ta":              float(acc["S_TA_initial"]),
            "z_score":           float(acc["z_score_initial"]),
            "rating_initial_score": _rating_to_score(acc["rating_initial"]),
        }
        static.update(_encode_secteur(acc["secteur"]))
        static.update(_encode_taille(acc["taille"]))
        static.update(_encode_loan_type_corp(acc["loan_type"]))
        static.update(_encode_garantie_corp(acc["type_garantie"]))

        # ── Features de migration (fenêtre passée) ─────────────────
        try:
            acc_panel = panel_idx.loc[[account_id]]
        except KeyError:
            continue

        hist = acc_panel[
            (acc_panel["quarter"] >= orig_quarter) &
            (acc_panel["quarter"] <= snapshot_quarter)
        ].sort_values("quarter")

        if len(hist) == 0:
            continue

        n_obs          = len(hist)
        is_default_now = bool(hist.iloc[-1]["is_default"])
        rating_now     = str(hist.iloc[-1]["rating"])
        rating_now_score = _rating_to_score(rating_now)

        # Nombre de dégradations (transitions vers un rating inférieur)
        scores = [_rating_to_score(r) for r in hist["rating"].values]
        n_degradations = int(sum(
            1 for i in range(1, len(scores)) if scores[i] < scores[i-1]
        ))
        n_upgrades = int(sum(
            1 for i in range(1, len(scores)) if scores[i] > scores[i-1]
        ))

        # Tendance du rating : pente sur les scores numériques
        if n_obs >= 3:
            x = np.arange(n_obs)
            y = np.array(scores, dtype=float)
            rating_trend = float(np.polyfit(x, y, 1)[0])
        else:
            rating_trend = 0.0

        # Taux d'utilisation BFR moyen sur la fenêtre (BFR uniquement)
        if acc["loan_type"] == "BFR":
            util_vals = hist["utilisation_taux"].dropna()
            util_mean = float(util_vals.mean()) if len(util_vals) > 0 else None
            util_last = float(hist["utilisation_taux"].iloc[-1]) \
                        if pd.notna(hist["utilisation_taux"].iloc[-1]) else None
        else:
            util_mean = None
            util_last = None

        migration = {
            "rating_current_score": rating_now_score,
            "rating_current":       rating_now,
            "n_degradations":       n_degradations,
            "n_upgrades":           n_upgrades,
            "rating_trend":         round(rating_trend, 6),
            "n_quarters_ccc_d":     int(hist["consecutive_ccc_d"].max()),
            "util_mean":            round(util_mean, 4) if util_mean is not None else None,
            "util_last":            round(util_last, 4) if util_last is not None else None,
            "is_currently_default": int(is_default_now),
        }

        # ── Features macro au snapshot ─────────────────────────────
        m = macro_q.get(snapshot_quarter, macro_q.get(20, {}))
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
            continue

        future = acc_panel[
            (acc_panel["quarter"] > snapshot_quarter) &
            (acc_panel["quarter"] <= snapshot_quarter + LABEL_HORIZON_QUARTERS)
        ]
        label = int(future["is_default"].any()) if len(future) > 0 else 0

        rows.append({**static, **migration, **macro_feats, "label_default_4q": label})

    return pd.DataFrame(rows)
