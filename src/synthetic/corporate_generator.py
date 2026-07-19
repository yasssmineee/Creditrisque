"""
Générateur Corporate — Niveaux 1 à 5 du DAG
=============================================

Implémente la chaîne causale pour le segment Corporate (simulé) :

  Niveau 1 : Secteur + Taille (synthétiques, déduits de l'encours)
  Niveau 2 : Ratios financiers initiaux = f(Secteur, Taille, Macro)
             WC_TA, RE_TA, EBIT_TA, BVE_TL, S_TA
  Niveau 3 : Z"-Score Altman 1995 calculé depuis les ratios
             Z" = 6.56×WC_TA + 3.26×RE_TA + 6.72×EBIT_TA + 1.05×BVE_TL
  Niveau 4 : Rating_initial = Mapping(Z"-Score)  [état latent de qualité crédit]
             PD_initiale = Mapping(Rating_initial)  [pas un tirage aléatoire]
  Niveau 5 : Migration de rating trimestrielle (Chaîne de Markov)
             modulée par la macro sectorielle et l'aléa individuel
             + Taux d'utilisation BFR (credit card effect pré-défaut)

La PD_initiale est une variable INTERNE — anti-leakage strict.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from synthetic.config import (
    make_rng, HORIZON_QUARTERS, CORPORATE_TARGET_COUNT,
    CORPORATE_SECTEURS, CORPORATE_SECTEUR_DISTRIBUTION,
    CORPORATE_TAILLE_DISTRIBUTION, CORPORATE_RATIO_PARAMS,
    ALTMAN_Z_COEFFICIENTS, ALTMAN_Z_TO_RATING, CORPORATE_RATING_TO_PD,
    CORPORATE_LOAN_TYPES, CORPORATE_LOAN_PARAMS, CORPORATE_RATE_PARAMS,
    CORPORATE_GUARANTEE_PROBS, CORPORATE_COVERAGE_RATIO_PARAMS,
    CORPORATE_RATING_STATES, CORPORATE_BASE_TRANSITION_MATRIX,
    CORPORATE_SECTOR_MACRO_SENSITIVITY,
    CORPORATE_MACRO_BETA_CROISSANCE, CORPORATE_MACRO_BETA_TAUX,
    CORPORATE_DEFAULT_CONSECUTIVE_QUARTERS,
    CORPORATE_BFR_UTILISATION_MEAN_REVERT, CORPORATE_BFR_UTILISATION_THETA,
    CORPORATE_BFR_UTILISATION_SIGMA, CORPORATE_BFR_PREDEFAULT_CONVERGENCE,
    RETAIL_SIGMA_BY_STABILITY,
)


def _weighted_choice(rng, choices: dict) -> object:
    keys  = list(choices.keys())
    probs = list(choices.values())
    return keys[rng.choice(len(keys), p=probs)]


def _compute_altman_z(wc_ta, re_ta, ebit_ta, bve_tl) -> float:
    return (
        ALTMAN_Z_COEFFICIENTS["WC_TA"]   * wc_ta
        + ALTMAN_Z_COEFFICIENTS["RE_TA"]   * re_ta
        + ALTMAN_Z_COEFFICIENTS["EBIT_TA"] * ebit_ta
        + ALTMAN_Z_COEFFICIENTS["BVE_TL"]  * bve_tl
    )


def _altman_z_to_rating(z_score: float) -> str:
    for threshold, rating in ALTMAN_Z_TO_RATING:
        if threshold is None or z_score >= threshold:
            return rating
    return "CCC"


def build_corporate_universe(
    client_segments: pd.DataFrame,
    macro_df: pd.DataFrame,
) -> pd.DataFrame:
    """Génère les comptes de crédit Corporate statiques (niveaux 1-4).

    Les 556 clients Corporate réels conservent leur CODECLIENT.
    Les 944 clients synthétiques reçoivent un CODECLIENT synthétique (CORP_XXXXX).
    """
    rng_corp   = make_rng("corporate_accounts")
    rng_ratio  = make_rng("corporate_ratios")
    rng_loan   = make_rng("corporate_loans")
    rng_orig   = make_rng("corporate_origination")

    real_clients = client_segments[
        client_segments["segment"] == "CORPORATE"
    ]["CODECLIENT"].values
    n_real  = len(real_clients)
    n_synth = CORPORATE_TARGET_COUNT - n_real

    all_clients = list(real_clients) + [f"CORP_{i+1:05d}" for i in range(n_synth)]

    secteurs = list(CORPORATE_SECTEUR_DISTRIBUTION.keys())
    sect_probs = list(CORPORATE_SECTEUR_DISTRIBUTION.values())
    sect_assigned = np.array(secteurs)[
        rng_corp.choice(len(secteurs), size=CORPORATE_TARGET_COUNT, p=sect_probs)
    ]

    tailles = list(CORPORATE_TAILLE_DISTRIBUTION.keys())
    taille_probs = list(CORPORATE_TAILLE_DISTRIBUTION.values())
    taille_assigned = np.array(tailles)[
        rng_corp.choice(len(tailles), size=CORPORATE_TARGET_COUNT, p=taille_probs)
    ]

    loan_types  = list(CORPORATE_LOAN_TYPES.keys())
    loan_probs  = list(CORPORATE_LOAN_TYPES.values())
    loan_assigned = np.array(loan_types)[
        rng_loan.choice(len(loan_types), size=CORPORATE_TARGET_COUNT, p=loan_probs)
    ]

    orig_quarters = rng_orig.integers(1, HORIZON_QUARTERS - 4, size=CORPORATE_TARGET_COUNT)

    macro_q = macro_df[macro_df["month"] % 3 == 0].copy()
    macro_q["quarter"] = macro_q["month"] // 3
    macro_by_quarter = {int(row["quarter"]): row for _, row in macro_q.iterrows()}

    rows = []
    for i in range(CORPORATE_TARGET_COUNT):
        account_id  = f"C{i+1:06d}"
        codeclient  = all_clients[i]
        secteur     = sect_assigned[i]
        taille      = taille_assigned[i]
        loan_type   = loan_assigned[i]
        orig_quarter = int(orig_quarters[i])
        is_real     = i < n_real

        macro_orig  = macro_by_quarter.get(orig_quarter, macro_by_quarter[1])
        dev_croissance = float(macro_orig["dev_croissance"])
        dev_inflation  = float(macro_orig["dev_inflation"])

        # ── Niveau 2 : Ratios financiers initiaux ─────────────────────────────
        ratios = {}
        for ratio_name, params_by_sector in CORPORATE_RATIO_PARAMS.items():
            p = params_by_sector[secteur]
            val = float(rng_ratio.normal(p["mean"], p["std"]))
            ratios[ratio_name] = val

        # Ajustement macro sectoriel sur les ratios
        sect_mult = CORPORATE_SECTOR_MACRO_SENSITIVITY[secteur]
        ratios["EBIT_TA"] *= (1 + sect_mult["croissance_mult"] * dev_croissance)
        ratios["WC_TA"]   *= (1 - sect_mult["taux_mult"] * float(macro_orig["dev_taux"]))

        # Clip pour cohérence économique
        ratios["WC_TA"]    = float(np.clip(ratios["WC_TA"],    -0.5, 0.8))
        ratios["RE_TA"]    = float(np.clip(ratios["RE_TA"],    -0.3, 0.5))
        ratios["EBIT_TA"]  = float(np.clip(ratios["EBIT_TA"],  -0.2, 0.4))
        ratios["BVE_TL"]   = float(np.clip(ratios["BVE_TL"],    0.0, 3.0))
        ratios["S_TA"]     = float(np.clip(ratios["S_TA"],      0.0, 5.0))

        # ── Niveau 3 : Z"-Score ───────────────────────────────────────────────
        z_score = _compute_altman_z(
            ratios["WC_TA"], ratios["RE_TA"],
            ratios["EBIT_TA"], ratios["BVE_TL"]
        )

        # ── Niveau 4 : Rating initial déduit → PD initiale ───────────────────
        rating_initial = _altman_z_to_rating(z_score)
        pd_initiale    = CORPORATE_RATING_TO_PD[rating_initial]

        # Caractéristiques du crédit
        lp = CORPORATE_LOAN_PARAMS[taille][loan_type]
        amount = float(np.exp(rng_loan.normal(lp["mean_log"], lp["std_log"])))
        rp = CORPORATE_RATE_PARAMS[loan_type]
        annual_rate = float(np.clip(rng_loan.normal(rp["mean"], rp["std"]), 0.04, 0.20))
        duration = int(rng_loan.integers(12, 84)) if loan_type == "INVESTISSEMENT" else int(rng_loan.integers(6, 24))

        guar_choices  = CORPORATE_GUARANTEE_PROBS[loan_type]
        type_garantie = _weighted_choice(rng_loan, guar_choices)
        cp = CORPORATE_COVERAGE_RATIO_PARAMS[type_garantie]
        ratio_couverture = float(np.clip(rng_loan.normal(cp["mean"], cp["std"]), 0.0, 3.0)) if cp["std"] > 0 else 0.0

        rows.append({
            "account_id":        account_id,
            "CODECLIENT":        codeclient,
            "is_real_client":    is_real,
            "secteur":           secteur,
            "taille":            taille,
            "loan_type":         loan_type,
            "origination_quarter": orig_quarter,
            "credit_amount_xof": round(amount, 2),
            "duration_months":   duration,
            "annual_rate":       round(annual_rate, 4),
            "type_garantie":     type_garantie,
            "ratio_couverture":  round(ratio_couverture, 4),
            "rating_initial":    rating_initial,
            "z_score_initial":   round(z_score, 4),
            "WC_TA_initial":     round(ratios["WC_TA"],   4),
            "RE_TA_initial":     round(ratios["RE_TA"],   4),
            "EBIT_TA_initial":   round(ratios["EBIT_TA"], 4),
            "BVE_TL_initial":    round(ratios["BVE_TL"],  4),
            "S_TA_initial":      round(ratios["S_TA"],    4),
            "pd_initiale":       round(pd_initiale, 6),
        })

    return pd.DataFrame(rows)


def _adjusted_corporate_matrix(
    base_matrix: np.ndarray, secteur: str, macro_q: dict
) -> np.ndarray:
    """Matrice de migration ajustée par la macro sectorielle."""
    dev_croissance = float(macro_q["dev_croissance"])
    dev_taux       = float(macro_q["dev_taux"])
    sect_mult      = CORPORATE_SECTOR_MACRO_SENSITIVITY[secteur]

    macro_factor = float(np.clip(
        1.0
        + CORPORATE_MACRO_BETA_CROISSANCE * dev_croissance * sect_mult["croissance_mult"]
        + CORPORATE_MACRO_BETA_TAUX       * dev_taux       * sect_mult["taux_mult"],
        0.3, 3.0
    ))

    matrix = base_matrix.copy()
    n = len(matrix) - 1  # exclure CCC_D (absorbant)
    for i in range(n):
        for j in range(i + 1, n):  # dégradation
            matrix[i, j] = min(matrix[i, j] * macro_factor, 0.95)
        row_s = matrix[i].sum()
        if row_s > 0:
            matrix[i] /= row_s
    return matrix


def simulate_rating_panel(
    accounts_df: pd.DataFrame,
    macro_df: pd.DataFrame,
) -> pd.DataFrame:
    """Simule le panel de migration de rating trimestriel (Niveau 5 Corporate).

    Output : DataFrame avec colonnes :
      account_id, quarter, rating, is_default,
      consecutive_ccc_d, utilisation_taux (BFR uniquement)
    """
    rng_rating = make_rng("corporate_rating_simulation")
    rng_util   = make_rng("corporate_bfr_utilisation")

    macro_q = macro_df[macro_df["month"] % 3 == 0].copy()
    macro_q["quarter"] = macro_q["month"] // 3
    macro_by_q = {int(r["quarter"]): r for _, r in macro_q.iterrows()}

    rating_idx = {r: i for i, r in enumerate(CORPORATE_RATING_STATES)}

    rows = []
    for _, acc in accounts_df.iterrows():
        account_id  = acc["account_id"]
        secteur     = acc["secteur"]
        loan_type   = acc["loan_type"]
        orig_q      = int(acc["origination_quarter"])
        duration_m  = int(acc["duration_months"])
        duration_q  = max(1, duration_m // 3)
        rating      = acc["rating_initial"]
        pd_init     = float(acc["pd_initiale"])
        sigma_i     = RETAIL_SIGMA_BY_STABILITY["moyen"]  # σ uniforme Corporate

        end_q         = min(orig_q + duration_q, HORIZON_QUARTERS)
        consecutive_d = 0
        is_in_default = False
        util_taux     = CORPORATE_BFR_UTILISATION_MEAN_REVERT if loan_type == "BFR" else None

        for q in range(orig_q, end_q + 1):
            macro_q_row = macro_by_q.get(q, macro_by_q[1])

            if is_in_default:
                rows.append({
                    "account_id":        account_id,
                    "quarter":           q,
                    "rating":            "CCC_D",
                    "is_default":        True,
                    "consecutive_ccc_d": consecutive_d,
                    "utilisation_taux":  1.0 if loan_type == "BFR" else None,
                })
                continue

            # Transition de rating
            adj_matrix  = _adjusted_corporate_matrix(
                CORPORATE_BASE_TRANSITION_MATRIX, secteur, macro_q_row
            )
            eps_i       = float(rng_rating.normal(0, sigma_i))
            current_idx = rating_idx[rating]
            probs       = adj_matrix[current_idx].copy()
            probs      *= np.exp(eps_i * np.arange(len(probs)))
            probs       = np.clip(probs, 0, None)
            probs      /= probs.sum()
            next_idx    = int(rng_rating.choice(len(CORPORATE_RATING_STATES), p=probs))
            rating      = CORPORATE_RATING_STATES[next_idx]

            # Taux utilisation BFR (credit card effect pré-défaut)
            if loan_type == "BFR":
                if rating in ("CCC", "CCC_D"):
                    util_taux += CORPORATE_BFR_PREDEFAULT_CONVERGENCE * (1.0 - util_taux)
                else:
                    util_taux += CORPORATE_BFR_UTILISATION_THETA * (
                        CORPORATE_BFR_UTILISATION_MEAN_REVERT - util_taux
                    ) + float(rng_util.normal(0, CORPORATE_BFR_UTILISATION_SIGMA))
                util_taux = float(np.clip(util_taux, 0.0, 1.0))

            if rating == "CCC_D":
                consecutive_d += 1
            else:
                consecutive_d = 0

            if consecutive_d >= CORPORATE_DEFAULT_CONSECUTIVE_QUARTERS:
                is_in_default = True

            rows.append({
                "account_id":        account_id,
                "quarter":           q,
                "rating":            rating,
                "is_default":        is_in_default,
                "consecutive_ccc_d": consecutive_d,
                "utilisation_taux":  float(np.clip(util_taux, 0, 1)) if loan_type == "BFR" else None,
            })

    return pd.DataFrame(rows)
