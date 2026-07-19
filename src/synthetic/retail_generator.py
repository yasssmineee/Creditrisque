"""
Générateur Retail — Niveaux 1 à 5 du DAG
==========================================

Implémente la chaîne causale complète pour le segment Retail (simulé) :

  Niveau 1 : Profession → Stabilité profil
  Niveau 2 : Revenu = f(Profession, Macro_inflation_à_origination)
             Caractéristiques crédit (montant, durée, taux, garantie)
             DTI = Mensualité / Revenu  [déduit, pas tiré aléatoirement]
  Niveau 3 : Historique pré-origination (restructurations, max DPD passé)
  Niveau 4 : Score_latent → PD_initiale = sigmoid(Score_latent)
             Score_latent = β₀ + β₁×DTI + β₂×Restructurations
                           + β₃×DPD_historique + β₄×Stabilité
                           + β₅×Macro_à_origination
  Niveau 5 : Simulation DPD mensuelle (Chaîne de Markov modulée par macro)
             P(transition) = f(PD_dynamique, État_courant, Macro, ε_individuel)
             ε_individuel ~ Normal(0, σ_stabilité_profil)

La PD_initiale est une variable INTERNE du générateur.
Elle n'est JAMAIS exportée dans le Feature Store (anti-leakage strict).
Le Feature Store consomme les variables observables : DTI, restructurations,
DPD historique, profil socio-éco, comportement DPD post-origination.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from synthetic.config import (
    make_rng, HORIZON_MONTHS,
    RETAIL_PENETRATION_RATE, RETAIL_PROFESSION_DISTRIBUTION,
    RETAIL_PROFESSION_STABILITY, RETAIL_SIGMA_BY_STABILITY,
    RETAIL_REVENU_PARAMS, RETAIL_COMMERCANT_INFLATION_SENSITIVITY,
    RETAIL_LOAN_TYPES, RETAIL_LOAN_PARAMS, RETAIL_RATE_PARAMS,
    RETAIL_GUARANTEE_PROBS, RETAIL_COVERAGE_RATIO_PARAMS,
    RETAIL_N_RESTRUCTURATIONS_PROBS, RETAIL_MAX_DPD_PREVIOUS_PROBS,
    RETAIL_DPD_HISTORY_ENCODING, RETAIL_STABILITY_ENCODING,
    PD_LATENTE_BETA_0, PD_LATENTE_BETA_DTI, PD_LATENTE_BETA_RESTRUCT,
    PD_LATENTE_BETA_DPD_HISTORY, PD_LATENTE_BETA_STABILITY,
    PD_LATENTE_BETA_MACRO_CHOMAGE, PD_LATENTE_BETA_MACRO_CROISSANCE,
    DPD_BASE_TRANSITION_MATRIX,
    DPD_MACRO_SENSITIVITY_CHOMAGE, DPD_MACRO_SENSITIVITY_CROISSANCE,
    RETAIL_DEFAULT_CONSECUTIVE_MONTHS_DPD90,
)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


def _weighted_choice(rng, choices: dict) -> object:
    keys = list(choices.keys())
    probs = list(choices.values())
    return keys[rng.choice(len(keys), p=probs)]


def _compute_monthly_payment(principal: float, annual_rate: float, months: int) -> float:
    """Mensualité d'un crédit amortissable (formule actuarielle standard)."""
    if annual_rate == 0 or months == 0:
        return principal / max(months, 1)
    r = annual_rate / 12
    return principal * r / (1 - (1 + r) ** (-months))


def generate_retail_accounts(
    client_segments: pd.DataFrame,
    macro_df: pd.DataFrame,
    beta0_override: float | None = None,
) -> pd.DataFrame:
    """Génère les comptes de crédit Retail statiques (niveaux 1-4 du DAG).

    Inputs  :
      client_segments : résultat Phase 1, colonnes CODECLIENT, segment, encours_total_xof
      macro_df        : trajectoire macro Phase 2a

    Output  : DataFrame avec une ligne par compte, colonnes :
      account_id, CODECLIENT, loan_type, origination_month,
      credit_amount_xof, duration_months, annual_rate, monthly_payment_xof,
      profession, stabilite_profil, revenu_mensuel_xof, dti,
      type_garantie, ratio_couverture,
      n_restructurations, max_dpd_previous,
      pd_initiale  [USAGE INTERNE uniquement — anti-leakage]
    """
    rng_select   = make_rng("retail_client_selection")
    rng_prof     = make_rng("retail_profession")
    rng_revenu   = make_rng("retail_revenu")
    rng_loan     = make_rng("retail_loan")
    rng_hist     = make_rng("retail_history")
    rng_orig     = make_rng("retail_origination")

    retail_clients = client_segments[client_segments["segment"] == "RETAIL"]["CODECLIENT"].values
    n_clients = len(retail_clients)
    n_credit  = int(round(n_clients * RETAIL_PENETRATION_RATE))

    selected_idx = rng_select.choice(n_clients, size=n_credit, replace=False)
    selected_clients = retail_clients[selected_idx]

    professions  = list(RETAIL_PROFESSION_DISTRIBUTION.keys())
    prof_probs   = list(RETAIL_PROFESSION_DISTRIBUTION.values())
    prof_indices  = rng_prof.choice(len(professions), size=n_credit, p=prof_probs)
    prof_assigned = np.array(professions)[prof_indices]

    loan_types   = list(RETAIL_LOAN_TYPES.keys())
    loan_probs   = list(RETAIL_LOAN_TYPES.values())
    loan_assigned = np.array(loan_types)[rng_loan.choice(len(loan_types), size=n_credit, p=loan_probs)]

    orig_months  = rng_orig.integers(1, HORIZON_MONTHS - 12, size=n_credit)

    rows = []
    for i in range(n_credit):
        account_id     = f"R{i+1:07d}"
        codeclient     = selected_clients[i]
        profession     = prof_assigned[i]
        loan_type      = loan_assigned[i]
        orig_month     = int(orig_months[i])
        stabilite      = RETAIL_PROFESSION_STABILITY[profession]

        # ── Niveau 2a : Revenu ────────────────────────────────────────────────
        rp = RETAIL_REVENU_PARAMS[profession]
        macro_orig = macro_df[macro_df["month"] == orig_month].iloc[0]
        revenu_base = float(rng_revenu.normal(rp["mean"], rp["std"]))
        revenu_base = max(revenu_base, rp["min"])
        if profession == "Commercant":
            revenu_base *= (1 + RETAIL_COMMERCANT_INFLATION_SENSITIVITY * float(macro_orig["dev_inflation"]))
            revenu_base = max(revenu_base, rp["min"])

        # ── Niveau 2b : Caractéristiques crédit ───────────────────────────────
        lp = RETAIL_LOAN_PARAMS[loan_type]
        amount = float(np.exp(rng_loan.normal(lp["amount_mean_log"], lp["amount_std_log"])))
        dur_min, dur_max = lp["duration_range"]
        duration = int(rng_loan.integers(dur_min, dur_max + 1))
        rate_p = RETAIL_RATE_PARAMS[loan_type]
        annual_rate = float(rng_loan.normal(rate_p["mean"], rate_p["std"]))
        annual_rate = float(np.clip(annual_rate, 0.05, 0.30))
        monthly_payment = _compute_monthly_payment(amount, annual_rate, duration)

        # DTI — DÉDUIT (pas tiré aléatoirement)
        dti = monthly_payment / max(revenu_base, 1)
        dti = float(np.clip(dti, 0.0, 3.0))

        # Garantie — règle métier conditionnelle au type de prêt
        guar_choices = RETAIL_GUARANTEE_PROBS[loan_type]
        type_garantie = _weighted_choice(rng_loan, guar_choices)
        cp = RETAIL_COVERAGE_RATIO_PARAMS[type_garantie]
        if cp["std"] > 0:
            ratio_couverture = float(np.clip(rng_loan.normal(cp["mean"], cp["std"]), 0.0, 3.0))
        else:
            ratio_couverture = 0.0

        # ── Niveau 3 : Historique pré-origination ─────────────────────────────
        restruct_choices = RETAIL_N_RESTRUCTURATIONS_PROBS
        n_restruct = int(_weighted_choice(rng_hist, restruct_choices))
        dpd_prev_choices = RETAIL_MAX_DPD_PREVIOUS_PROBS
        max_dpd_prev = int(_weighted_choice(rng_hist, dpd_prev_choices))

        # ── Niveau 4 : Score latent → PD initiale ─────────────────────────────
        enc_dpd  = RETAIL_DPD_HISTORY_ENCODING[max_dpd_prev]
        enc_stab = RETAIL_STABILITY_ENCODING[stabilite]
        dev_chomage    = float(macro_orig["dev_chomage"])
        dev_croissance = float(macro_orig["dev_croissance"])

        beta0_eff = beta0_override if beta0_override is not None else PD_LATENTE_BETA_0
        score_latent = (
            beta0_eff
            + PD_LATENTE_BETA_DTI          * dti
            + PD_LATENTE_BETA_RESTRUCT     * min(n_restruct, 2)
            + PD_LATENTE_BETA_DPD_HISTORY  * enc_dpd
            + PD_LATENTE_BETA_STABILITY    * enc_stab
            + PD_LATENTE_BETA_MACRO_CHOMAGE    * dev_chomage
            + PD_LATENTE_BETA_MACRO_CROISSANCE * dev_croissance
        )
        pd_initiale = _sigmoid(score_latent)

        rows.append({
            "account_id":          account_id,
            "CODECLIENT":          codeclient,
            "loan_type":           loan_type,
            "origination_month":   orig_month,
            "credit_amount_xof":   round(amount, 2),
            "duration_months":     duration,
            "annual_rate":         round(annual_rate, 4),
            "monthly_payment_xof": round(monthly_payment, 2),
            "profession":          profession,
            "stabilite_profil":    stabilite,
            "revenu_mensuel_xof":  round(revenu_base, 2),
            "dti":                 round(dti, 4),
            "type_garantie":       type_garantie,
            "ratio_couverture":    round(ratio_couverture, 4),
            "n_restructurations":  n_restruct,
            "max_dpd_previous":    max_dpd_prev,
            "pd_initiale":         round(pd_initiale, 6),  # USAGE INTERNE — anti-leakage
        })

    return pd.DataFrame(rows)


def _adjusted_transition_matrix(base_matrix: np.ndarray, pd_dynamique: float, macro_row: dict) -> np.ndarray:
    """Ajuste la matrice de transition DPD selon la PD dynamique et le macro choc.

    La PD dynamique module les probabilités de transition en amplifiant
    ou réduisant la probabilité de dégradation à partir de l'état sain (DPD_0).
    Le choc macro affecte tous les états.

    Propriété de Markov respectée : l'état suivant dépend de l'état courant,
    de la PD dynamique, du choc macro courant, et de l'aléa individuel ε.
    """
    matrix = base_matrix.copy()
    dev_chomage    = float(macro_row["dev_chomage"])
    dev_croissance = float(macro_row["dev_croissance"])

    macro_factor = 1.0 + (
        DPD_MACRO_SENSITIVITY_CHOMAGE    * dev_chomage
        + DPD_MACRO_SENSITIVITY_CROISSANCE * dev_croissance
    )
    macro_factor = float(np.clip(macro_factor, 0.3, 3.0))

    # Module la probabilité de quitter l'état sain proportionnellement
    # à la PD dynamique (ratio vs PD de base implicite de la matrice)
    pd_base_implied = base_matrix[0, 1] + base_matrix[0, 2] + base_matrix[0, 3]
    if pd_base_implied > 0:
        scaling = (pd_dynamique / 12.0) / pd_base_implied  # PD mensuelle
        scaling = float(np.clip(scaling, 0.1, 10.0))
    else:
        scaling = 1.0

    # Appliquer les ajustements aux transitions depuis DPD_0 (ligne 0)
    for j in range(1, 4):  # colonnes DPD_30, DPD_60, DPD_90
        matrix[0, j] *= scaling * macro_factor

    # Normaliser la ligne 0
    row_sum = matrix[0].sum()
    if row_sum > 0:
        matrix[0] /= row_sum

    # Appliquer macro_factor aux lignes 1-3 (dégradation plus probable en choc)
    for i in range(1, 4):
        degradation_cols = list(range(i + 1, 5))
        improvement_cols = list(range(0, i))
        for j in degradation_cols:
            matrix[i, j] = min(matrix[i, j] * macro_factor, 0.95)
        row_s = matrix[i].sum()
        if row_s > 0:
            matrix[i] /= row_s

    return matrix


def simulate_dpd_panel(
    accounts_df: pd.DataFrame,
    macro_df: pd.DataFrame,
) -> pd.DataFrame:
    """Simule le panel DPD mensuel pour chaque compte Retail (Niveau 5 du DAG).

    Pour chaque compte et chaque mois de sa vie (origination → horizon ou défaut) :
      PD_dynamique = PD_initiale × f(Macro_courante)
      ε_i ~ Normal(0, σ_stabilité_profil)
      P(transition) = f(PD_dynamique, État_DPD_courant, Macro, ε_i)

    Le défaut est un état absorbant : 3 mois consécutifs en DPD_90+.

    Output : DataFrame avec colonnes :
      account_id, month, dpd_state, is_default, consecutive_90plus
    """
    rng_dpd = make_rng("retail_dpd_simulation")

    macro_by_month = {int(row["month"]): row for _, row in macro_df.iterrows()}

    rows = []
    for _, acc in accounts_df.iterrows():
        account_id    = acc["account_id"]
        orig_month    = int(acc["origination_month"])
        duration      = int(acc["duration_months"])
        pd_initiale   = float(acc["pd_initiale"])
        stabilite     = acc["stabilite_profil"]
        sigma_indiv   = RETAIL_SIGMA_BY_STABILITY[stabilite]

        end_month = min(orig_month + duration, HORIZON_MONTHS)
        dpd_state = 0
        consecutive_90 = 0
        is_in_default  = False

        for month in range(orig_month, end_month + 1):
            if month not in macro_by_month:
                break

            if is_in_default:
                rows.append({
                    "account_id": account_id,
                    "month": month,
                    "dpd_state": -1,
                    "is_default": True,
                    "consecutive_90plus": consecutive_90,
                })
                continue

            macro_row = macro_by_month[month]

            # PD dynamique : PD initiale modulée par la macro courante
            dev_chomage    = float(macro_row["dev_chomage"])
            dev_croissance = float(macro_row["dev_croissance"])
            pd_dynamique = pd_initiale * (
                1.0
                + DPD_MACRO_SENSITIVITY_CHOMAGE    * dev_chomage
                + DPD_MACRO_SENSITIVITY_CROISSANCE * dev_croissance
            )
            pd_dynamique = float(np.clip(pd_dynamique, 0.001, 0.999))

            # Aléa individuel ε_i
            eps_i = float(rng_dpd.normal(0, sigma_indiv))
            pd_avec_eps = float(np.clip(pd_dynamique * np.exp(eps_i), 0.001, 0.999))

            # Matrice de transition ajustée
            adj_matrix = _adjusted_transition_matrix(
                DPD_BASE_TRANSITION_MATRIX, pd_avec_eps, macro_row
            )

            # Tirage de l'état suivant (propriété de Markov)
            state_idx = {0: 0, 30: 1, 60: 2, 90: 3, -1: 4}[dpd_state]
            next_state_idx = int(rng_dpd.choice(5, p=adj_matrix[state_idx]))
            dpd_state_map  = {0: 0, 1: 30, 2: 60, 3: 90, 4: -1}
            dpd_state = dpd_state_map[next_state_idx]

            if dpd_state == 90:
                consecutive_90 += 1
            else:
                consecutive_90 = 0

            if consecutive_90 >= RETAIL_DEFAULT_CONSECUTIVE_MONTHS_DPD90:
                dpd_state      = -1
                is_in_default  = True

            rows.append({
                "account_id":       account_id,
                "month":            month,
                "dpd_state":        dpd_state,
                "is_default":       is_in_default,
                "consecutive_90plus": consecutive_90,
            })

    return pd.DataFrame(rows)
