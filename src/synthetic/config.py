"""
Configuration — Credit Risk Simulation Engine UEMOA
=====================================================

Fichier central de tous les paramètres du moteur de simulation.
Organisé en deux catégories explicites :

PARAMÈTRES STRUCTURELS
  Relations causales imposées par la théorie économique et la littérature
  bancaire. Les signes des coefficients, la structure du DAG, les états
  des chaînes de Markov, les formules de calcul.

PARAMÈTRES CALIBRÉS
  Amplitudes numériques choisies pour produire des comportements plausibles
  cohérents avec les cibles de simulation. Recalibrables sur données réelles
  sans modifier la structure du modèle.

PROFILS DE CALIBRATION
  Combinaisons prédéfinies de paramètres calibrés pour différents scénarios.
  Changer de profil ne modifie pas l'architecture.
"""

from __future__ import annotations
import hashlib
import numpy as np

# ═══════════════════════════════════════════════════════════════
# REPRODUCTIBILITÉ
# ═══════════════════════════════════════════════════════════════

SEED_MASTER = 42

def make_rng(stream_name: str) -> np.random.Generator:
    seed = int(hashlib.sha256(f"{SEED_MASTER}:{stream_name}".encode()).hexdigest(), 16) % (2**31)
    return np.random.default_rng(seed)


# ═══════════════════════════════════════════════════════════════
# PARAMÈTRES DE SIMULATION GLOBAUX
# ═══════════════════════════════════════════════════════════════

HORIZON_MONTHS   = 60
HORIZON_QUARTERS = 20
RETAIL_PENETRATION_RATE        = 0.175
CORPORATE_TARGET_COUNT         = 1_500
CORPORATE_VALUE_MIX_TARGET     = 0.50
RETAIL_DEFAULT_RATE_TARGET     = 0.07
CORPORATE_DEFAULT_RATE_TARGET  = 0.14


# ═══════════════════════════════════════════════════════════════
# NIVEAU 0 — MACRO BASELINE (Ornstein-Uhlenbeck)
# ═══════════════════════════════════════════════════════════════

MACRO_LONG_TERM = {
    "taux_directeur_bceao":      0.055,
    "croissance_pib_annualisee": 0.055,
    "inflation_yoy":             0.038,
    "taux_chomage":              0.068,
}
MACRO_MEAN_REVERSION_SPEED = {
    "taux_directeur_bceao":      0.25,
    "croissance_pib_annualisee": 0.30,
    "inflation_yoy":             0.35,
    "taux_chomage":              0.20,
}
MACRO_VOLATILITY = {
    "taux_directeur_bceao":      0.003,
    "croissance_pib_annualisee": 0.008,
    "inflation_yoy":             0.005,
    "taux_chomage":              0.004,
}


# ═══════════════════════════════════════════════════════════════
# NIVEAUX 1-3 — PROFIL CLIENT RETAIL
# ═══════════════════════════════════════════════════════════════

RETAIL_PROFESSION_DISTRIBUTION = {
    "Fonctionnaire": 0.35, "Medecin": 0.08,
    "Commercant": 0.30,    "Autres":  0.27,
}
RETAIL_PROFESSION_STABILITY = {
    "Fonctionnaire": "tres_stable", "Medecin": "stable",
    "Commercant": "faible",         "Autres": "moyen",
}
RETAIL_SIGMA_BY_STABILITY = {
    "tres_stable": 0.30, "stable": 0.45,
    "moyen": 0.60,       "faible": 0.80,
}
RETAIL_REVENU_PARAMS = {
    "Fonctionnaire": {"mean": 350_000,  "std": 80_000,  "min": 150_000},
    "Medecin":       {"mean": 850_000,  "std": 200_000, "min": 400_000},
    "Commercant":    {"mean": 400_000,  "std": 150_000, "min": 100_000},
    "Autres":        {"mean": 280_000,  "std": 100_000, "min": 80_000},
}
RETAIL_COMMERCANT_INFLATION_SENSITIVITY = 6.0

RETAIL_LOAN_TYPES = {"CONSO": 0.50, "EQUIPEMENT": 0.30, "IMMOBILIER": 0.20}
RETAIL_LOAN_PARAMS = {
    "CONSO":      {"amount_mean_log": 13.8, "amount_std_log": 0.8,  "duration_range": (12, 48)},
    "EQUIPEMENT": {"amount_mean_log": 14.8, "amount_std_log": 0.7,  "duration_range": (24, 72)},
    "IMMOBILIER": {"amount_mean_log": 16.2, "amount_std_log": 0.6,  "duration_range": (60, 180)},
}
RETAIL_RATE_PARAMS = {
    "CONSO":      {"mean": 0.165, "std": 0.025},
    "EQUIPEMENT": {"mean": 0.145, "std": 0.020},
    "IMMOBILIER": {"mean": 0.115, "std": 0.015},
}
RETAIL_GUARANTEE_PROBS = {
    "CONSO":      {"sans": 0.40, "caution": 0.40, "nantissement": 0.20},
    "EQUIPEMENT": {"nantissement": 0.60, "caution": 0.25, "sans": 0.15},
    "IMMOBILIER": {"hypotheque": 0.85, "sans": 0.15},
}
RETAIL_COVERAGE_RATIO_PARAMS = {
    "hypotheque":   {"mean": 1.20, "std": 0.15},
    "nantissement": {"mean": 1.10, "std": 0.12},
    "caution":      {"mean": 1.00, "std": 0.10},
    "sans":         {"mean": 0.0,  "std": 0.0},
}
RETAIL_N_RESTRUCTURATIONS_PROBS = {0: 0.82, 1: 0.13, 2: 0.04, 3: 0.01}
RETAIL_MAX_DPD_PREVIOUS_PROBS   = {0: 0.72, 30: 0.16, 60: 0.07, 90: 0.05}

# Encodages — PARAMÈTRES STRUCTURELS (signes imposés par théorie)
RETAIL_DPD_HISTORY_ENCODING = {0: 0.0, 30: 0.4, 60: 0.9, 90: 1.6}
RETAIL_STABILITY_ENCODING = {
    "tres_stable": -0.5, "stable": -0.3, "moyen": 0.0, "faible": +0.3,
}


# ═══════════════════════════════════════════════════════════════
# NIVEAU 4 — PD LATENTE RETAIL
# Signes imposés par théorie, amplitudes calibrées
# ═══════════════════════════════════════════════════════════════

PD_LATENTE_BETA_0            = -3.5   # calibré pour taux cible 7%
PD_LATENTE_BETA_DTI          =  2.5   # signe > 0 (EBA Guidelines)
PD_LATENTE_BETA_RESTRUCT     =  0.8   # signe > 0 (Bâle II IRB)
PD_LATENTE_BETA_DPD_HISTORY  =  1.0   # signe > 0 (CRR Article 178)
PD_LATENTE_BETA_STABILITY    =  1.0   # signe dans encodage
PD_LATENTE_BETA_MACRO_CHOMAGE    =  3.0  # signe > 0 structurel
PD_LATENTE_BETA_MACRO_CROISSANCE = -1.5  # signe < 0 structurel


# ═══════════════════════════════════════════════════════════════
# NIVEAU 5 — SIMULATION DPD RETAIL (Chaîne de Markov)
# ═══════════════════════════════════════════════════════════════

DPD_STATES = [0, 30, 60, 90, -1]

DPD_BASE_TRANSITION_MATRIX = np.array([
    [0.930, 0.060, 0.008, 0.002, 0.000],  # depuis DPD_0
    [0.420, 0.250, 0.225, 0.090, 0.015],  # depuis DPD_30 (dégradation amplifiée)
    [0.200, 0.150, 0.250, 0.340, 0.060],  # depuis DPD_60 (dégradation amplifiée)
    [0.100, 0.080, 0.100, 0.345, 0.375],  # depuis DPD_90+ (sortie vers défaut amplifiée)
    [0.000, 0.000, 0.000, 0.000, 1.000],  # depuis DEFAUT (absorbant)
])

DPD_MACRO_SENSITIVITY_CHOMAGE    =  4.0
DPD_MACRO_SENSITIVITY_CROISSANCE = -2.0
RETAIL_DEFAULT_CONSECUTIVE_MONTHS_DPD90 = 3


# ═══════════════════════════════════════════════════════════════
# NIVEAUX 1-4 CORPORATE
# ═══════════════════════════════════════════════════════════════

CORPORATE_SECTEURS = ["Agriculture", "BTP", "Telecom", "Commerce", "Industrie", "Services"]
CORPORATE_SECTEUR_DISTRIBUTION = {
    "Agriculture": 0.20, "BTP": 0.18, "Telecom": 0.08,
    "Commerce": 0.25,    "Industrie": 0.15, "Services": 0.14,
}
CORPORATE_TAILLE_DISTRIBUTION = {"PME": 0.60, "ETI": 0.30, "Grande": 0.10}

CORPORATE_RATIO_PARAMS = {
    "WC_TA": {
        "Agriculture": {"mean": 0.15, "std": 0.08}, "BTP": {"mean": 0.10, "std": 0.10},
        "Telecom": {"mean": 0.20, "std": 0.07},     "Commerce": {"mean": 0.18, "std": 0.09},
        "Industrie": {"mean": 0.12, "std": 0.08},   "Services": {"mean": 0.22, "std": 0.08},
    },
    "RE_TA": {
        "Agriculture": {"mean": 0.08, "std": 0.06}, "BTP": {"mean": 0.05, "std": 0.07},
        "Telecom": {"mean": 0.15, "std": 0.08},     "Commerce": {"mean": 0.10, "std": 0.07},
        "Industrie": {"mean": 0.09, "std": 0.06},   "Services": {"mean": 0.12, "std": 0.07},
    },
    "EBIT_TA": {
        "Agriculture": {"mean": 0.06, "std": 0.04}, "BTP": {"mean": 0.04, "std": 0.05},
        "Telecom": {"mean": 0.12, "std": 0.05},     "Commerce": {"mean": 0.07, "std": 0.04},
        "Industrie": {"mean": 0.07, "std": 0.04},   "Services": {"mean": 0.09, "std": 0.05},
    },
    "BVE_TL": {
        "Agriculture": {"mean": 0.60, "std": 0.25}, "BTP": {"mean": 0.40, "std": 0.30},
        "Telecom": {"mean": 0.80, "std": 0.25},     "Commerce": {"mean": 0.55, "std": 0.28},
        "Industrie": {"mean": 0.50, "std": 0.27},   "Services": {"mean": 0.70, "std": 0.25},
    },
    "S_TA": {
        "Agriculture": {"mean": 0.80, "std": 0.30}, "BTP": {"mean": 0.90, "std": 0.35},
        "Telecom": {"mean": 1.20, "std": 0.40},     "Commerce": {"mean": 1.50, "std": 0.50},
        "Industrie": {"mean": 1.00, "std": 0.35},   "Services": {"mean": 1.10, "std": 0.40},
    },
}

# Z"-Score Altman 1995 — PARAMÈTRE STRUCTUREL
ALTMAN_Z_COEFFICIENTS = {"WC_TA": 6.56, "RE_TA": 3.26, "EBIT_TA": 6.72, "BVE_TL": 1.05}
ALTMAN_Z_THRESHOLDS   = {"safe": 2.6, "distress": 1.1}

ALTMAN_Z_TO_RATING = [
    (4.0, "AAA"), (3.5, "AA"), (3.0, "A"), (2.6, "BBB"),
    (2.2, "BB"),  (1.8, "B"),  (1.1, "CCC"), (None, "CCC"),
]

CORPORATE_RATING_TO_PD = {
    "AAA": 0.001, "AA": 0.003, "A": 0.007, "BBB": 0.015,
    "BB": 0.035,  "B": 0.080, "CCC": 0.200,
}


# ═══════════════════════════════════════════════════════════════
# NIVEAU 5 CORPORATE — Chaîne de Markov Rating
# ═══════════════════════════════════════════════════════════════

CORPORATE_RATING_STATES = ["AAA", "AA", "A", "BBB", "BB", "B", "CCC", "CCC_D"]

CORPORATE_BASE_TRANSITION_MATRIX = np.array([
    [0.900, 0.075, 0.015, 0.007, 0.002, 0.001, 0.000, 0.000],  # AAA
    [0.020, 0.880, 0.075, 0.015, 0.007, 0.002, 0.001, 0.000],  # AA
    [0.003, 0.025, 0.880, 0.070, 0.015, 0.005, 0.001, 0.001],  # A
    [0.001, 0.004, 0.035, 0.870, 0.070, 0.015, 0.004, 0.001],  # BBB
    [0.000, 0.002, 0.008, 0.050, 0.840, 0.080, 0.015, 0.005],  # BB
    [0.000, 0.001, 0.004, 0.015, 0.070, 0.820, 0.075, 0.015],  # B
    [0.000, 0.000, 0.001, 0.008, 0.020, 0.080, 0.851, 0.040],  # CCC
    [0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 1.000],  # CCC_D (absorbant)
])

CORPORATE_SECTOR_MACRO_SENSITIVITY = {
    "Agriculture": {"croissance_mult": 1.40, "taux_mult": 0.60},
    "BTP":         {"croissance_mult": 1.10, "taux_mult": 1.50},
    "Telecom":     {"croissance_mult": 0.50, "taux_mult": 0.80},
    "Commerce":    {"croissance_mult": 1.00, "taux_mult": 1.00},
    "Industrie":   {"croissance_mult": 1.10, "taux_mult": 1.10},
    "Services":    {"croissance_mult": 1.00, "taux_mult": 1.00},
}

CORPORATE_MACRO_BETA_CROISSANCE = -6.0
CORPORATE_MACRO_BETA_TAUX       =  4.0
CORPORATE_DEFAULT_CONSECUTIVE_QUARTERS = 2

CORPORATE_BFR_UTILISATION_MEAN_REVERT = 0.65
CORPORATE_BFR_UTILISATION_THETA       = 0.35
CORPORATE_BFR_UTILISATION_SIGMA       = 0.15
CORPORATE_BFR_PREDEFAULT_CONVERGENCE  = 0.50


# ═══════════════════════════════════════════════════════════════
# NIVEAUX 2-3 CORPORATE — CRÉDITS
# ═══════════════════════════════════════════════════════════════

CORPORATE_LOAN_TYPES = {"BFR": 0.55, "INVESTISSEMENT": 0.45}
CORPORATE_LOAN_PARAMS = {
    "PME":    {"BFR": {"mean_log": 17.0, "std_log": 0.6}, "INVESTISSEMENT": {"mean_log": 17.5, "std_log": 0.7}},
    "ETI":    {"BFR": {"mean_log": 17.8, "std_log": 0.5}, "INVESTISSEMENT": {"mean_log": 18.3, "std_log": 0.6}},
    "Grande": {"BFR": {"mean_log": 18.8, "std_log": 0.5}, "INVESTISSEMENT": {"mean_log": 19.3, "std_log": 0.5}},
}
CORPORATE_RATE_PARAMS = {
    "BFR":            {"mean": 0.095, "std": 0.015},
    "INVESTISSEMENT": {"mean": 0.085, "std": 0.012},
}
CORPORATE_GUARANTEE_PROBS = {
    "BFR":            {"nantissement": 0.55, "caution": 0.30, "sans": 0.15},
    "INVESTISSEMENT": {"hypotheque": 0.45, "nantissement": 0.35, "caution": 0.15, "sans": 0.05},
}
CORPORATE_COVERAGE_RATIO_PARAMS = {
    "hypotheque":   {"mean": 1.30, "std": 0.20},
    "nantissement": {"mean": 1.15, "std": 0.15},
    "caution":      {"mean": 1.05, "std": 0.10},
    "sans":         {"mean": 0.00, "std": 0.00},
}


# ═══════════════════════════════════════════════════════════════
# NIVEAU 7 — RECOVERY / LGD / EAD
# ═══════════════════════════════════════════════════════════════

RECOVERY_RATE_BETA_PARAMS = {
    "hypotheque":   (6.0, 2.5),
    "nantissement": (4.0, 3.0),
    "caution":      (3.0, 3.5),
    "sans":         (2.0, 5.0),
}
RECOVERY_MONTHS_PARAMS = {
    "hypotheque":   {"mean": 18, "std": 6},
    "nantissement": {"mean": 12, "std": 4},
    "caution":      {"mean": 9,  "std": 3},
    "sans":         {"mean": 24, "std": 8},
}
WORKOUT_COST_RATE_PARAMS = {"mean": 0.08, "std": 0.02}


# ═══════════════════════════════════════════════════════════════
# PARAMÈTRES DE RENTABILITÉ (Phase 7)
# ═══════════════════════════════════════════════════════════════

FUNDING_COST_SPREAD_BPS = 150
RISK_FREE_RATE          = 0.055
COST_OF_EQUITY          = 0.130
OPERATIONAL_COST_RATE = {
    "CONSO": 0.025, "EQUIPEMENT": 0.020, "IMMOBILIER": 0.015,
    "BFR": 0.018,   "INVESTISSEMENT": 0.015,
}


# ═══════════════════════════════════════════════════════════════
# PROFILS DE CALIBRATION
# ═══════════════════════════════════════════════════════════════

CALIBRATION_PROFILES = {
    "Retail_Baseline":    {"default_rate_target": 0.07},
    "Retail_Conservative":{"default_rate_target": 0.05},
    "Corporate_SME":      {"default_rate_target": 0.14},
    "Corporate_Large":    {"default_rate_target": 0.08},
}
ACTIVE_RETAIL_PROFILE    = "Retail_Baseline"
ACTIVE_CORPORATE_PROFILE = "Corporate_SME"


# ═══════════════════════════════════════════════════════════════
# DÉFINITIONS RÉGLEMENTAIRES
# ═══════════════════════════════════════════════════════════════

DEFAULT_DEFINITION = {
    "retail": {
        "rule": "3 mois consécutifs en DPD_90+",
        "reference": "CRR Article 178 / EBA GL 2017/06",
    },
    "corporate": {
        "rule": "2 trimestres consécutifs en CCC_D",
        "reference": "Proxy modélisation — critère subjectif EBA non modélisé",
        "limitation": "Forbearance, faillite, décès non modélisés (simplification MVP)",
    },
}
