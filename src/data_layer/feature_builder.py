"""
feature_builder.py — Feature Builder avec provenance et confidence
==================================================================

Fusionne toutes les sources et produit des features compatibles
avec le Feature Store Global et les engines Phase 3.

Chaque feature produite porte :
  source      : document / core_banking / externe / dérivée
  confidence  : score de fiabilité [0-1]
  transformation : règle appliquée (ex: "mensualité / revenu")
  timestamp   : horodatage

Feature Store Global = comportemental + documentaire + externe
"""

from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass
class FeatureWithProvenance:
    """Une feature avec sa traçabilité complète."""
    name:           str
    value:          float
    source:         str       # "core_banking" | "document" | "external" | "derived"
    source_detail:  str       # ex: "bulletin_salaire_001.pdf"
    transformation: str       # ex: "mensualité / revenu mensuel"
    confidence:     float     # [0-1]
    timestamp:      str = field(default_factory=lambda: datetime.now().isoformat())
    validated_by:   str = "VerificationAgent"


def _get_feature_cols():
    """Charge les colonnes depuis data_split."""
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    try:
        from credit_risk_models.data_split import RETAIL_FEATURE_COLS, CORPORATE_FEATURE_COLS
        return RETAIL_FEATURE_COLS, CORPORATE_FEATURE_COLS
    except ImportError:
        return [], []


class FeatureBuilder:
    """Construit le vecteur de features final avec provenance complète.

    Sources fusionnées :
      1. Core Banking (Feature Store Phase 2) — priorité de base
      2. Documents clients (Phase 9 OCR) — mise à jour
      3. Données externes (providers simulés) — enrichissement
    """

    def build(
        self,
        segment:          str,
        base_features:    dict | None = None,
        verified_features: dict | None = None,
        external_data:    dict | None = None,
        loan_request:     dict | None = None,
        ocr_confidence:   float = 1.0,
    ) -> tuple[pd.DataFrame, list[FeatureWithProvenance]]:
        """Construit le DataFrame de features + liste de provenance.

        Parameters
        ----------
        segment           : "RETAIL" | "CORPORATE"
        base_features     : Feature Store (core banking)
        verified_features : features validées par VerificationAgent
        external_data     : données providers externes
        loan_request      : {montant_xof, duree_mois, taux, type_garantie}
        ocr_confidence    : confiance OCR moyenne des documents

        Returns
        -------
        (DataFrame 1 ligne pour les engines, list[FeatureWithProvenance])
        """
        RETAIL_COLS, CORP_COLS = _get_feature_cols()
        target_cols = RETAIL_COLS if segment == "RETAIL" else CORP_COLS

        features     = {}   # {nom: valeur}
        provenance   = []   # list[FeatureWithProvenance]
        ts           = datetime.now().isoformat()

        # 1. Core Banking (base)
        if base_features:
            for k, v in base_features.items():
                if isinstance(v, (int, float)) and not np.isnan(v):
                    features[k] = v
                    if k in target_cols:
                        provenance.append(FeatureWithProvenance(
                            name=k, value=float(v),
                            source="core_banking", source_detail="feature_store_phase2",
                            transformation="direct", confidence=0.95, timestamp=ts,
                        ))

        # 2. Données externes
        if external_data:
            ext_mapping = {
                "macro_taux_directeur": ("macro_taux_directeur", "SimulatedBCEAO"),
                "macro_inflation":       ("macro_inflation",       "SimulatedBCEAO"),
                "macro_croissance_pib":  ("macro_croissance",      "SimulatedBCEAO"),
                "macro_taux_chomage":    ("macro_chomage",         "SimulatedBCEAO"),
            }
            for ext_k, (feat_k, provider) in ext_mapping.items():
                if ext_k in external_data and feat_k in target_cols:
                    v = float(external_data[ext_k])
                    features[feat_k] = v
                    provenance.append(FeatureWithProvenance(
                        name=feat_k, value=v,
                        source="external", source_detail=provider,
                        transformation="direct", confidence=0.80, timestamp=ts,
                    ))

        # 3. Documents (priorité haute sur core banking)
        if verified_features:
            doc_mapping = self._get_doc_mapping(segment)
            for doc_feat, (engine_feat, transfo) in doc_mapping.items():
                if doc_feat in verified_features and engine_feat in target_cols:
                    raw_val = verified_features[doc_feat]
                    if isinstance(raw_val, (int, float)) and not np.isnan(float(raw_val)):
                        v = float(raw_val)
                        features[engine_feat] = v
                        provenance.append(FeatureWithProvenance(
                            name=engine_feat, value=v,
                            source="document", source_detail="verified_by_agent",
                            transformation=transfo, confidence=ocr_confidence * 0.95,
                            timestamp=ts, validated_by="VerificationAgent",
                        ))

        # 4. Demande de prêt
        if loan_request:
            loan_mapping = {
                "montant_xof": "credit_amount_xof",
                "duree_mois":  "duration_months",
                "taux":        "annual_rate",
            }
            for lr_k, feat_k in loan_mapping.items():
                if lr_k in loan_request and feat_k in target_cols:
                    v = float(loan_request[lr_k])
                    features[feat_k] = v
                    provenance.append(FeatureWithProvenance(
                        name=feat_k, value=v,
                        source="loan_request", source_detail="credit_application",
                        transformation="direct", confidence=1.0, timestamp=ts,
                    ))

        # 5. Features dérivées
        self._compute_derived(features, segment, loan_request)
        for feat_k in ["dti", "monthly_payment_xof", "z_score"]:
            if feat_k in features and feat_k in target_cols:
                already = any(p.name == feat_k for p in provenance)
                if not already:
                    provenance.append(FeatureWithProvenance(
                        name=feat_k, value=float(features[feat_k]),
                        source="derived", source_detail="feature_builder",
                        transformation=self._derive_description(feat_k),
                        confidence=0.90, timestamp=ts,
                    ))

        # 6. Aligner sur target_cols — valeurs par défaut pour manquants
        defaults = self._default_values(segment)
        row = {}
        for col in target_cols:
            val = features.get(col, defaults.get(col, 0.0))
            if isinstance(val, bool):
                val = float(val)
            elif not isinstance(val, (int, float)):
                val = 0.0
            if np.isnan(val) or np.isinf(val):
                val = defaults.get(col, 0.0)
            row[col] = float(val)

        return pd.DataFrame([row]), provenance

    def _get_doc_mapping(self, segment: str) -> dict:
        """Mapping : feature documentaire → feature engine + description."""
        if segment == "RETAIL":
            return {
                "revenu_mensuel_xof":  ("revenu_mensuel_xof", "salaire net extrait OCR"),
                "salaire_brut_xof":    ("salaire_brut_xof",   "salaire brut extrait OCR"),
                "dti":                 ("dti",                 "mensualité / revenu"),
                "solde_bancaire_xof":  ("solde_bancaire_xof", "solde final extrait OCR"),
                "garantie_type_score": ("garantie_type_score", "type garantie encodé"),
            }
        return {
            "ebit_ta":              ("ebit_ta",    "EBIT / Total Actif"),
            "s_ta":                 ("s_ta",       "CA / Total Actif"),
            "bve_tl":               ("bve_tl",     "Capitaux Propres / Dettes LT"),
            "z_score":              ("z_score",    "Altman Z-Score"),
            "chiffre_affaires_xof": ("chiffre_affaires_xof", "CA extrait OCR"),
        }

    def _compute_derived(self, features: dict, segment: str, loan_request: dict | None) -> None:
        """Calcule les features dérivées manquantes."""
        # DTI si revenu et mensualité disponibles
        rev = features.get("revenu_mensuel_xof", 0)
        pay = features.get("monthly_payment_xof", 0)
        if rev > 0 and pay > 0 and "dti" not in features:
            features["dti"] = pay / rev

        # Mensualité depuis la demande de prêt
        montant = features.get("credit_amount_xof", 0)
        duree   = features.get("duration_months", 12)
        taux    = features.get("annual_rate", 0.145)
        if montant > 0 and duree > 0 and features.get("monthly_payment_xof", 0) == 0:
            r = taux / 12
            if r > 0:
                pay_calc = montant * r / (1 - (1 + r) ** (-duree))
            else:
                pay_calc = montant / duree
            features["monthly_payment_xof"] = pay_calc
            if rev > 0 and "dti" not in features:
                features["dti"] = pay_calc / rev

        # Z-Score Corporate
        if segment == "CORPORATE" and "z_score" not in features:
            z = (
                1.2 * features.get("wc_ta", 0.15)
                + 1.4 * features.get("re_ta", 0.08)
                + 3.3 * features.get("ebit_ta", 0.10)
                + 0.6 * features.get("bve_tl", 1.20)
                + features.get("s_ta", 0.70)
            )
            features["z_score"] = z

    @staticmethod
    def _derive_description(feat: str) -> str:
        descs = {
            "dti":                 "mensualité / revenu mensuel",
            "monthly_payment_xof": "annuité constante (montant × taux / (1-(1+r)^-n))",
            "z_score":             "Altman Z = 1.2×WC/TA + 1.4×RE/TA + 3.3×EBIT/TA + 0.6×BVE/TL + S/TA",
        }
        return descs.get(feat, "derived")

    @staticmethod
    def _default_values(segment: str) -> dict:
        if segment == "RETAIL":
            return {
                "credit_amount_xof": 1_000_000, "duration_months": 24,
                "annual_rate": 0.145, "monthly_payment_xof": 50_000,
                "dti": 0.35, "ratio_couverture": 0.8,
                "revenu_mensuel_xof": 350_000, "stabilite_profil": 2.0,
                "garantie_type_score": 1.0, "loan_conso": 1.0,
                "macro_inflation": 0.032, "macro_croissance": 0.042,
                "macro_taux_directeur": 0.055, "macro_chomage": 0.071,
            }
        return {
            "credit_amount_xof": 50_000_000, "duration_months": 36,
            "annual_rate": 0.110, "ratio_couverture": 1.0,
            "z_score": 3.0, "wc_ta": 0.15, "re_ta": 0.08,
            "ebit_ta": 0.10, "s_ta": 0.70, "bve_tl": 1.20,
            "macro_inflation": 0.032, "macro_croissance": 0.042,
            "macro_taux_directeur": 0.055, "macro_chomage": 0.071,
        }
