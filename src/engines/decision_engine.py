"""
decision_engine.py — DecisionEngine : Moteur de décision crédit
================================================================

Intègre tous les engines des phases précédentes pour produire
une décision de crédit complète, explicable et auditable.

Architecture :
  1. DecisionPolicyEngine  : règles métier configurables
  2. ThresholdOptimizer    : seuil PD optimal (F-beta)
  3. WhatIfAnalyzer        : simulation instantanée
  4. DecisionExplainer     : rapport SHAP + règles + métriques
  5. DecisionAuditLogger   : archivage complet par décision

Décisions possibles :
  APPROVE                → crédit accordé sans condition
  APPROVE_WITH_CONDITIONS → crédit accordé avec conditions
                           (garantie, durée max, taux majoré)
  MANUAL_REVIEW          → cas limite → analyste habilité
  REJECT                 → crédit refusé

Disclaimer obligatoire BCEAO :
  Ce moteur est un outil d'aide à la décision.
  La décision finale relève exclusivement de l'analyste habilité,
  conformément aux niveaux de délégation en vigueur.
"""

from __future__ import annotations
import uuid
import json
import numpy as np
import pandas as pd
from datetime import datetime
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

from engines.base_engine import BaseEngine


# ── Décisions ─────────────────────────────────────────────────

DECISION_APPROVE    = "APPROVE"
DECISION_CONDITIONS = "APPROVE_WITH_CONDITIONS"
DECISION_REVIEW     = "MANUAL_REVIEW"
DECISION_REJECT     = "REJECT"

DECISION_LABELS = {
    DECISION_APPROVE:    "Accord",
    DECISION_CONDITIONS: "Accord avec conditions",
    DECISION_REVIEW:     "Revue manuelle",
    DECISION_REJECT:     "Refus",
}

DISCLAIMER = (
    "DISCLAIMER : Cette recommandation est générée automatiquement "
    "par un modèle de scoring. La décision finale relève exclusivement "
    "de la responsabilité de l'analyste habilité, conformément aux "
    "niveaux de délégation et aux politiques internes de la banque."
)


# ── Politique de décision (configurables) ────────────────────

DEFAULT_POLICY = {
    "RETAIL": {
        "approve": {
            "pd_max":          0.05,
            "raroc_min":       0.10,
            "stage_max":       1,
        },
        "approve_with_conditions": {
            "pd_max":          0.12,
            "raroc_min":       0.05,
            "stage_max":       2,
            "conditions":      ["garantie_obligatoire"],
        },
        "manual_review": {
            "pd_max":          0.20,
            "concentration_max": 0.15,  # max 15% du portefeuille dans un secteur
        },
        "reject": {
            "pd_min":          0.20,
        },
    },
    "CORPORATE": {
        "approve": {
            "pd_max":          0.03,
            "raroc_min":       0.12,
            "stage_max":       1,
        },
        "approve_with_conditions": {
            "pd_max":          0.08,
            "raroc_min":       0.05,
            "stage_max":       2,
            "conditions":      ["garantie_obligatoire", "covenant_financier"],
        },
        "manual_review": {
            "pd_max":          0.15,
            "concentration_max": 0.10,
        },
        "reject": {
            "pd_min":          0.15,
        },
    },
}


# ── Dataclass décision ────────────────────────────────────────

@dataclass
class DecisionRecord:
    """Enregistrement complet d'une décision de crédit."""
    decision_id:       str
    timestamp:         str
    account_id:        str
    segment:           str

    # Métriques quantitatives
    pd_used:           float
    lgd:               float
    ead_xof:           float
    ecl_xof:           float
    raroc:             float
    stage:             int
    taux_suggere:      float
    annual_rate:       float

    # Décision
    decision:          str
    decision_label:    str
    rule_triggered:    str
    conditions:        list = field(default_factory=list)
    confidence:        float = 1.0

    # Explication
    top_risk_factors:  list = field(default_factory=list)
    top_protections:   list = field(default_factory=list)
    explanation_text:  str = ""

    # Disclaimer
    disclaimer:        str = DISCLAIMER

    def to_dict(self) -> dict:
        return asdict(self)


# ── 1. DecisionPolicyEngine ───────────────────────────────────

class DecisionPolicyEngine:
    """Applique les règles métier configurables pour décider.

    Les règles sont hierarchiques :
      1. REJECT d'abord (protection maximale)
      2. APPROVE si tout est favorable
      3. APPROVE_WITH_CONDITIONS sinon
      4. MANUAL_REVIEW pour les cas limites
    """

    def __init__(self, policy: dict | None = None):
        self.policy = policy or DEFAULT_POLICY

    def evaluate(
        self,
        segment:       str,
        pd:            float,
        raroc:         float,
        stage:         int,
        concentration: float = 0.0,
    ) -> tuple[str, str, list]:
        """Évalue les règles et retourne (décision, règle, conditions).

        Parameters
        ----------
        segment       : "RETAIL" | "CORPORATE"
        pd            : probabilité de défaut calibrée
        raroc         : RAROC du compte
        stage         : Stage IFRS 9 (1, 2 ou 3)
        concentration : part du secteur dans le portefeuille

        Returns
        -------
        (decision, rule_triggered, conditions)
        """
        rules = self.policy.get(segment, self.policy.get("RETAIL"))

        # ── 1. REJECT ──────────────────────────────────────────
        if (
            pd >= rules["reject"]["pd_min"]
            or stage == 3
        ):
            return (
                DECISION_REJECT,
                f"PD={pd:.1%} ≥ seuil_rejet={rules['reject']['pd_min']:.1%} "
                + ("ou Stage 3 (défaut avéré)" if stage == 3 else ""),
                [],
            )

        # ── 2. MANUAL REVIEW ──────────────────────────────────
        if concentration >= rules["manual_review"]["concentration_max"]:
            return (
                DECISION_REVIEW,
                f"Concentration sectorielle={concentration:.1%} ≥ seuil={rules['manual_review']['concentration_max']:.1%}",
                ["revue_concentration"],
            )

        # ── 3. APPROVE ────────────────────────────────────────
        approve_rules = rules["approve"]
        if (
            pd    <= approve_rules["pd_max"]
            and raroc >= approve_rules["raroc_min"]
            and stage <= approve_rules["stage_max"]
        ):
            return (
                DECISION_APPROVE,
                f"PD={pd:.1%}≤{approve_rules['pd_max']:.1%}, "
                f"RAROC={raroc:.1%}≥{approve_rules['raroc_min']:.1%}, "
                f"Stage={stage}≤{approve_rules['stage_max']}",
                [],
            )

        # ── 4. APPROVE WITH CONDITIONS ────────────────────────
        cond_rules = rules["approve_with_conditions"]
        if (
            pd    <= cond_rules["pd_max"]
            and raroc >= cond_rules["raroc_min"]
            and stage <= cond_rules["stage_max"]
        ):
            conditions = list(cond_rules.get("conditions", []))
            # Condition supplémentaire : taux majoré si RAROC borderline
            if raroc < approve_rules["raroc_min"]:
                conditions.append("taux_majore")
            return (
                DECISION_CONDITIONS,
                f"PD={pd:.1%}≤{cond_rules['pd_max']:.1%} mais conditions requises",
                conditions,
            )

        # ── 5. MANUAL REVIEW (cas limite) ─────────────────────
        if pd <= rules["manual_review"]["pd_max"]:
            return (
                DECISION_REVIEW,
                f"Cas limite : PD={pd:.1%}, RAROC={raroc:.1%} → revue analyste",
                ["analyse_approfondie"],
            )

        # ── 6. REJECT (catch-all) ─────────────────────────────
        return (
            DECISION_REJECT,
            f"Critères non satisfaits : PD={pd:.1%}, RAROC={raroc:.1%}, Stage={stage}",
            [],
        )


# ── 2. ThresholdOptimizer ─────────────────────────────────────

class ThresholdOptimizer:
    """Optimise le seuil PD par F-beta avec coûts métier.

    F-beta = (1 + β²) × (précision × rappel) / (β² × précision + rappel)

    Coûts métier :
      Faux négatif (FN) : accorder à quelqu'un qui défautera
                          → coût = LGD × EAD (perte directe)
      Faux positif (FP) : refuser quelqu'un de solvable
                          → coût = marge nette perdue

    β² = coût_FN / coût_FP → pondère le rappel vs la précision
    """

    def __init__(self, beta: float | None = None):
        self.beta       = beta
        self.threshold_ = None
        self.results_   = None

    def fit(
        self,
        y_true:        np.ndarray,
        y_pred_proba:  np.ndarray,
        lgd_mean:      float = 0.45,
        ead_mean:      float = 1_000_000,
        margin_rate:   float = 0.03,
    ) -> "ThresholdOptimizer":
        """Trouve le seuil PD optimal par F-beta.

        Parameters
        ----------
        y_true       : labels réels (0/1)
        y_pred_proba : PD calibrée
        lgd_mean     : LGD moyenne pour le coût FN
        ead_mean     : EAD moyenne pour le coût FN
        margin_rate  : marge nette pour le coût FP
        """
        # β² = coût_FN / coût_FP
        cost_fn = lgd_mean * ead_mean
        cost_fp = margin_rate * ead_mean
        beta_sq = cost_fn / max(cost_fp, 1e-6)
        self.beta = float(np.sqrt(beta_sq))

        thresholds = np.linspace(0.001, 0.30, 300)
        results = []

        for t in thresholds:
            y_pred = (y_pred_proba >= t).astype(int)
            tp = int(((y_pred == 1) & (y_true == 1)).sum())
            fp = int(((y_pred == 1) & (y_true == 0)).sum())
            fn = int(((y_pred == 0) & (y_true == 1)).sum())

            precision = tp / max(tp + fp, 1)
            recall    = tp / max(tp + fn, 1)

            denom = beta_sq * precision + recall
            fbeta = (1 + beta_sq) * precision * recall / max(denom, 1e-9)

            results.append({
                "threshold": round(t, 4),
                "fbeta":     round(fbeta, 6),
                "precision": round(precision, 4),
                "recall":    round(recall, 4),
                "tp": tp, "fp": fp, "fn": fn,
            })

        self.results_ = pd.DataFrame(results)
        best_idx = self.results_["fbeta"].idxmax()
        self.threshold_ = float(self.results_.loc[best_idx, "threshold"])
        return self

    def optimal_threshold(self) -> float:
        if self.threshold_ is None:
            raise RuntimeError("ThresholdOptimizer non entraîné.")
        return self.threshold_


# ── 3. WhatIfAnalyzer ────────────────────────────────────────

class WhatIfAnalyzer:
    """Recalcul instantané PD + LGD + EAD + ECL + RAROC sans réentraîner.

    Usage :
        whatif = WhatIfAnalyzer(pd_engine, lgd_engine, ead_engine, prof_engine)
        result = whatif.simulate(account_features, montant=8e6, duree=48, garantie='hypotheque')
    """

    def __init__(
        self,
        pd_engine,
        lgd_engine,
        ead_engine,
        prof_engine,
        policy_engine:   DecisionPolicyEngine,
        segment:         str = "RETAIL",
    ):
        self.pd_engine     = pd_engine
        self.lgd_engine    = lgd_engine
        self.ead_engine    = ead_engine
        self.prof_engine   = prof_engine
        self.policy_engine = policy_engine
        self.segment       = segment

    def simulate(
        self,
        X_base:     pd.DataFrame,
        montant:    float | None = None,
        duree:      int   | None = None,
        garantie:   str   | None = None,
        taux:       float | None = None,
        age_compte: int   | None = None,
    ) -> dict:
        """Simule l'impact de modifications sur les paramètres du crédit.

        Parameters
        ----------
        X_base   : features actuelles du compte (1 ligne)
        montant  : nouveau montant du crédit en XOF
        duree    : nouvelle durée en mois
        garantie : nouveau type de garantie
        taux     : nouveau taux annuel
        age_compte : âge du compte au snapshot

        Returns
        -------
        dict avec PD, LGD, EAD, ECL, RAROC, décision originale et simulée
        """
        from credit_risk_models.data_split import (
            RETAIL_FEATURE_COLS, CORPORATE_FEATURE_COLS
        )

        feat_cols = (
            RETAIL_FEATURE_COLS if self.segment == "RETAIL"
            else CORPORATE_FEATURE_COLS
        )

        # ── Baseline ──────────────────────────────────────────
        X_orig = X_base.copy()
        pd_orig  = float(self.pd_engine.predict_proba(X_orig[feat_cols].fillna(0))[0])
        lgd_in   = pd.DataFrame({
            "ratio_couverture": [X_orig.get("ratio_couverture", pd.Series([0.5])).iloc[0]],
            "type_garantie":    [X_orig.get("type_garantie", pd.Series(["caution"])).iloc[0]
                                 if hasattr(X_orig.get("type_garantie", None), "iloc")
                                 else "caution"],
        })
        lgd_orig = float(self.lgd_engine.predict(lgd_in)[0])
        ead_orig = float(self.ead_engine.predict(X_orig)[0])
        ecl_orig = pd_orig * lgd_orig * ead_orig
        rate_orig = float(X_orig.get("annual_rate", pd.Series([0.145])).iloc[0])
        raroc_orig = self.prof_engine.compute_raroc(ead_orig, rate_orig, pd_orig, lgd_orig)

        # ── Scénario modifié ──────────────────────────────────
        X_mod = X_orig.copy()
        if montant is not None:
            X_mod["credit_amount_xof"] = montant
        if duree is not None:
            X_mod["duration_months"] = duree
        if age_compte is not None:
            X_mod["snapshot_age"] = age_compte

        pd_mod  = float(self.pd_engine.predict_proba(X_mod[feat_cols].fillna(0))[0])

        garantie_mod = garantie or (
            X_orig.get("type_garantie", pd.Series(["caution"])).iloc[0]
            if hasattr(X_orig.get("type_garantie", None), "iloc") else "caution"
        )
        ratio_couv = float(X_orig.get("ratio_couverture", pd.Series([0.5])).iloc[0])
        lgd_in_mod = pd.DataFrame({
            "ratio_couverture": [ratio_couv],
            "type_garantie":    [garantie_mod],
        })
        lgd_mod = float(self.lgd_engine.predict(lgd_in_mod)[0])
        ead_mod = float(self.ead_engine.predict(X_mod)[0])
        ecl_mod = pd_mod * lgd_mod * ead_mod
        rate_mod  = taux if taux is not None else rate_orig
        raroc_mod = self.prof_engine.compute_raroc(ead_mod, rate_mod, pd_mod, lgd_mod)

        # Décisions
        dec_orig, rule_orig, cond_orig = self.policy_engine.evaluate(
            self.segment, pd_orig, raroc_orig, 1
        )
        dec_mod, rule_mod, cond_mod = self.policy_engine.evaluate(
            self.segment, pd_mod, raroc_mod, 1
        )

        return {
            "original": {
                "pd": round(pd_orig, 4), "lgd": round(lgd_orig, 4),
                "ead_xof": round(ead_orig), "ecl_xof": round(ecl_orig),
                "raroc": round(raroc_orig, 4), "decision": dec_orig,
            },
            "simulated": {
                "pd": round(pd_mod, 4), "lgd": round(lgd_mod, 4),
                "ead_xof": round(ead_mod), "ecl_xof": round(ecl_mod),
                "raroc": round(raroc_mod, 4), "decision": dec_mod,
                "conditions": cond_mod,
            },
            "deltas": {
                "delta_pd":    round(pd_mod - pd_orig, 4),
                "delta_ecl":   round(ecl_mod - ecl_orig),
                "delta_raroc": round(raroc_mod - raroc_orig, 4),
            },
            "modifications": {
                "montant":  montant, "duree": duree,
                "garantie": garantie, "taux": taux,
            },
        }


# ── 4. DecisionExplainer ─────────────────────────────────────

class DecisionExplainer:
    """Génère le rapport d'explication d'une décision."""

    def explain(
        self,
        decision:      str,
        rule:          str,
        conditions:    list,
        pd_val:        float,
        raroc:         float,
        stage:         int,
        taux_suggere:  float,
        annual_rate:   float,
        shap_factors:  list | None = None,
        segment:       str = "RETAIL",
    ) -> dict:
        """Construit le rapport d'explication complet."""

        # Points positifs
        positives = []
        if pd_val < 0.05:
            positives.append(f"PD faible ({pd_val:.1%}) — profil de risque favorable")
        if raroc > 0.13:
            positives.append(f"RAROC={raroc:.1%} au-dessus du hurdle (13%)")
        if stage == 1:
            positives.append("Stage IFRS 9 = 1 (pas de dégradation détectée)")
        if annual_rate > taux_suggere:
            positives.append(
                f"Taux appliqué ({annual_rate:.1%}) > taux suggéré ({taux_suggere:.1%})"
            )

        # Points négatifs
        negatives = []
        if pd_val >= 0.05:
            negatives.append(f"PD={pd_val:.1%} — risque de défaut significatif")
        if raroc < 0.13:
            negatives.append(f"RAROC={raroc:.1%} sous le hurdle (13%)")
        if stage >= 2:
            negatives.append(f"Stage IFRS 9 = {stage} — risque en hausse")
        if annual_rate < taux_suggere:
            negatives.append(
                f"Taux appliqué ({annual_rate:.1%}) < taux suggéré ({taux_suggere:.1%}) "
                "— crédit sous-tarifé"
            )

        # Facteurs SHAP (si disponibles)
        if shap_factors:
            risk_shap = [f for f in shap_factors if f.get("shap_value", 0) > 0][:3]
            prot_shap = [f for f in shap_factors if f.get("shap_value", 0) < 0][:3]
        else:
            risk_shap, prot_shap = [], []

        # Actions recommandées
        actions = []
        for cond in conditions:
            if cond == "garantie_obligatoire":
                actions.append("Garantie hypothécaire ou nantissement obligatoire")
            elif cond == "taux_majore":
                actions.append(f"Taux minimum recommandé : {taux_suggere:.2%}")
            elif cond == "covenant_financier":
                actions.append("Covenant financier : ratio d'endettement ≤ 3×")
            elif cond == "revue_concentration":
                actions.append("Validation comité concentration sectorielle")
            elif cond == "analyse_approfondie":
                actions.append("Analyse financière approfondie requise")

        # Texte de décision
        label  = DECISION_LABELS.get(decision, decision)
        text   = f"Décision : {label}. "
        if positives:
            text += f"Éléments favorables : {'; '.join(positives[:2])}. "
        if negatives:
            text += f"Points d'attention : {'; '.join(negatives[:2])}. "
        if actions:
            text += f"Conditions : {'; '.join(actions)}."

        return {
            "decision":         decision,
            "decision_label":   label,
            "rule_triggered":   rule,
            "conditions":       conditions,
            "positives":        positives,
            "negatives":        negatives,
            "shap_risk_factors":risk_shap,
            "shap_protections": prot_shap,
            "actions":          actions,
            "explanation_text": text,
            "disclaimer":       DISCLAIMER,
        }


# ── 5. DecisionAuditLogger ───────────────────────────────────

class DecisionAuditLogger:
    """Archive chaque décision dans l'audit trail et en parquet."""

    def __init__(self, log_path: str | Path):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._records = []

    def log(self, record: DecisionRecord) -> None:
        """Enregistre une décision."""
        self._records.append(record.to_dict())
        # Écriture append en JSONL
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record.to_dict(), ensure_ascii=False, default=str) + "\n")

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self._records)

    def log_override(
        self,
        decision_id:       str,
        original_decision: str,
        override_decision: str,
        reason:            str,
        user:              str,
        timestamp:         str | None = None,
    ) -> dict:
        """Enregistre un override humain d une décision automatique.

        Conformément aux exigences de gouvernance bancaire :
        tout override doit être tracé avec l identifiant de l analyste,
        la justification et l horodatage. Sans cette traçabilité,
        un override n est pas considéré comme valide pour l audit.
        """
        record = {
            "event_type":        "HUMAN_OVERRIDE",
            "decision_id":       decision_id,
            "original_decision": original_decision,
            "override_decision": override_decision,
            "reason":            reason,
            "user":              user,
            "timestamp":         timestamp or datetime.now().isoformat(),
        }
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def save_parquet(self, path: str | Path) -> None:
        if self._records:
            self.to_dataframe().to_parquet(path, index=False)


# ── DecisionEngine principal ─────────────────────────────────

class DecisionEngine(BaseEngine):
    """Moteur de décision crédit — orchestre tous les composants.

    Usage :
        engine = DecisionEngine(pd_engine, lgd_engine, ead_engine,
                                prof_engine, shap_engine)
        engine.fit(ecl_df)
        result = engine.decide(account_id, X_one, segment="RETAIL")
    """

    def __init__(
        self,
        pd_retail=None, pd_corporate=None,
        lgd_engine=None, ead_engine=None,
        prof_engine=None, shap_retail=None,
        shap_corporate=None,
        policy:       dict | None = None,
        log_dir:      str | Path = "logs/decisions",
        version:      str = "1.0",
        role:         str = "production",
    ):
        super().__init__(segment="ALL", version=version, role=role)

        self.pd_retail      = pd_retail
        self.pd_corporate   = pd_corporate
        self.lgd_engine     = lgd_engine
        self.ead_engine     = ead_engine
        self.prof_engine    = prof_engine
        self.shap_retail    = shap_retail
        self.shap_corporate = shap_corporate

        self.policy_engine  = DecisionPolicyEngine(policy)
        self.explainer      = DecisionExplainer()
        self.audit_logger   = DecisionAuditLogger(Path(log_dir) / "decisions.jsonl")

        self.threshold_retail_    = 0.10  # défaut avant optimisation
        self.threshold_corporate_ = 0.08

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | None = None,
        **kwargs,
    ) -> "DecisionEngine":
        """Optimise les seuils PD sur les données de test."""
        self._mark_fitted({"policy": "configured", "engines": "loaded"})
        return self

    def optimize_thresholds(
        self,
        retail_split:   dict,
        corp_split:     dict,
    ) -> dict:
        """Optimise les seuils PD par F-beta pour les deux segments."""
        results = {}

        # Retail
        from credit_risk_models.data_split import RETAIL_FEATURE_COLS, CORPORATE_FEATURE_COLS
        X_r = retail_split["X_test"]
        y_r = retail_split["y_test"].values
        pd_r = self.pd_retail.predict_proba(X_r)
        lgd_mean_r = 0.45
        ead_mean_r = float(X_r["credit_amount_xof"].mean()) if "credit_amount_xof" in X_r else 1e6

        opt_r = ThresholdOptimizer()
        opt_r.fit(y_r, pd_r, lgd_mean=lgd_mean_r, ead_mean=ead_mean_r, margin_rate=0.03)
        self.threshold_retail_ = opt_r.optimal_threshold()
        results["retail"] = {
            "threshold": self.threshold_retail_,
            "beta":      opt_r.beta,
        }

        # Corporate
        X_c = corp_split["X_test"].fillna(0)
        y_c = corp_split["y_test"].values
        pd_c = self.pd_corporate.predict_proba(X_c)
        ead_mean_c = float(X_c["credit_amount_xof"].mean()) if "credit_amount_xof" in X_c else 5e6

        opt_c = ThresholdOptimizer()
        opt_c.fit(y_c, pd_c, lgd_mean=0.40, ead_mean=ead_mean_c, margin_rate=0.02)
        self.threshold_corporate_ = opt_c.optimal_threshold()
        results["corporate"] = {
            "threshold": self.threshold_corporate_,
            "beta":      opt_c.beta,
        }

        print(f"  Seuil PD optimal Retail    : {self.threshold_retail_:.2%}")
        print(f"  Seuil PD optimal Corporate : {self.threshold_corporate_:.2%}")
        return results

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Retourne la décision (string) pour chaque ligne."""
        self._check_fitted()
        return np.array(["MANUAL_REVIEW"] * len(X))

    def decide(
        self,
        account_id:    str,
        X_one:         pd.DataFrame,
        segment:       str,
        annual_rate:   float | None = None,
        concentration: float = 0.0,
        stage:         int = 1,
    ) -> DecisionRecord:
        """Prend une décision pour un compte individuel.

        Parameters
        ----------
        account_id    : identifiant du compte
        X_one         : features du compte (1 ligne)
        segment       : "RETAIL" | "CORPORATE"
        annual_rate   : taux appliqué (si connu)
        concentration : part du secteur dans le portefeuille
        stage         : Stage IFRS 9 actuel

        Returns
        -------
        DecisionRecord complet avec explication et audit
        """
        self._check_fitted()
        from credit_risk_models.data_split import (
            RETAIL_FEATURE_COLS, CORPORATE_FEATURE_COLS
        )

        feat_cols  = RETAIL_FEATURE_COLS if segment == "RETAIL" else CORPORATE_FEATURE_COLS
        pd_engine  = self.pd_retail if segment == "RETAIL" else self.pd_corporate
        shap_eng   = self.shap_retail if segment == "RETAIL" else self.shap_corporate

        # ── Calcul des métriques ──────────────────────────────
        X_feat = X_one[feat_cols].fillna(0)
        pd_val = float(pd_engine.predict_proba(X_feat)[0])

        garantie = "caution"
        ratio_c  = 0.5
        if "ratio_couverture" in X_one.columns:
            ratio_c = float(X_one["ratio_couverture"].iloc[0])

        lgd_in = pd.DataFrame({"ratio_couverture": [ratio_c], "type_garantie": [garantie]})
        lgd    = float(self.lgd_engine.predict(lgd_in)[0])

        if not self.ead_engine.is_fitted_:
            self.ead_engine.fit(X_one)
        ead = float(self.ead_engine.predict(X_one)[0])
        ecl = pd_val * lgd * ead

        rate = annual_rate or float(X_one.get("annual_rate", pd.Series([0.145])).iloc[0]
                                    if "annual_rate" in X_one.columns else 0.145)
        raroc      = self.prof_engine.compute_raroc(ead, rate, pd_val, lgd)
        taux_sug   = self.prof_engine.compute_pricing(pd_val, lgd)

        # ── Décision ─────────────────────────────────────────
        decision, rule, conditions = self.policy_engine.evaluate(
            segment, pd_val, raroc, stage, concentration
        )

        # ── SHAP (si disponible) ──────────────────────────────
        shap_factors = []
        if shap_eng is not None and shap_eng.is_fitted_:
            try:
                expl = shap_eng.explain_one(account_id, X_feat, pd_engine)
                shap_factors = expl.get("all_shap_values", [])
            except Exception:
                pass

        # ── Explication ───────────────────────────────────────
        expl_report = self.explainer.explain(
            decision, rule, conditions,
            pd_val, raroc, stage, taux_sug, rate,
            shap_factors, segment,
        )

        # ── Enregistrement ────────────────────────────────────
        record = DecisionRecord(
            decision_id       = str(uuid.uuid4()),
            timestamp         = datetime.now().isoformat(),
            account_id        = account_id,
            segment           = segment,
            pd_used           = round(pd_val, 6),
            lgd               = round(lgd, 4),
            ead_xof           = round(ead),
            ecl_xof           = round(ecl),
            raroc             = round(raroc, 4),
            stage             = stage,
            taux_suggere      = round(taux_sug, 4),
            annual_rate       = round(rate, 4),
            decision          = decision,
            decision_label    = expl_report["decision_label"],
            rule_triggered    = rule,
            conditions        = conditions,
            top_risk_factors  = expl_report["positives"],
            top_protections   = expl_report["negatives"],
            explanation_text  = expl_report["explanation_text"],
        )
        self.audit_logger.log(record)
        return record

    def batch_decide(
        self,
        ecl_df:        pd.DataFrame,
        retail_fs:     pd.DataFrame,
        corp_fs:       pd.DataFrame,
    ) -> pd.DataFrame:
        """Prend une décision pour tout le portefeuille."""
        self._check_fitted()
        from credit_risk_models.data_split import (
            RETAIL_FEATURE_COLS, CORPORATE_FEATURE_COLS
        )

        records = []
        for seg, fs, feat_cols, pd_eng in [
            ("RETAIL",    retail_fs,  RETAIL_FEATURE_COLS,    self.pd_retail),
            ("CORPORATE", corp_fs,    CORPORATE_FEATURE_COLS, self.pd_corporate),
        ]:
            sub_ecl = ecl_df[ecl_df["segment"] == seg].copy()
            if len(sub_ecl) == 0:
                continue

            X_feat = fs[feat_cols].fillna(0)

            # PD batch
            pd_vals = pd_eng.predict_proba(X_feat)

            # LGD batch
            ratio_c = fs.get("ratio_couverture", pd.Series(0.5, index=fs.index))
            lgd_in  = pd.DataFrame({
                "ratio_couverture": ratio_c.values,
                "type_garantie":    ["caution"] * len(fs),
            })
            lgd_vals = self.lgd_engine.predict(lgd_in)

            # EAD batch
            if not self.ead_engine.is_fitted_:
                self.ead_engine.fit(fs)
            ead_vals = self.ead_engine.predict(fs)

            # RAROC batch
            rates    = fs.get("annual_rate", pd.Series(0.145, index=fs.index)).values
            raroc_vals = np.where(
                ead_vals * self.capital_ratio > 0,
                (ead_vals * rates - ead_vals * (self.bceao_spread)
                 - pd_vals * lgd_vals * ead_vals
                 - ead_vals * self.opex_r)
                / (ead_vals * 0.08),
                0.0
            )

            stages = sub_ecl["stage"].values if "stage" in sub_ecl.columns else np.ones(len(sub_ecl))

            hurdle = 0.13 if seg == "RETAIL" else 0.15

            # Décisions vectorisées simplifiées
            decisions = np.where(
                (stages == 3) | (pd_vals >= (0.20 if seg == "RETAIL" else 0.15)),
                DECISION_REJECT,
                np.where(
                    (pd_vals <= (0.05 if seg == "RETAIL" else 0.03)) & (raroc_vals >= hurdle),
                    DECISION_APPROVE,
                    np.where(
                        (pd_vals <= (0.12 if seg == "RETAIL" else 0.08)) & (raroc_vals >= 0.05),
                        DECISION_CONDITIONS,
                        DECISION_REVIEW,
                    )
                )
            )

            acc_ids = (
                sub_ecl["account_id"].values
                if "account_id" in sub_ecl.columns
                else [f"{seg}_{i}" for i in range(len(sub_ecl))]
            )

            for i in range(len(sub_ecl)):
                records.append({
                    "account_id":   acc_ids[i],
                    "segment":      seg,
                    "pd_used":      round(float(pd_vals[i]), 6),
                    "lgd":          round(float(lgd_vals[i]), 4),
                    "ead_xof":      round(float(ead_vals[i])),
                    "raroc":        round(float(raroc_vals[i] if not np.isnan(raroc_vals[i]) else 0), 4),
                    "stage":        int(stages[i]),
                    "decision":     decisions[i],
                    "above_hurdle": bool(float(raroc_vals[i] if not np.isnan(raroc_vals[i]) else 0) >= hurdle),
                })

        return pd.DataFrame(records)

    @property
    def capital_ratio(self):  return 0.08
    @property
    def bceao_spread(self):   return 0.055 + 0.015
    @property
    def opex_r(self):         return 0.020

    def summary(self) -> dict:
        base = super().summary()
        base.update({
            "threshold_retail":    self.threshold_retail_,
            "threshold_corporate": self.threshold_corporate_,
        })
        return base


# ── CreditPolicyEngine ────────────────────────────────────────

class CreditPolicyEngine:
    """Règles dures d'éligibilité — premier filtre avant le scoring.

    Ces règles s'appliquent AVANT les modèles quantitatifs (PD, LGD...).
    Un client qui ne passe pas la politique crédit est rejeté
    immédiatement, sans même calculer une PD.

    Exemples de règles :
      - Montant demandé > plafond autorisé → REJECT
      - DTI > 50% → REJECT
      - Maturité > 10 ans → MANUAL_REVIEW
      - Secteur interdit → REJECT
    """

    DEFAULT_RULES = {
        "RETAIL": {
            "montant_max_xof":     100_000_000,   # 100M XOF
            "dti_max":             0.50,           # 50%
            "maturite_max_mois":   120,            # 10 ans
            "age_min_ans":         18,
            "age_max_ans":         70,
        },
        "CORPORATE": {
            "montant_max_xof":     5_000_000_000, # 5Mds XOF
            "dti_max":             0.70,
            "maturite_max_mois":   180,            # 15 ans
            "concentration_max":   0.10,           # 10% du portefeuille
        },
        "secteurs_interdits": [],                  # ex: ["armement","casino"]
    }

    def __init__(self, rules: dict | None = None):
        self.rules = rules or self.DEFAULT_RULES

    def check(
        self,
        segment:       str,
        montant:       float,
        dti:           float = 0.0,
        maturite_mois: int   = 12,
        secteur:       str   = "",
        concentration: float = 0.0,
    ) -> tuple[bool, str]:
        """Vérifie l'éligibilité selon les règles de politique crédit.

        Returns
        -------
        (eligible: bool, reason: str)
        """
        rules = self.rules.get(segment, self.rules.get("RETAIL"))

        # Secteur interdit
        if secteur in self.rules.get("secteurs_interdits", []):
            return False, f"Secteur '{secteur}' non éligible selon la politique crédit"

        # Montant max
        if montant > rules.get("montant_max_xof", float("inf")):
            return False, (
                f"Montant {montant/1e6:.1f}M XOF > plafond "
                f"{rules['montant_max_xof']/1e6:.0f}M XOF"
            )

        # DTI max
        if dti > rules.get("dti_max", 1.0):
            return False, f"DTI={dti:.0%} > seuil={rules['dti_max']:.0%}"

        # Maturité max
        if maturite_mois > rules.get("maturite_max_mois", 9999):
            return False, (
                f"Maturité {maturite_mois} mois > max "
                f"{rules['maturite_max_mois']} mois"
            )

        # Concentration Corporate
        if segment == "CORPORATE" and concentration > rules.get("concentration_max", 1.0):
            return False, (
                f"Concentration sectorielle {concentration:.1%} > "
                f"limite {rules['concentration_max']:.1%}"
            )

        return True, "Éligible"


# ── CounterfactualExplainer ───────────────────────────────────

class CounterfactualExplainer:
    """Trouve les modifications minimales pour changer la décision.

    Répond à : "Que faut-il changer pour passer de REJECT à APPROVE ?"

    Stratégie de recherche :
      On simule des modifications incrementales sur les variables
      les plus actionnables (montant, durée, garantie) et on cherche
      la combinaison minimale qui améliore la décision.

    Variables actionnables :
      - montant    : réduction du montant demandé
      - duree      : réduction de la durée
      - garantie   : amélioration du type de garantie
      - apport     : augmentation de l'apport personnel (DTI)
    """

    GARANTIE_ORDER = ["sans", "caution", "nantissement", "hypotheque"]
    MONTANT_REDUCTIONS = [0.90, 0.80, 0.70, 0.60, 0.50]
    DUREE_REDUCTIONS   = [0.75, 0.50]

    def __init__(
        self,
        whatif_analyzer: "WhatIfAnalyzer",
        target_decision: str = DECISION_APPROVE,
    ):
        self.whatif   = whatif_analyzer
        self.target   = target_decision

    def find(
        self,
        X_base:     pd.DataFrame,
        current_decision: str,
        annual_rate: float = 0.145,
    ) -> dict:
        """Trouve le contrefactuel minimal.

        Parameters
        ----------
        X_base           : features actuelles du compte
        current_decision : décision actuelle (ex: REJECT)
        annual_rate      : taux actuel

        Returns
        -------
        dict avec les modifications minimales trouvées
        """
        if current_decision == self.target:
            return {"found": False, "reason": "Décision déjà optimale"}

        # Variables de base
        montant_base = float(X_base.get(
            "credit_amount_xof", pd.Series([1_000_000])
        ).iloc[0]) if "credit_amount_xof" in X_base.columns else 1_000_000

        duree_base = int(X_base.get(
            "duration_months", pd.Series([24])
        ).iloc[0]) if "duration_months" in X_base.columns else 24

        garantie_actuelle = (
            X_base["type_garantie"].iloc[0]
            if "type_garantie" in X_base.columns else "caution"
        )
        garantie_idx = (
            self.GARANTIE_ORDER.index(garantie_actuelle)
            if garantie_actuelle in self.GARANTIE_ORDER
            else 1
        )

        candidates = []

        # 1. Améliorer la garantie seule
        for g_idx in range(garantie_idx + 1, len(self.GARANTIE_ORDER)):
            garantie_new = self.GARANTIE_ORDER[g_idx]
            result = self.whatif.simulate(X_base, garantie=garantie_new)
            if result["simulated"]["decision"] in (self.target, DECISION_CONDITIONS):
                candidates.append({
                    "modifications": {"garantie": garantie_new},
                    "new_decision":  result["simulated"]["decision"],
                    "delta_ecl":     result["deltas"]["delta_ecl"],
                    "delta_raroc":   result["deltas"]["delta_raroc"],
                    "effort":        1,  # 1 modification
                })

        # 2. Réduire le montant seul
        for mult in self.MONTANT_REDUCTIONS:
            montant_new = montant_base * mult
            result = self.whatif.simulate(X_base, montant=montant_new)
            if result["simulated"]["decision"] in (self.target, DECISION_CONDITIONS):
                candidates.append({
                    "modifications": {
                        "montant": montant_new,
                        "montant_reduction_pct": round((1-mult)*100, 0),
                    },
                    "new_decision": result["simulated"]["decision"],
                    "delta_ecl":   result["deltas"]["delta_ecl"],
                    "effort":      1,
                })
                break  # prendre la réduction minimale

        # 3. Réduire la durée seule
        for mult in self.DUREE_REDUCTIONS:
            duree_new = max(int(duree_base * mult), 6)
            result = self.whatif.simulate(X_base, duree=duree_new)
            if result["simulated"]["decision"] in (self.target, DECISION_CONDITIONS):
                candidates.append({
                    "modifications": {
                        "duree": duree_new,
                        "duree_reduction_mois": duree_base - duree_new,
                    },
                    "new_decision": result["simulated"]["decision"],
                    "delta_ecl":   result["deltas"]["delta_ecl"],
                    "effort":      1,
                })
                break

        # 4. Combinaison garantie + réduction montant
        if not candidates:
            for g_idx in range(garantie_idx + 1, len(self.GARANTIE_ORDER)):
                for mult in self.MONTANT_REDUCTIONS:
                    result = self.whatif.simulate(
                        X_base,
                        garantie=self.GARANTIE_ORDER[g_idx],
                        montant=montant_base * mult,
                    )
                    if result["simulated"]["decision"] in (self.target, DECISION_CONDITIONS):
                        candidates.append({
                            "modifications": {
                                "garantie": self.GARANTIE_ORDER[g_idx],
                                "montant":  montant_base * mult,
                                "montant_reduction_pct": round((1-mult)*100, 0),
                            },
                            "new_decision": result["simulated"]["decision"],
                            "delta_ecl":   result["deltas"]["delta_ecl"],
                            "effort":      2,
                        })
                        break
                if candidates and candidates[-1]["effort"] == 2:
                    break

        if not candidates:
            return {
                "found":   False,
                "reason":  "Aucune modification testée n'améliore la décision",
                "current": current_decision,
            }

        # Retourner le contrefactuel avec le moins d'effort
        best = sorted(candidates, key=lambda x: (x["effort"], abs(x["delta_ecl"])))[0]
        return {
            "found":          True,
            "current_decision": current_decision,
            "new_decision":   best["new_decision"],
            "modifications":  best["modifications"],
            "delta_ecl":      best["delta_ecl"],
            "delta_raroc":    best.get("delta_raroc", 0),
            "n_changes":      best["effort"],
            "message":        self._build_message(best),
        }

    def _build_message(self, candidate: dict) -> str:
        mods = candidate["modifications"]
        parts = []
        if "garantie" in mods:
            parts.append(f"passer en garantie '{mods['garantie']}'")
        if "montant_reduction_pct" in mods:
            parts.append(f"réduire le montant de {mods['montant_reduction_pct']:.0f}%")
        if "duree_reduction_mois" in mods:
            parts.append(f"réduire la durée de {mods['duree_reduction_mois']} mois")
        return (
            f"Pour obtenir '{candidate['new_decision']}' : "
            + " et ".join(parts) + "."
        )
