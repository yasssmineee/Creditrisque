"""
verification_agent.py — Verification Agent (vrai agent)
=========================================================

Implémente un vrai cycle agentique :
  Observe  → collecte le dossier client complet
  Raisonne → analyse documents, cohérence, historique, anomalies
  Décide   → AUTO / MANUAL_REVIEW / REJECT + actions nécessaires
  Agit     → déclenche HITL si nécessaire + trace dans AuditTrail

Ce n'est pas une simple classe avec règles if/else.
L'agent raisonne sur l'ensemble du dossier et produit
un plan d'action structuré avec justification.

Human-in-the-Loop (HITL) :
  Déclenché automatiquement si overall_confidence < seuil
  ou si un problème HIGH est détecté.
  Chaque intervention est tracée dans l'AuditTrail :
    review_id, client_id, reviewer, action, reason,
    corrections, original_features, timestamp
"""

from __future__ import annotations
import json
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from data_layer.document_ai import DocumentAIResult

ROOT = Path(__file__).resolve().parent.parent.parent

# ── Seuil de confiance pour déclenchement automatique HITL ───
HITL_CONFIDENCE_THRESHOLD = 0.75


class DataReliability(str, Enum):
    USABLE_FOR_MODEL = "USABLE_FOR_MODEL"
    AUDIT_ONLY       = "AUDIT_ONLY"
    REQUIRES_REVIEW  = "REQUIRES_REVIEW"


class VerificationRouting(str, Enum):
    AUTO          = "AUTO"
    MANUAL_REVIEW = "MANUAL_REVIEW"
    REJECT        = "REJECT"


@dataclass
class AgentObservation:
    """Ce que l'agent observe dans le dossier."""
    n_documents:       int
    document_types:    list[str]
    ocr_confidences:   list[float]
    extracted_fields:  dict[str, list]   # {field_name: [values par document]}
    client_history:    dict
    has_history:       bool


@dataclass
class AgentReasoning:
    """Le raisonnement de l'agent sur le dossier."""
    completeness_ok:   bool
    completeness_issues: list[str]
    identity_ok:       bool
    identity_issues:   list[str]
    cross_doc_ok:      bool
    cross_doc_issues:  list[str]
    history_ok:        bool
    history_issues:    list[str]
    ocr_ok:            bool
    ocr_issues:        list[str]


@dataclass
class AgentAction:
    """L'action décidée par l'agent."""
    action_type:   str   # "ACCEPT" | "REQUEST_DOCUMENT" | "SEND_HITL" | "REJECT"
    target:        str   # qui ou quoi est ciblé
    reason:        str
    missing_docs:  list[str] = field(default_factory=list)


@dataclass
class FieldReliability:
    field_name:  str
    reliability: DataReliability
    reason:      str
    confidence:  float


@dataclass
class HumanReviewRecord:
    """Enregistrement HITL complet — tracé dans AuditTrail."""
    review_id:         str
    client_id:         str
    timestamp:         str
    reason:            str
    reviewer:          str
    action:            str   # "APPROVED" | "REJECTED" | "CORRECTED"
    corrections:       dict = field(default_factory=dict)
    original_features: dict = field(default_factory=dict)
    confidence_before: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class VerificationReport:
    """Rapport complet du cycle agentique."""
    client_id:           str
    # Observe
    observation:         AgentObservation
    # Raisonne
    reasoning:           AgentReasoning
    # Décide
    actions:             list[AgentAction]
    routing:             VerificationRouting
    overall_confidence:  float
    # Agit
    verified_features:   dict
    audit_only_features: dict
    field_reliability:   list[FieldReliability]
    hitl_triggered:      bool = False
    hitl_review_id:      str | None = None
    timestamp:           str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        d = asdict(self)
        d["routing"] = self.routing.value
        return d

    @property
    def issues_summary(self) -> list[str]:
        issues = []
        issues.extend(self.reasoning.completeness_issues)
        issues.extend(self.reasoning.identity_issues)
        issues.extend(self.reasoning.cross_doc_issues)
        issues.extend(self.reasoning.history_issues)
        issues.extend(self.reasoning.ocr_issues)
        return issues


class VerificationAgent:
    """Agent de vérification documentaire — cycle Observe/Raisonne/Décide/Agit.

    Usage :
        agent = VerificationAgent()
        report = agent.run(
            client_id      = "CLI001234",
            ocr_results    = [result_bulletin, result_releve],
            client_history = profile.base_features,
        )
        if report.routing == VerificationRouting.AUTO:
            features = report.verified_features
    """

    OCR_CONF_MIN          = 0.70
    INCOME_RATIO_MAX      = 3.0
    CROSS_DOC_RATIO_MAX   = 4.0
    HITL_THRESHOLD        = HITL_CONFIDENCE_THRESHOLD

    def __init__(self):
        self._review_log = ROOT / "logs" / "human_reviews.jsonl"
        self._review_log.parent.mkdir(parents=True, exist_ok=True)

    # ── ÉTAPE 1 : OBSERVE ─────────────────────────────────────

    def _observe(
        self,
        ocr_results:    list,
        client_history: dict,
    ) -> AgentObservation:
        """Collecte toutes les informations disponibles dans le dossier."""
        extracted = {}
        for r in ocr_results:
            for fname, fobj in r.fields.items():
                if fname not in extracted:
                    extracted[fname] = []
                extracted[fname].append({
                    "value":      fobj.value,
                    "confidence": fobj.confidence,
                    "document":   r.document_path,
                })

        return AgentObservation(
            n_documents      = len(ocr_results),
            document_types   = [r.document_type for r in ocr_results],
            ocr_confidences  = [r.ocr_confidence for r in ocr_results],
            extracted_fields = extracted,
            client_history   = client_history,
            has_history      = bool(client_history),
        )

    # ── ÉTAPE 2 : RAISONNE ────────────────────────────────────

    def _reason(
        self,
        obs:         AgentObservation,
        ocr_results: list,
    ) -> AgentReasoning:
        """Raisonne sur le dossier — identifie tous les problèmes."""

        # Complétude
        comp_issues = []
        if obs.n_documents == 0:
            comp_issues.append("Aucun document fourni")
        for r in ocr_results:
            if not r.is_valid:
                comp_issues.append(
                    f"{r.document_type} invalide : "
                    + "; ".join(r.validation_errors[:2])
                )

        # Cohérence identité (client_id cohérent entre documents)
        id_issues = []
        client_ids = [r.client_id for r in ocr_results if r.client_id]
        if len(set(client_ids)) > 1:
            id_issues.append(f"Client ID incohérent entre documents : {set(client_ids)}")

        # Cohérence OCR
        ocr_issues = []
        for r in ocr_results:
            if r.ocr_confidence < self.OCR_CONF_MIN:
                sev = "critique" if r.ocr_confidence < 0.50 else "faible"
                ocr_issues.append(
                    f"Confiance OCR {sev} sur {r.document_type} : "
                    f"{r.ocr_confidence:.1%}"
                )

        # Cohérence inter-documents
        cross_issues = []
        all_features = {}
        for r in ocr_results:
            all_features.update(r.risk_features)

        bulletin = next((r for r in ocr_results if r.document_type == "BULLETIN_SALAIRE"), None)
        releve   = next((r for r in ocr_results if r.document_type == "RELEVE_BANCAIRE"),  None)
        if bulletin and releve:
            sal = bulletin.risk_features.get("revenu_mensuel_xof")
            crd = releve.risk_features.get("revenus_credites_xof")
            if sal and crd and crd > 0:
                ratio = sal / crd
                if ratio > self.CROSS_DOC_RATIO_MAX or ratio < 1 / self.CROSS_DOC_RATIO_MAX:
                    cross_issues.append(
                        f"Bulletin ({sal:,.0f} XOF) vs Relevé ({crd:,.0f} XOF) "
                        f"— ratio {ratio:.1f}× suspect"
                    )

        # Cohérence historique
        hist_issues = []
        for feat in ["revenu_mensuel_xof", "chiffre_affaires_xof"]:
            new_val  = all_features.get(feat)
            hist_val = obs.client_history.get(feat)
            if new_val and hist_val and hist_val > 0:
                ratio = new_val / hist_val
                if ratio > self.INCOME_RATIO_MAX or ratio < 1 / self.INCOME_RATIO_MAX:
                    hist_issues.append(
                        f"{feat} : nouveau={new_val:,.0f} vs "
                        f"historique={hist_val:,.0f} (×{ratio:.1f})"
                    )

        return AgentReasoning(
            completeness_ok     = len(comp_issues)  == 0,
            completeness_issues = comp_issues,
            identity_ok         = len(id_issues)    == 0,
            identity_issues     = id_issues,
            cross_doc_ok        = len(cross_issues) == 0,
            cross_doc_issues    = cross_issues,
            history_ok          = len(hist_issues)  == 0,
            history_issues      = hist_issues,
            ocr_ok              = len(ocr_issues)   == 0,
            ocr_issues          = ocr_issues,
        )

    # ── ÉTAPE 3 : DÉCIDE ──────────────────────────────────────

    def _decide(
        self,
        obs:      AgentObservation,
        reasoning: AgentReasoning,
    ) -> tuple[list[AgentAction], VerificationRouting, float]:
        """Décide des actions à prendre et du routing."""
        actions = []

        # Score de confiance global
        n_issues = (
            len(reasoning.completeness_issues)
            + len(reasoning.identity_issues) * 2   # identité = critique
            + len(reasoning.cross_doc_issues)
            + len(reasoning.history_issues)
            + len(reasoning.ocr_issues)
        )
        avg_ocr  = (sum(obs.ocr_confidences) / len(obs.ocr_confidences)
                    if obs.ocr_confidences else 0.0)
        confidence = max(0.0, avg_ocr - n_issues * 0.12)

        # Décision structurée
        if not reasoning.completeness_ok and obs.n_documents == 0:
            actions.append(AgentAction(
                action_type  = "REJECT",
                target       = "dossier",
                reason       = "Aucun document fourni",
            ))
            return actions, VerificationRouting.REJECT, 0.0

        if not reasoning.identity_ok:
            actions.append(AgentAction(
                action_type  = "SEND_HITL",
                target       = "analyste_crédit",
                reason       = "Incohérence d'identité entre documents",
            ))

        if not reasoning.ocr_ok:
            actions.append(AgentAction(
                action_type  = "REQUEST_DOCUMENT",
                target       = "client",
                reason       = "Qualité OCR insuffisante — document à renvoyer",
                missing_docs = [r.document_type for r in []],
            ))

        if not reasoning.history_ok:
            actions.append(AgentAction(
                action_type  = "SEND_HITL",
                target       = "analyste_risque",
                reason       = "Incohérence avec l'historique client",
            ))

        if not reasoning.cross_doc_ok:
            actions.append(AgentAction(
                action_type  = "SEND_HITL",
                target       = "analyste_crédit",
                reason       = "Incohérence inter-documents",
            ))

        # Routing final
        has_hitl = any(a.action_type == "SEND_HITL" for a in actions)
        has_reject = any(a.action_type == "REJECT" for a in actions)

        if has_reject:
            routing = VerificationRouting.REJECT
        elif has_hitl or confidence < self.HITL_THRESHOLD:
            routing = VerificationRouting.MANUAL_REVIEW
            if not has_hitl:
                actions.append(AgentAction(
                    action_type = "SEND_HITL",
                    target      = "analyste_crédit",
                    reason      = f"Confiance globale insuffisante ({confidence:.1%} < {self.HITL_THRESHOLD:.0%})",
                ))
        else:
            actions.append(AgentAction(
                action_type = "ACCEPT",
                target      = "feature_builder",
                reason      = f"Dossier validé automatiquement (confiance {confidence:.1%})",
            ))
            routing = VerificationRouting.AUTO

        return actions, routing, confidence

    # ── ÉTAPE 4 : AGIT ────────────────────────────────────────

    def _act(
        self,
        client_id:   str,
        actions:     list[AgentAction],
        routing:     VerificationRouting,
        confidence:  float,
        ocr_results: list,
    ) -> tuple[dict, dict, list[FieldReliability], bool, str | None]:
        """Agit en fonction des décisions : sépare features fiables vs audit."""
        all_features      = {}
        for r in ocr_results:
            all_features.update(r.risk_features)

        # Champs avec problèmes connus
        problem_fields = set()
        for r in ocr_results:
            for err in r.validation_errors:
                for fname in all_features:
                    if fname in err:
                        problem_fields.add(fname)

        # Fiabilité par feature
        field_reliability = []
        for fname, fval in all_features.items():
            if fname in problem_fields:
                rel = FieldReliability(fname, DataReliability.REQUIRES_REVIEW,
                                       "Problème détecté", 0.40)
            else:
                doc_conf = max(
                    (r.ocr_confidence for r in ocr_results if fname in r.risk_features),
                    default=0.80,
                )
                rel = FieldReliability(
                    fname,
                    DataReliability.USABLE_FOR_MODEL
                    if doc_conf >= self.OCR_CONF_MIN else DataReliability.AUDIT_ONLY,
                    f"OCR conf={doc_conf:.1%}",
                    doc_conf,
                )
            field_reliability.append(rel)

        verified   = {fr.field_name: all_features[fr.field_name]
                      for fr in field_reliability
                      if fr.reliability == DataReliability.USABLE_FOR_MODEL}
        audit_only = {fr.field_name: all_features[fr.field_name]
                      for fr in field_reliability
                      if fr.reliability != DataReliability.USABLE_FOR_MODEL}

        # HITL automatique si routing = MANUAL_REVIEW
        hitl_triggered = routing == VerificationRouting.MANUAL_REVIEW
        hitl_review_id = None

        if hitl_triggered:
            hitl_reason = next(
                (a.reason for a in actions if a.action_type == "SEND_HITL"),
                "Revue manuelle requise"
            )
            # Trace dans AuditTrail
            self._log_hitl_trigger(client_id, hitl_reason, confidence)
            hitl_review_id = str(uuid.uuid4())

        return verified, audit_only, field_reliability, hitl_triggered, hitl_review_id

    # ── Méthode principale : run() ─────────────────────────────

    def run(
        self,
        client_id:      str,
        ocr_results:    list,
        client_history: dict | None = None,
    ) -> VerificationReport:
        """Lance le cycle complet Observe → Raisonne → Décide → Agit.

        Parameters
        ----------
        client_id      : identifiant du client
        ocr_results    : list[DocumentAIResult]
        client_history : features historiques du client

        Returns
        -------
        VerificationReport avec routing, features validées et audit
        """
        history = client_history or {}

        # 1. OBSERVE
        observation = self._observe(ocr_results, history)

        # 2. RAISONNE
        reasoning = self._reason(observation, ocr_results)

        # 3. DÉCIDE
        actions, routing, confidence = self._decide(observation, reasoning)

        # 4. AGIT
        verified, audit_only, field_rel, hitl_triggered, hitl_id = self._act(
            client_id, actions, routing, confidence, ocr_results
        )

        return VerificationReport(
            client_id           = client_id,
            observation         = observation,
            reasoning           = reasoning,
            actions             = actions,
            routing             = routing,
            overall_confidence  = confidence,
            verified_features   = verified,
            audit_only_features = audit_only,
            field_reliability   = field_rel,
            hitl_triggered      = hitl_triggered,
            hitl_review_id      = hitl_id,
        )

    # ── HITL — Validation humaine ──────────────────────────────

    def _log_hitl_trigger(self, client_id: str, reason: str, confidence: float) -> None:
        """Trace le déclenchement HITL dans l'AuditTrail."""
        event = {
            "event_type":  "HITL_TRIGGERED",
            "client_id":   client_id,
            "reason":      reason,
            "confidence":  confidence,
            "timestamp":   datetime.now().isoformat(),
            "threshold":   self.HITL_THRESHOLD,
        }
        with open(self._review_log, "a") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")

        # AuditTrail central
        try:
            import sys
            sys.path.append(str(ROOT / "src"))
            from governance import AuditTrail, EventType
            audit = AuditTrail(ROOT / "logs" / "audit_trail.jsonl")
            audit.log("system:verification_agent", EventType.GOVERNANCE_CHECK,
                       "data_layer.verification_agent",
                       {"client_id": client_id, "reason": reason,
                        "confidence": confidence, "event": "HITL_TRIGGERED"})
        except Exception:
            pass

    def log_human_review(
        self,
        client_id:         str,
        reason:            str,
        reviewer:          str,
        action:            str,
        corrections:       dict | None = None,
        original_features: dict | None = None,
        confidence_before: float = 0.0,
    ) -> HumanReviewRecord:
        """Enregistre la validation humaine complète dans l'AuditTrail."""
        record = HumanReviewRecord(
            review_id         = str(uuid.uuid4()),
            client_id         = client_id,
            timestamp         = datetime.now().isoformat(),
            reason            = reason,
            reviewer          = reviewer,
            action            = action,
            corrections       = corrections or {},
            original_features = original_features or {},
            confidence_before = confidence_before,
        )
        # Log JSONL
        with open(self._review_log, "a") as f:
            f.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")

        # AuditTrail central
        try:
            import sys
            sys.path.append(str(ROOT / "src"))
            from governance import AuditTrail, EventType
            audit = AuditTrail(ROOT / "logs" / "audit_trail.jsonl")
            audit.log(reviewer, EventType.OVERRIDE,
                       "data_layer.verification_agent",
                       {"review_id": record.review_id, "client_id": client_id,
                        "action": action, "reason": reason,
                        "n_corrections": len(corrections or {})})
        except Exception:
            pass

        return record

    def get_reviews(self, client_id: str | None = None) -> list[dict]:
        """Retourne l'historique HITL pour un client."""
        if not self._review_log.exists():
            return []
        records = []
        with open(self._review_log) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                    if client_id is None or d.get("client_id") == client_id:
                        records.append(d)
                except Exception:
                    pass
        return records
