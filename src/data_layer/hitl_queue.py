"""
hitl_queue.py — HITL Queue
============================

File d'attente Human-in-the-Loop.

Rôle critique : AUCUNE donnée non approuvée ne peut atteindre
le FeatureBuilder. La HITLQueue est le gardien entre le
VerificationAgent et la suite du pipeline.

Flux :
  VerificationReport (MANUAL_REVIEW)
            ↓
        HITLQueue.submit()
            ↓
        attente (sync ou async)
            ↓
      Human decision
    APPROVED / REJECTED / CORRECTED
            ↓
        HITLQueue.resolve()
            ↓
    PipelineGateway.get_approved_features()
            ↓
        FeatureBuilder  ← seulement si APPROVED

Le PipelineGateway est le seul point d'entrée vers FeatureBuilder.
Il refuse toute donnée non approuvée.
"""

from __future__ import annotations
import json
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent.parent


class HITLStatus(str, Enum):
    PENDING   = "PENDING"    # en attente de décision humaine
    APPROVED  = "APPROVED"   # approuvé, données utilisables
    REJECTED  = "REJECTED"   # rejeté, pipeline stoppé
    CORRECTED = "CORRECTED"  # approuvé avec corrections


# ── Origine d'un ticket — permet de filtrer la queue par type de problème ───
TICKET_SOURCE_VERIFICATION = "VERIFICATION_AGENT"   # complétude/identité/OCR/cohérence doc
TICKET_SOURCE_ANOMALY      = "ANOMALY_DETECTION"     # règles métier + Isolation Forest/LOF
TICKET_SOURCE_DECISION     = "DECISION_ENGINE"       # MANUAL_REVIEW Phase 8 (create_hitl_from_manual_review.py)


class PipelineStatus(str, Enum):
    RUNNING   = "RUNNING"    # pipeline en cours
    APPROVED  = "APPROVED"   # données validées → FeatureBuilder autorisé
    HELD      = "HELD"       # en attente HITL → FeatureBuilder bloqué
    REJECTED  = "REJECTED"   # pipeline stoppé définitivement


@dataclass
class HITLTicket:
    """Un ticket en attente de validation humaine."""
    ticket_id:          str
    client_id:          str
    reason:             str
    confidence_before:  float
    features_pending:   dict      # features NON ENCORE approuvées
    created_at:         str
    status:             HITLStatus = HITLStatus.PENDING
    resolved_at:        str | None = None
    reviewer:           str | None = None
    corrections:        dict = field(default_factory=dict)
    rejection_reason:   str | None = None
    source:             str = TICKET_SOURCE_VERIFICATION  # qui a soumis le ticket
    signal_types:       list[str] = field(default_factory=list)  # ex: ["OCR_LOW_CONFIDENCE", "ML_ANOMALY_IF"]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["status"] = self.status.value
        return d


@dataclass
class PipelineDecision:
    """Décision finale sur si le pipeline peut continuer."""
    client_id:       str
    status:          PipelineStatus
    approved_features: dict   # features approuvées (peut être vide si HELD/REJECTED)
    ticket_id:       str | None = None
    reason:          str = ""
    timestamp:       str = field(default_factory=lambda: datetime.now().isoformat())

    @property
    def can_proceed(self) -> bool:
        """True seulement si les données sont approuvées."""
        return self.status == PipelineStatus.APPROVED

    def to_dict(self) -> dict:
        d = asdict(self)
        d["status"] = self.status.value
        return d


class HITLQueue:
    """File d'attente HITL — gardien entre VerificationAgent et FeatureBuilder.

    Usage :
        queue  = HITLQueue()
        ticket = queue.submit(client_id, reason, confidence, features_pending)

        # Intervention humaine (simulée ou réelle)
        queue.resolve(ticket.ticket_id, "APPROVED", reviewer="analyste_001",
                      corrections={"revenu_mensuel_xof": 380_000})

        # Vérifier si le pipeline peut continuer
        decision = queue.get_decision(ticket.ticket_id)
        if decision.can_proceed:
            features = decision.approved_features  # seulement maintenant !
    """

    def __init__(self, run_id: int | None = None):
        """`run_id` : si fourni (governance.pipeline_runs), chaque submit()/
        resolve() persiste aussi le ticket dans governance.hitl_tickets — en
        plus du dict en mémoire et du JSONL d'audit (inchangés, conservés).
        Sans `run_id` (défaut), comportement strictement identique à avant :
        mémoire + JSONL uniquement, aucun appel PostgreSQL."""
        self._tickets: dict[str, HITLTicket] = {}
        self._log_path = ROOT / "logs" / "hitl_queue.jsonl"
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id

    def _persist_pg(self, ticket: "HITLTicket") -> None:
        """Best-effort — un échec Postgres ne doit jamais bloquer le HITL
        (mémoire + JSONL restent la source de vérité en cas d'indisponibilité)."""
        if self.run_id is None:
            return
        try:
            import sys
            sys.path.append(str(ROOT / "src"))
            from data_engineering import managed_connection, upsert_hitl_ticket
            with managed_connection() as conn:
                upsert_hitl_ticket(conn, self.run_id, ticket)
        except Exception as e:
            print(f"  ⚠️  governance.hitl_tickets non disponible ({e}) — mémoire/JSONL seuls actifs")

    def submit(
        self,
        client_id:         str,
        reason:            str,
        confidence_before: float,
        features_pending:  dict,
        source:            str = TICKET_SOURCE_VERIFICATION,
        signal_types:      list[str] | None = None,
    ) -> HITLTicket:
        """Soumet un dossier en attente de validation humaine.

        Les features_pending sont stockées mais BLOQUÉES.
        Elles ne peuvent pas être utilisées jusqu'à résolution.

        `source` identifie qui a déclenché le ticket (VerificationAgent ou
        AnomalyDetectionEngine — cf. TICKET_SOURCE_*) et `signal_types` liste
        les types de problèmes précis détectés (ex: "OCR_LOW_CONFIDENCE",
        "IDENTITY_MISMATCH", "ML_ANOMALY_IF") — utile pour filtrer la queue
        par catégorie de problème plutôt que de parser le texte de `reason`.
        """
        ticket = HITLTicket(
            ticket_id         = str(uuid.uuid4()),
            client_id         = client_id,
            reason            = reason,
            confidence_before = confidence_before,
            features_pending  = features_pending,
            created_at        = datetime.now().isoformat(),
            source            = source,
            signal_types      = signal_types or [],
        )
        self._tickets[ticket.ticket_id] = ticket
        self._log(ticket.to_dict(), "HITL_SUBMITTED")
        self._persist_pg(ticket)
        return ticket

    def resolve(
        self,
        ticket_id:    str,
        decision:     str,   # "APPROVED" | "REJECTED" | "CORRECTED"
        reviewer:     str,
        corrections:  dict | None = None,
        reason:       str = "",
    ) -> HITLTicket:
        """Résout un ticket HITL après intervention humaine.

        Parameters
        ----------
        ticket_id  : ID du ticket
        decision   : "APPROVED" | "REJECTED" | "CORRECTED"
        reviewer   : identifiant de l'analyste
        corrections: nouvelles valeurs si CORRECTED
        reason     : justification de la décision
        """
        if ticket_id not in self._tickets:
            raise ValueError(f"Ticket {ticket_id} non trouvé")

        ticket = self._tickets[ticket_id]
        if ticket.status != HITLStatus.PENDING:
            raise ValueError(f"Ticket {ticket_id} déjà résolu ({ticket.status.value})")

        ticket.status          = HITLStatus[decision]
        ticket.resolved_at     = datetime.now().isoformat()
        ticket.reviewer        = reviewer
        ticket.corrections     = corrections or {}
        ticket.rejection_reason= reason if decision == "REJECTED" else None

        self._log(ticket.to_dict(), "HITL_RESOLVED")
        self._persist_pg(ticket)

        # AuditTrail
        self._audit(ticket, reviewer, decision)
        return ticket

    def get_decision(self, ticket_id: str) -> PipelineDecision:
        """Retourne la décision pipeline pour un ticket.

        SEUL point de sortie vers le FeatureBuilder.
        Les données ne sont disponibles QUE si status = APPROVED/CORRECTED.
        """
        if ticket_id not in self._tickets:
            return PipelineDecision(
                client_id="", status=PipelineStatus.REJECTED,
                approved_features={}, reason=f"Ticket {ticket_id} inconnu"
            )

        ticket = self._tickets[ticket_id]

        if ticket.status == HITLStatus.PENDING:
            return PipelineDecision(
                client_id        = ticket.client_id,
                status           = PipelineStatus.HELD,
                approved_features= {},   # ← BLOQUÉ
                ticket_id        = ticket_id,
                reason           = f"En attente de validation humaine : {ticket.reason}",
            )

        if ticket.status == HITLStatus.REJECTED:
            return PipelineDecision(
                client_id        = ticket.client_id,
                status           = PipelineStatus.REJECTED,
                approved_features= {},   # ← BLOQUÉ
                ticket_id        = ticket_id,
                reason           = ticket.rejection_reason or "Rejeté par l'analyste",
            )

        # APPROVED ou CORRECTED : données disponibles
        approved = dict(ticket.features_pending)
        if ticket.corrections:
            approved.update(ticket.corrections)

        return PipelineDecision(
            client_id        = ticket.client_id,
            status           = PipelineStatus.APPROVED,
            approved_features= approved,  # ← DÉBLOQUÉ
            ticket_id        = ticket_id,
            reason           = f"Approuvé par {ticket.reviewer}",
        )

    def list_pending(
        self,
        source:       str | None = None,
        signal_type:  str | None = None,
    ) -> list[HITLTicket]:
        """Liste les tickets en attente, filtrables par origine et par type de signal.

        Exemples :
            queue.list_pending()                                    # tout
            queue.list_pending(source=TICKET_SOURCE_ANOMALY)         # seulement les anomalies ML/règles
            queue.list_pending(source=TICKET_SOURCE_VERIFICATION)    # seulement VerificationAgent
            queue.list_pending(signal_type="OCR_LOW_CONFIDENCE")     # tout ticket touché par l'OCR
        """
        tickets = [t for t in self._tickets.values() if t.status == HITLStatus.PENDING]
        if source is not None:
            tickets = [t for t in tickets if t.source == source]
        if signal_type is not None:
            tickets = [t for t in tickets if signal_type in t.signal_types]
        return tickets

    def _log(self, data: dict, event_type: str) -> None:
        record = {"event_type": event_type, **data}
        with open(self._log_path, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def _audit(self, ticket: HITLTicket, reviewer: str, decision: str) -> None:
        try:
            import sys
            sys.path.append(str(ROOT / "src"))
            from governance import AuditTrail, EventType
            audit = AuditTrail(ROOT / "logs" / "audit_trail.jsonl")
            audit.log(
                reviewer, EventType.OVERRIDE,
                "data_layer.hitl_queue",
                {
                    "ticket_id":   ticket.ticket_id,
                    "client_id":   ticket.client_id,
                    "decision":    decision,
                    "reason":      ticket.reason,
                    "corrections": ticket.corrections,
                    "confidence_before": ticket.confidence_before,
                }
            )
        except Exception:
            pass


class PipelineGateway:
    """Gardien du pipeline — seul point d'entrée vers FeatureBuilder.

    Garantit qu'aucune donnée non approuvée n'atteint le FeatureBuilder.

    Usage :
        gateway  = PipelineGateway(hitl_queue)
        decision = gateway.process(verif_report, client_id)

        if decision.can_proceed:
            features_df, prov = feat_builder.build(
                verified_features = decision.approved_features,
                ...
            )
        elif decision.status == PipelineStatus.HELD:
            # Attendre résolution HITL
            pass
        elif decision.status == PipelineStatus.REJECTED:
            # Pipeline stoppé
            pass
    """

    def __init__(self, hitl_queue: HITLQueue):
        self.hitl_queue = hitl_queue

    def process(
        self,
        verif_report,   # VerificationReport
        client_id: str,
        auto_resolve_callback: Callable | None = None,
    ) -> PipelineDecision:
        """Traite un rapport de vérification et retourne une décision pipeline.

        Parameters
        ----------
        verif_report          : VerificationReport du VerificationAgent
        client_id             : identifiant du client
        auto_resolve_callback : si fourni, appelé pour simuler une résolution
                                HITL automatique (tests/démonstration)
        """
        from data_layer.verification_agent import VerificationRouting

        # ── AUTO : données directement approuvées ─────────────
        if verif_report.routing == VerificationRouting.AUTO:
            return PipelineDecision(
                client_id        = client_id,
                status           = PipelineStatus.APPROVED,
                approved_features= verif_report.verified_features,
                reason           = f"Auto-approuvé (confiance {verif_report.overall_confidence:.1%})",
            )

        # ── REJECT : pipeline stoppé ──────────────────────────
        if verif_report.routing == VerificationRouting.REJECT:
            return PipelineDecision(
                client_id        = client_id,
                status           = PipelineStatus.REJECTED,
                approved_features= {},
                reason           = "Dossier rejeté par le VerificationAgent",
            )

        # ── MANUAL_REVIEW : soumettre à la HITLQueue ──────────
        ticket = self.hitl_queue.submit(
            client_id         = client_id,
            reason            = "; ".join(
                a.reason for a in verif_report.actions
                if a.action_type == "SEND_HITL"
            ) or "Revue manuelle requise",
            confidence_before = verif_report.overall_confidence,
            features_pending  = verif_report.verified_features,
            source            = TICKET_SOURCE_VERIFICATION,
            signal_types      = self._verification_signal_types(verif_report),
        )

        # Résolution automatique (callback de démonstration/test)
        if auto_resolve_callback:
            auto_resolve_callback(self.hitl_queue, ticket)

        return self.hitl_queue.get_decision(ticket.ticket_id)

    @staticmethod
    def _verification_signal_types(verif_report) -> list[str]:
        """Traduit les catégories de problème du VerificationAgent en tags filtrables."""
        r = verif_report.reasoning
        tags = []
        if not r.completeness_ok: tags.append("COMPLETENESS_ISSUE")
        if not r.identity_ok:     tags.append("IDENTITY_MISMATCH")
        if not r.cross_doc_ok:    tags.append("CROSS_DOC_INCONSISTENCY")
        if not r.history_ok:      tags.append("HISTORY_INCONSISTENCY")
        if not r.ocr_ok:          tags.append("OCR_LOW_CONFIDENCE")
        if not tags:
            # Routé en MANUAL_REVIEW uniquement à cause d'une confiance globale
            # trop basse (aucun problème catégorisé individuellement)
            tags.append("LOW_GLOBAL_CONFIDENCE")
        return tags

    def process_anomaly(
        self,
        anomaly_report,        # AnomalyReport (data_layer.anomaly_detection)
        client_id:  str,
        features:   dict,
        auto_resolve_callback: Callable | None = None,
    ) -> PipelineDecision:
        """Traite un rapport d'anomalie (règles + Isolation Forest/LOF) et
        retourne une décision pipeline — pendant de `process()` pour les
        dossiers bloqués par l'AnomalyDetectionEngine plutôt que par le
        VerificationAgent.

        À appeler après `process()` a déjà approuvé les features (l'Anomaly
        Detection est une seconde barrière, sur les features fusionnées).
        Si `anomaly_report.routing == "MANUAL_REVIEW"`, un ticket HITL formel
        est créé (tracé, `resolve()`-able) au lieu de simplement stopper le
        script appelant.
        """
        if anomaly_report.routing != "MANUAL_REVIEW":
            return PipelineDecision(
                client_id        = client_id,
                status           = PipelineStatus.APPROVED,
                approved_features= features,
                reason           = f"Anomaly Detection : aucun signal bloquant (risk={anomaly_report.risk_level})",
            )

        ticket = self.hitl_queue.submit(
            client_id         = client_id,
            reason            = "; ".join(s.description for s in anomaly_report.signals) or "Anomalie détectée",
            confidence_before = round(max(0.0, 1.0 - anomaly_report.combined_score), 4),
            features_pending  = features,
            source            = TICKET_SOURCE_ANOMALY,
            signal_types      = sorted({s.signal_type for s in anomaly_report.signals}),
        )

        if auto_resolve_callback:
            auto_resolve_callback(self.hitl_queue, ticket)

        return self.hitl_queue.get_decision(ticket.ticket_id)
