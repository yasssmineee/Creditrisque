"""
Audit Trail — Gouvernance transversale
========================================

Journal d'audit append-only avec chaînage cryptographique SHA-256.
Chaque entrée contient le hash de l'entrée précédente, ce qui rend
toute modification, insertion ou suppression détectable mécaniquement.

Ce module est actif dès la Phase 1 et enrichi à chaque phase suivante.
Il couvre toutes les opérations du pipeline : ingestion, transformation,
entraînement des modèles, décisions, overrides.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path


class EventType(str, Enum):
    DATA_INGESTION      = "DATA_INGESTION"
    DATA_TRANSFORMATION = "DATA_TRANSFORMATION"
    DATA_VALIDATION     = "DATA_VALIDATION"
    MODEL_TRAINING      = "MODEL_TRAINING"
    MODEL_VALIDATION    = "MODEL_VALIDATION"
    MODEL_PREDICTION    = "MODEL_PREDICTION"
    SHAP_EXPLANATION    = "SHAP_EXPLANATION"
    DECISION            = "DECISION"
    OVERRIDE            = "OVERRIDE"
    GOVERNANCE_CHECK    = "GOVERNANCE_CHECK"
    SYSTEM              = "SYSTEM"


class AuditTrailError(Exception):
    pass


class AuditTrail:
    """Journal append-only chaîné par hash SHA-256.

    Chaque entrée stocke :
    - Un identifiant unique (UUID v4)
    - L'horodatage UTC
    - L'acteur (ex: "system:data_layer", "user:analyst")
    - Le type d'événement
    - Le module source
    - La charge utile (payload dict libre)
    - Le hash SHA-256 de l'entrée précédente

    La méthode verify_integrity() recalcule toute la chaîne depuis
    le début et détecte toute altération a posteriori.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.touch()

    def _last_hash(self) -> str:
        """Retourne le hash de la dernière entrée, ou hash de la chaîne vide
        pour la première entrée."""
        last_line = None
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    last_line = line
        if last_line is None:
            return hashlib.sha256(b"").hexdigest()
        return json.loads(last_line)["entry_hash"]

    def log(
        self,
        actor: str,
        event_type: EventType,
        module: str,
        payload: dict,
    ) -> dict:
        previous_hash = self._last_hash()
        entry = {
            "entry_id": str(uuid.uuid4()),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "actor": actor,
            "event_type": event_type.value,
            "module": module,
            "payload": payload,
            "previous_hash": previous_hash,
        }
        entry_json = json.dumps(entry, ensure_ascii=False, sort_keys=True)
        entry["entry_hash"] = hashlib.sha256(entry_json.encode()).hexdigest()

        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        return entry

    def verify_integrity(self) -> bool:
        """Vérifie l'intégrité de toute la chaîne depuis le début.
        Lève AuditTrailError si une altération est détectée."""
        entries = []
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    entries.append(json.loads(line))

        if not entries:
            return True

        expected_previous = hashlib.sha256(b"").hexdigest()
        for i, entry in enumerate(entries):
            if entry["previous_hash"] != expected_previous:
                raise AuditTrailError(
                    f"Intégrité compromise à l'entrée {i} "
                    f"(id={entry.get('entry_id')})"
                )
            reconstructed = {k: v for k, v in entry.items() if k != "entry_hash"}
            computed_hash = hashlib.sha256(
                json.dumps(reconstructed, ensure_ascii=False, sort_keys=True).encode()
            ).hexdigest()
            if computed_hash != entry["entry_hash"]:
                raise AuditTrailError(
                    f"Hash invalide à l'entrée {i} "
                    f"(id={entry.get('entry_id')})"
                )
            expected_previous = entry["entry_hash"]

        return True

    def count(self) -> int:
        count = 0
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    count += 1
        return count
