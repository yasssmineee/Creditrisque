"""
Model Inventory — Gouvernance transversale
============================================

Registre centralisé de tous les modèles du pipeline avec gestion des statuts
et séparation des rôles vérifiée mécaniquement.

La règle de séparation est implémentée comme une contrainte de code,
pas seulement documentée : un modèle ne peut pas passer en VALIDATED
ou PRODUCTION si le validateur est la même personne que le propriétaire.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path


class ModelStatus(str, Enum):
    DEVELOPMENT  = "DEVELOPMENT"
    VALIDATION   = "VALIDATION"
    VALIDATED    = "VALIDATED"
    PRODUCTION   = "PRODUCTION"
    RETIRED      = "RETIRED"


class ModelSegment(str, Enum):
    RETAIL      = "RETAIL"
    CORPORATE   = "CORPORATE"
    PORTFOLIO   = "PORTFOLIO"
    ALL         = "ALL"


class ModelInventoryError(Exception):
    pass


class ModelRecord:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

    def to_dict(self) -> dict:
        return self.__dict__


class ModelInventory:
    """Registre des modèles du pipeline.

    Statuts possibles : DEVELOPMENT → VALIDATION → VALIDATED → PRODUCTION → RETIRED
    Règle de séparation : independent_validator != owner pour passer à VALIDATED.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text("{}", encoding="utf-8")

    def _load(self) -> dict:
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _save(self, data: dict) -> None:
        self.path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def register_model(
        self,
        model_name: str,
        model_version: str,
        model_family: str,
        algorithm: str,
        segment: ModelSegment,
        owner: str,
        training_data_hash: str,
        mlflow_run_id: str | None = None,
        notes: str = "",
    ) -> ModelRecord:
        data = self._load()
        model_id = str(uuid.uuid4())[:8].upper()
        record = {
            "model_id": model_id,
            "model_name": model_name,
            "model_version": model_version,
            "model_family": model_family,
            "algorithm": algorithm,
            "segment": segment.value if isinstance(segment, ModelSegment) else segment,
            "status": ModelStatus.DEVELOPMENT.value,
            "owner": owner,
            "independent_validator": None,
            "training_data_hash": training_data_hash,
            "mlflow_run_id": mlflow_run_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "notes": notes,
        }
        data[model_id] = record
        self._save(data)
        return ModelRecord(**record)

    def update_status(
        self,
        model_id: str,
        new_status: ModelStatus,
        updated_by: str,
        independent_validator: str | None = None,
    ) -> ModelRecord:
        data = self._load()
        if model_id not in data:
            raise ModelInventoryError(f"Modèle {model_id} introuvable.")

        record = data[model_id]

        if new_status in (ModelStatus.VALIDATED, ModelStatus.PRODUCTION):
            validator = independent_validator or record.get("independent_validator")
            if not validator:
                raise ModelInventoryError(
                    f"Passage à {new_status.value} impossible : "
                    f"independent_validator requis."
                )
            if validator == record["owner"]:
                raise ModelInventoryError(
                    f"Passage à {new_status.value} impossible : "
                    f"le validateur ne peut pas être le propriétaire du modèle "
                    f"(séparation des rôles)."
                )
            record["independent_validator"] = validator

        record["status"] = new_status.value
        record["updated_at"] = datetime.now(timezone.utc).isoformat()
        record["updated_by"] = updated_by
        data[model_id] = record
        self._save(data)
        return ModelRecord(**record)

    def get(self, model_id: str) -> dict:
        data = self._load()
        if model_id not in data:
            raise ModelInventoryError(f"Modèle {model_id} introuvable.")
        return data[model_id]

    def list_all(self) -> list[dict]:
        return list(self._load().values())

    def count(self) -> int:
        return len(self._load())
