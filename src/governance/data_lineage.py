"""
Data Lineage — Gouvernance transversale
=========================================

Graphe de provenance des datasets : chaque dataset produit dans le pipeline
enregistre ses sources (parents), sa transformation, et son hash d'intégrité.
Permet de retracer l'origine de n'importe quelle donnée produite par le pipeline.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def hash_file(path: Path) -> str:
    """Hash SHA-256 d'un fichier sur disque."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_dataframe(df: pd.DataFrame) -> str:
    """Hash SHA-256 reproductible d'un DataFrame pandas."""
    return hashlib.sha256(
        pd.util.hash_pandas_object(df, index=True).values.tobytes()
    ).hexdigest()


class DataLineage:
    """Registre de provenance des datasets produits par le pipeline.

    Chaque appel à register() crée une entrée JSONL avec :
    - Le nom du dataset
    - Son hash d'intégrité
    - Ses datasets parents (sources)
    - La transformation appliquée
    - Le module responsable
    - Les dimensions (rows × columns)
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.touch()

    def register(
        self,
        dataset_name: str,
        dataset_version_hash: str,
        source_type: str,
        transformation: str,
        module: str,
        parents: list[dict],
        row_count: int,
        column_count: int,
    ) -> dict:
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_name": dataset_name,
            "dataset_version_hash": dataset_version_hash,
            "source_type": source_type,
            "transformation": transformation,
            "module": module,
            "parents": parents,
            "row_count": row_count,
            "column_count": column_count,
        }
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def count(self) -> int:
        count = 0
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    count += 1
        return count
