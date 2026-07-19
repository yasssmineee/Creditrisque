"""
client_manager.py — Client Lifecycle Manager
=============================================

Gestion du cycle de vie complet d'un client bancaire.

États du cycle de vie :
  NEW_CLIENT          → premier contact, aucun historique
  EXISTING_CLIENT     → client connu avec historique Feature Store
  NEW_LOAN_APPLICATION → client existant demandant un nouveau crédit
  LOAN_MONITORING     → suivi d'un crédit en cours
  PROFILE_UPDATE      → mise à jour des informations client

Principe fondamental :
  ❌ Jamais écraser les données existantes
  ✅ Toujours créer une nouvelle version (time-versioned data)
"""

from __future__ import annotations
import json
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent


class ClientLifecycleState(str, Enum):
    NEW_CLIENT           = "NEW_CLIENT"
    EXISTING_CLIENT      = "EXISTING_CLIENT"
    NEW_LOAN_APPLICATION = "NEW_LOAN_APPLICATION"
    LOAN_MONITORING      = "LOAN_MONITORING"
    PROFILE_UPDATE       = "PROFILE_UPDATE"


@dataclass
class ClientProfile:
    client_id:    str
    state:        ClientLifecycleState
    segment:      str          # "RETAIL" | "CORPORATE"
    created_at:   str
    updated_at:   str
    metadata:     dict = field(default_factory=dict)
    base_features: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["state"] = self.state.value
        return d


class ClientLifecycleManager:
    """Gestionnaire du cycle de vie client.

    Backend PostgreSQL (production) si `run_id` est fourni : le Feature
    Store est lu depuis `features.feature_retail_snapshots`/
    `feature_corporate_snapshots` (PostgreSQL, source officielle), et
    chaque `create`/`transition`/`update_features` persiste aussi dans
    `features.client_profiles` (état courant) et
    `features.client_profile_events` (historique des transitions), en plus
    du JSON par client sous `logs/` (conservé comme trace).

    Sans `run_id` (défaut), comportement strictement identique à avant :
    Feature Store synthétique lu depuis les parquets de trace, aucun appel
    PostgreSQL — utile pour les tests/démonstration hors base.
    """

    def __init__(self, run_id: int | None = None):
        self._profiles: dict[str, ClientProfile] = {}
        self._retail_fs:  pd.DataFrame | None = None
        self._corp_fs:    pd.DataFrame | None = None
        self.run_id = run_id
        self._load_feature_store()
        self._profile_dir = ROOT / "logs" / "client_profiles"
        self._profile_dir.mkdir(parents=True, exist_ok=True)

    def _load_feature_store(self) -> None:
        if self.run_id is not None:
            try:
                import sys
                sys.path.append(str(ROOT / "src"))
                from data_engineering import (
                    managed_connection, read_feature_retail_snapshots,
                    read_feature_corporate_snapshots,
                )
                with managed_connection() as conn:
                    self._retail_fs = read_feature_retail_snapshots(conn)
                    self._corp_fs   = read_feature_corporate_snapshots(conn)
                return
            except Exception as e:
                print(f"  ⚠️  features.* non disponible ({e}) — fallback parquet")

        proc = ROOT / "data" / "processed"
        try:
            self._retail_fs = pd.read_parquet(proc / "feature_retail_snapshots.parquet")
            self._corp_fs   = pd.read_parquet(proc / "feature_corporate_snapshots.parquet")
        except Exception:
            pass

    def find(self, client_id: str) -> ClientProfile | None:
        """Recherche un client dans le Feature Store ou le cache."""
        if client_id in self._profiles:
            return self._profiles[client_id]

        # Cherche dans le Feature Store Retail
        if self._retail_fs is not None:
            mask = self._retail_fs["account_id"] == client_id
            if mask.any():
                row = self._retail_fs[mask].sort_values("snapshot_age", ascending=False).iloc[0]
                features = {
                    k: float(v) if hasattr(v, "item") else v
                    for k, v in row.to_dict().items()
                    if not (isinstance(v, float) and pd.isna(v))
                }
                profile = ClientProfile(
                    client_id     = client_id,
                    state         = ClientLifecycleState.EXISTING_CLIENT,
                    segment       = "RETAIL",
                    created_at    = datetime.now().isoformat(),
                    updated_at    = datetime.now().isoformat(),
                    base_features = features,
                )
                self._profiles[client_id] = profile
                return profile

        # Cherche dans le Feature Store Corporate
        if self._corp_fs is not None:
            mask = self._corp_fs["account_id"] == client_id
            if mask.any():
                row = self._corp_fs[mask].sort_values("snapshot_age", ascending=False).iloc[0]
                features = {
                    k: float(v) if hasattr(v, "item") else v
                    for k, v in row.to_dict().items()
                    if not (isinstance(v, float) and pd.isna(v))
                }
                profile = ClientProfile(
                    client_id     = client_id,
                    state         = ClientLifecycleState.EXISTING_CLIENT,
                    segment       = "CORPORATE",
                    created_at    = datetime.now().isoformat(),
                    updated_at    = datetime.now().isoformat(),
                    base_features = features,
                )
                self._profiles[client_id] = profile
                return profile

        return None

    def exists(self, client_id: str) -> bool:
        return self.find(client_id) is not None

    def create(
        self,
        client_id: str | None = None,
        segment:   str = "RETAIL",
        metadata:  dict | None = None,
        state:     ClientLifecycleState = ClientLifecycleState.NEW_CLIENT,
    ) -> ClientProfile:
        """Crée un nouveau profil client."""
        cid = client_id or f"NEW_{segment[:3]}_{uuid.uuid4().hex[:8].upper()}"
        profile = ClientProfile(
            client_id  = cid,
            state      = state,
            segment    = segment,
            created_at = datetime.now().isoformat(),
            updated_at = datetime.now().isoformat(),
            metadata   = metadata or {},
        )
        self._profiles[cid] = profile
        self._persist(profile)
        self._persist_event(cid, None, state.value, metadata)
        return profile

    def transition(
        self,
        client_id: str,
        new_state: ClientLifecycleState,
        metadata:  dict | None = None,
    ) -> ClientProfile | None:
        """Change l'état du cycle de vie d'un client."""
        profile = self.find(client_id)
        if profile is None:
            return None
        old_state = profile.state.value
        profile.state      = new_state
        profile.updated_at = datetime.now().isoformat()
        if metadata:
            profile.metadata.update(metadata)
        self._persist(profile)
        self._persist_event(client_id, old_state, new_state.value, metadata)
        return profile

    def update_features(self, client_id: str, new_features: dict) -> ClientProfile | None:
        """Met à jour les features sans écraser les anciennes."""
        profile = self.find(client_id)
        if profile is None:
            return None
        profile.base_features.update({
            k: v for k, v in new_features.items()
            if isinstance(v, (int, float, str, bool, type(None)))
        })
        profile.updated_at = datetime.now().isoformat()
        self._persist(profile)
        return profile

    def get_history(self, client_id: str, segment: str = "RETAIL") -> pd.DataFrame:
        """Retourne tous les snapshots historiques d'un client."""
        fs = self._retail_fs if segment == "RETAIL" else self._corp_fs
        if fs is None:
            return pd.DataFrame()
        return fs[fs["account_id"] == client_id].sort_values("snapshot_age")

    def _persist(self, profile: ClientProfile) -> None:
        path = self._profile_dir / f"{profile.client_id}.json"
        path.write_text(
            json.dumps(profile.to_dict(), indent=2, ensure_ascii=False, default=str)
        )
        if self.run_id is not None:
            try:
                import sys
                sys.path.append(str(ROOT / "src"))
                from data_engineering import managed_connection, upsert_client_profile
                with managed_connection() as conn:
                    upsert_client_profile(conn, self.run_id, profile)
            except Exception as e:
                print(f"  ⚠️  features.client_profiles non disponible ({e}) — JSON seul actif")

    def _persist_event(self, client_id: str, old_state: str | None, new_state: str,
                        metadata: dict | None) -> None:
        if self.run_id is None:
            return
        try:
            import sys
            sys.path.append(str(ROOT / "src"))
            from data_engineering import managed_connection, load_client_profile_event
            with managed_connection() as conn:
                load_client_profile_event(conn, self.run_id, client_id, old_state, new_state, metadata)
        except Exception as e:
            print(f"  ⚠️  features.client_profile_events non disponible ({e})")
