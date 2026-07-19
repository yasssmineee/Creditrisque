"""
snapshot_manager.py — Snapshot Manager
========================================

Never overwrite. Always create new snapshot.
"""
from __future__ import annotations
import json, uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent

@dataclass
class ClientSnapshot:
    snapshot_id:      str
    client_id:        str
    snapshot_date:    str
    segment:          str
    feature_version:  str
    model_version:    str
    features:         dict
    scores:           dict = field(default_factory=dict)
    decision:         str | None = None
    source_documents: list[str] = field(default_factory=list)
    provenance:       list[dict] = field(default_factory=list)
    overall_confidence: float = 1.0
    created_at:       str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict: return asdict(self)


class SnapshotManager:
    def __init__(self, feature_version: str = "v2.0_global", model_version: str = "phase3_v2"):
        self.feature_version = feature_version
        self.model_version   = model_version
        self._cache: dict[str, list[ClientSnapshot]] = {}
        self._dir = ROOT / "logs" / "snapshots"
        self._dir.mkdir(parents=True, exist_ok=True)

    def create(
        self,
        client_id:        str,
        segment:          str,
        features:         dict,
        scores:           dict | None = None,
        decision:         str | None = None,
        source_documents: list[str] | None = None,
        provenance:       list | None = None,
        overall_confidence: float = 1.0,
    ) -> ClientSnapshot:
        snap = ClientSnapshot(
            snapshot_id       = str(uuid.uuid4()),
            client_id         = client_id,
            snapshot_date     = datetime.now().strftime("%Y-%m-%d"),
            segment           = segment,
            feature_version   = self.feature_version,
            model_version     = self.model_version,
            features          = {k: v for k, v in features.items() if isinstance(v, (int, float, str, bool, type(None)))},
            scores            = scores or {},
            decision          = decision,
            source_documents  = source_documents or [],
            provenance        = [asdict(p) if hasattr(p, '__dataclass_fields__') else p for p in (provenance or [])],
            overall_confidence= overall_confidence,
        )
        if client_id not in self._cache:
            self._cache[client_id] = []
        self._cache[client_id].append(snap)
        self._save(snap)
        return snap

    def get_history(self, client_id: str) -> list[ClientSnapshot]:
        if client_id not in self._cache:
            self._load(client_id)
        return sorted(self._cache.get(client_id, []), key=lambda s: s.snapshot_date)

    def get_latest(self, client_id: str) -> ClientSnapshot | None:
        h = self.get_history(client_id)
        return h[-1] if h else None

    def _save(self, snap: ClientSnapshot) -> None:
        p = self._dir / snap.client_id
        p.mkdir(parents=True, exist_ok=True)
        with open(p / "snapshots.jsonl", "a") as f:
            f.write(json.dumps(snap.to_dict(), ensure_ascii=False, default=str) + "\n")

    def _load(self, client_id: str) -> None:
        p = self._dir / client_id / "snapshots.jsonl"
        if not p.exists(): return
        snaps = []
        with open(p) as f:
            for line in f:
                line = line.strip()
                if line:
                    try: snaps.append(ClientSnapshot(**json.loads(line)))
                    except Exception: pass
        self._cache[client_id] = snaps
