"""
external_providers.py — External Data Providers (API-ready)
============================================================
"""
from __future__ import annotations
import json, random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path

ROOT    = Path(__file__).resolve().parent.parent.parent
EXT_DIR = ROOT / "data" / "external"


@dataclass
class CreditBureauResult:
    client_id: str; score: int; incidents_count: int
    total_debt_xof: float; payment_history: str
    provider: str = "SimulatedCreditBureau"
    retrieved_at: str = field(default_factory=lambda: datetime.now().isoformat())

@dataclass
class MacroDataResult:
    date: str; taux_directeur: float; inflation: float
    croissance_pib: float; taux_chomage: float
    source: str = "SimulatedBCEAO"
    retrieved_at: str = field(default_factory=lambda: datetime.now().isoformat())

@dataclass
class WatchlistResult:
    client_id: str; is_flagged: bool
    flags: list[str] = field(default_factory=list)
    risk_level: str = "CLEAR"
    provider: str = "SimulatedWatchlist"
    retrieved_at: str = field(default_factory=lambda: datetime.now().isoformat())


class CreditBureauProvider(ABC):
    @abstractmethod
    def get_score(self, client_id: str) -> CreditBureauResult: ...

class MacroBCEAOProvider(ABC):
    @abstractmethod
    def get_latest(self) -> MacroDataResult: ...

class WatchlistProvider(ABC):
    @abstractmethod
    def check(self, client_id: str) -> WatchlistResult: ...


class SimulatedCreditBureauProvider(CreditBureauProvider):
    def __init__(self):
        data_path = EXT_DIR / "credit_bureau_sim.json"
        self._data = json.loads(data_path.read_text()) if data_path.exists() else {}

    def get_score(self, client_id: str) -> CreditBureauResult:
        if client_id in self._data:
            d = self._data[client_id]
            return CreditBureauResult(client_id=client_id, score=d.get("score", 650),
                incidents_count=d.get("incidents", 0), total_debt_xof=d.get("total_debt_xof", 0),
                payment_history=d.get("payment_history", "GOOD"))
        rng = random.Random(hash(client_id) % 10000)
        score = rng.randint(400, 820)
        return CreditBureauResult(client_id=client_id, score=score,
            incidents_count=max(0, rng.randint(-2, 3)),
            total_debt_xof=rng.uniform(0, 5_000_000),
            payment_history="EXCELLENT" if score > 750 else "GOOD" if score > 650 else "FAIR")


class SimulatedMacroBCEAOProvider(MacroBCEAOProvider):
    def get_latest(self) -> MacroDataResult:
        data_path = EXT_DIR / "macro_bceao_sim.json"
        if data_path.exists():
            data = json.loads(data_path.read_text())
            d = data[-1] if isinstance(data, list) else data
            return MacroDataResult(date=d.get("date","2026-06"),
                taux_directeur=d.get("taux_directeur",0.055), inflation=d.get("inflation",0.032),
                croissance_pib=d.get("croissance_pib",0.042), taux_chomage=d.get("taux_chomage",0.071))
        return MacroDataResult(date="2026-06", taux_directeur=0.055, inflation=0.032,
                               croissance_pib=0.042, taux_chomage=0.071)


class SimulatedWatchlistProvider(WatchlistProvider):
    def __init__(self):
        data_path = EXT_DIR / "watchlist_sim.json"
        self._flagged = set(json.loads(data_path.read_text()).get("flagged_ids", [])) \
                        if data_path.exists() else set()

    def check(self, client_id: str) -> WatchlistResult:
        flagged = client_id in self._flagged
        return WatchlistResult(client_id=client_id, is_flagged=flagged,
            flags=["WATCHLIST_MATCH"] if flagged else [], risk_level="SANCTION" if flagged else "CLEAR")


class ExternalDataLayer:
    def __init__(self):
        self.credit_bureau = SimulatedCreditBureauProvider()
        self.macro         = SimulatedMacroBCEAOProvider()
        self.watchlist     = SimulatedWatchlistProvider()

    def get_all(self, client_id: str) -> dict:
        cb    = self.credit_bureau.get_score(client_id)
        macro = self.macro.get_latest()
        wl    = self.watchlist.check(client_id)
        return {
            "credit_bureau_score":    cb.score,
            "credit_bureau_incidents":cb.incidents_count,
            "macro_taux_directeur":   macro.taux_directeur,
            "macro_inflation":        macro.inflation,
            "macro_croissance_pib":   macro.croissance_pib,
            "macro_taux_chomage":     macro.taux_chomage,
            "watchlist_flagged":      wl.is_flagged,
            "watchlist_risk_level":   wl.risk_level,
        }
