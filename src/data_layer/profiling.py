"""
Profiling statistique — Data Layer
=====================================

Calcule les statistiques descriptives complètes sur le dataset nettoyé.
Ces statistiques constituent la référence baseline pour la détection
de drift en Phase 10 (Monitoring).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import numpy as np


def compute_profiling_report(depot_clean: pd.DataFrame, segments: pd.DataFrame) -> dict:
    """Calcule le rapport de profiling complet.

    Inclut : statistiques ENCOURS globales et par type de dépôt,
    distribution par agence, statistiques de segmentation.
    """
    report = {}

    # Stats ENCOURS globales
    encours = depot_clean["ENCOURS"]
    report["encours_global"] = {
        "count": int(encours.count()),
        "mean": float(encours.mean()),
        "median": float(encours.median()),
        "std": float(encours.std()),
        "min": float(encours.min()),
        "max": float(encours.max()),
        "p25": float(encours.quantile(0.25)),
        "p75": float(encours.quantile(0.75)),
        "p90": float(encours.quantile(0.90)),
        "p95": float(encours.quantile(0.95)),
        "p99": float(encours.quantile(0.99)),
        "pct_negatifs": float((encours < 0).mean()),
        "pct_nuls": float((encours == 0).mean()),
        "total_xof": float(encours.sum()),
    }

    # Stats par type de dépôt
    report["par_type_depot"] = {}
    for t, grp in depot_clean.groupby("TYPE_DE_DEPOT")["ENCOURS"]:
        report["par_type_depot"][t] = {
            "n_comptes": int(len(grp)),
            "mean": float(grp.mean()),
            "median": float(grp.median()),
            "max": float(grp.max()),
            "total_xof": float(grp.sum()),
        }

    # Stats segmentation
    corp = segments[segments["segment"] == "CORPORATE"]
    retail = segments[segments["segment"] == "RETAIL"]
    report["segmentation"] = {
        "seuil_corporate_xof": 50_000_000,
        "n_clients_total": int(len(segments)),
        "n_corporate": int(len(corp)),
        "n_retail": int(len(retail)),
        "pct_corporate": float(len(corp) / len(segments)),
        "encours_corporate_xof": float(corp["encours_total_xof"].sum()),
        "encours_retail_xof": float(retail["encours_total_xof"].sum()),
        "part_encours_corporate": float(
            corp["encours_total_xof"].sum()
            / segments["encours_total_xof"].sum()
        ),
        "encours_corporate_median_xof": float(corp["encours_total_xof"].median()),
        "encours_corporate_min_xof": float(corp["encours_total_xof"].min()),
        "encours_retail_max_xof": float(retail["encours_total_xof"].max()),
    }

    # Distribution par agence (top 10)
    report["top_agences"] = (
        depot_clean.groupby("AGENCE")["ENCOURS"]
        .agg(n_comptes="count", encours_total="sum")
        .sort_values("encours_total", ascending=False)
        .head(10)
        .reset_index()
        .to_dict("records")
    )

    return report


def save_profiling_report(report: dict, output_path: Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )
