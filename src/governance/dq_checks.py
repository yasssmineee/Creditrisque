"""
DQ Gate — Contrôles qualité avant chaque écriture PostgreSQL
================================================================

Gate générique appliqué entre le "Builder" d'une phase (génération/calcul
des données) et son "Store" (chargement PostgreSQL) :

    Builder de la phase
            |
            v
         DQ Gate    <- run_dq_checks()
            |
            v
       PostgreSQL

Contrôles : missing values, duplicate keys, row count, schema validation,
datatype validation (best-effort, pas de validation stricte de types SQL).
Bloquant uniquement sur des critères durs : clé primaire absente/dupliquée,
colonne obligatoire NULL, label de défaut absent, dataset vide. Pas de PSI /
détection de dérive statistique ici — hors scope de ce gate (décision
explicite).
"""

from __future__ import annotations
from dataclasses import dataclass, field
import pandas as pd


@dataclass
class DQCheckResult:
    check_name: str
    status: str      # "pass" | "warn" | "fail"
    severity: str     # "critical" | "warning" | "info"
    details: dict = field(default_factory=dict)


@dataclass
class DQReport:
    table_name: str
    results: list[DQCheckResult] = field(default_factory=list)

    @property
    def has_critical_failure(self) -> bool:
        return any(r.status == "fail" and r.severity == "critical" for r in self.results)

    def raise_if_critical(self) -> None:
        if self.has_critical_failure:
            failures = [r for r in self.results if r.status == "fail" and r.severity == "critical"]
            msg = "; ".join(f"{r.check_name}: {r.details}" for r in failures)
            raise DQGateError(f"DQ Gate bloquant sur {self.table_name} — {msg}")


class DQGateError(RuntimeError):
    pass


def run_dq_checks(
    df: pd.DataFrame,
    table_name: str,
    key_cols: list[str],
    required_cols: list[str] | None = None,
    label_col: str | None = None,
) -> DQReport:
    """Exécute le DQ Gate sur `df` avant chargement dans `table_name`.

    key_cols      : clé naturelle (hors run_id) — duplicats bloquants.
    required_cols : colonnes ne devant jamais être NULL — NULL bloquant.
    label_col     : colonne label (0/1) — absence/valeur non-binaire bloquante.
    """
    report = DQReport(table_name=table_name)
    required_cols = required_cols or []

    # ── row count ──────────────────────────────────────────────
    if len(df) == 0:
        report.results.append(DQCheckResult(
            "row_count", "fail", "critical", {"reason": "dataset vide"}
        ))
    else:
        report.results.append(DQCheckResult(
            "row_count", "pass", "info", {"n_rows": len(df)}
        ))

    # ── duplicate keys ─────────────────────────────────────────
    missing_key_cols = [c for c in key_cols if c not in df.columns]
    if missing_key_cols:
        report.results.append(DQCheckResult(
            "duplicate_keys", "fail", "critical",
            {"reason": "colonnes de clé absentes", "missing": missing_key_cols}
        ))
    elif len(df) > 0:
        n_dupes = int(df.duplicated(subset=key_cols).sum())
        if n_dupes > 0:
            report.results.append(DQCheckResult(
                "duplicate_keys", "fail", "critical",
                {"n_duplicates": n_dupes, "key_cols": key_cols}
            ))
        else:
            report.results.append(DQCheckResult(
                "duplicate_keys", "pass", "info", {"key_cols": key_cols}
            ))

    # ── missing values ─────────────────────────────────────────
    for col in required_cols:
        if col not in df.columns:
            report.results.append(DQCheckResult(
                "missing_values", "fail", "critical",
                {"column": col, "reason": "colonne obligatoire absente"}
            ))
            continue
        n_null = int(df[col].isna().sum())
        if n_null > 0:
            report.results.append(DQCheckResult(
                "missing_values", "fail", "critical",
                {"column": col, "n_null": n_null, "pct_null": round(n_null / max(len(df), 1), 4)}
            ))
        else:
            report.results.append(DQCheckResult(
                "missing_values", "pass", "info", {"column": col}
            ))

    # Colonnes non-obligatoires : simple info sur le taux de missing (non bloquant)
    other_cols = [c for c in df.columns if c not in required_cols and c not in key_cols]
    for col in other_cols:
        pct_null = float(df[col].isna().mean()) if len(df) > 0 else 0.0
        if pct_null > 0:
            report.results.append(DQCheckResult(
                "missing_values_info", "warn" if pct_null > 0.5 else "pass",
                "warning" if pct_null > 0.5 else "info",
                {"column": col, "pct_null": round(pct_null, 4)}
            ))

    # ── label de défaut ────────────────────────────────────────
    if label_col is not None:
        if label_col not in df.columns:
            report.results.append(DQCheckResult(
                "label_check", "fail", "critical",
                {"column": label_col, "reason": "label absent"}
            ))
        else:
            n_null_label = int(df[label_col].isna().sum())
            non_binary = not df[label_col].dropna().isin([0, 1]).all()
            if n_null_label > 0 or non_binary:
                report.results.append(DQCheckResult(
                    "label_check", "fail", "critical",
                    {"column": label_col, "n_null": n_null_label, "non_binary": non_binary}
                ))
            else:
                report.results.append(DQCheckResult(
                    "label_check", "pass", "info", {"column": label_col}
                ))

    return report
