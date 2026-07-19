"""
run_phase2a.py — Phase 2a : Génération synthétique complète
=============================================================

Exécute le Credit Risk Simulation Engine selon l'architecture DAG à 8 niveaux.

Étapes :
  1. Macro Baseline (Niveau 0)
  2. Calibration empirique de β₀ (vérification taux cible sur sous-échantillon)
  3. Génération Retail complète (Niveaux 1-5)
  4. Génération Corporate complète (Niveaux 1-5)
  5. Recovery / LGD / EAD (Niveau 7)
  6. Validation Layer (Niveau 8 — 14 checks automatiques)
  7. Sauvegarde des parquets + journalisation gouvernance

Outputs :
  data/processed/macro_baseline.parquet
  data/processed/retail_credit_accounts.parquet
  data/processed/retail_credit_monthly_panel.parquet
  data/processed/corporate_credit_accounts.parquet
  data/processed/corporate_rating_quarterly_panel.parquet
  data/processed/fact_defaults_recovery.parquet
"""

from __future__ import annotations
import sys, json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.append(str(PROJECT_ROOT / "src"))

import numpy as np
import pandas as pd
from governance import AuditTrail, EventType, DataLineage, hash_dataframe
from synthetic.macro_generator import generate_macro_baseline
from synthetic.retail_generator import generate_retail_accounts, simulate_dpd_panel
from synthetic.corporate_generator import build_corporate_universe, simulate_rating_panel
from synthetic.recovery_generator import generate_recovery
from synthetic.validation_layer import run_validation, print_validation_report
import synthetic.config as cfg
from data_engineering import (
    managed_connection, start_run, complete_run, read_client_segments,
    load_dim_time, load_dim_macro, load_dim_client, load_dim_product,
    load_fact_credit_accounts, load_fact_monthly_dpd_panel,
    load_fact_quarterly_rating_panel, load_fact_defaults_recovery,
    enforce_dq_gate,
)

PROC = PROJECT_ROOT / "data" / "processed"
DOCS = PROJECT_ROOT / "docs"
LOGS = PROJECT_ROOT / "logs"


def calibrate_beta0(client_segments, macro_df, target_rate=0.07, n_sample=5000, tolerance=0.015):
    """Calibration empirique de β₀ sur sous-échantillon."""
    print(f"\n  Calibration β₀ — cible: {target_rate:.0%} ± {tolerance:.0%}")
    retail_mini = client_segments[client_segments["segment"] == "RETAIL"].head(n_sample)

    beta0_candidates = [-4.0, -3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]
    best_beta0 = -1.0
    best_diff  = float("inf")

    for b0 in beta0_candidates:
        acc_mini  = generate_retail_accounts(retail_mini, macro_df, beta0_override=b0)
        pan_mini  = simulate_dpd_panel(acc_mini, macro_df)
        n_def     = pan_mini[pan_mini["is_default"]]["account_id"].nunique()
        rate      = n_def / len(acc_mini)
        diff      = abs(rate - target_rate)
        print(f"    β₀={b0:+.1f} → taux={rate:.2%} (diff={diff:.2%})")
        if diff < best_diff:
            best_diff  = diff
            best_beta0 = b0

    print(f"  β₀ retenu : {best_beta0} (diff cible = {best_diff:.2%})")
    return best_beta0


def main():
    print("=" * 70)
    print("PHASE 2a — Credit Risk Simulation Engine (DAG à 8 niveaux)")
    print("=" * 70)

    with managed_connection() as run_conn:
        run_id = start_run(run_conn, "phase2a")

    try:
        n_loaded = _run(run_id)
    except Exception:
        with managed_connection() as fail_conn:
            complete_run(fail_conn, run_id, "failed")
        raise
    else:
        with managed_connection() as conn:
            complete_run(conn, run_id, "success", row_count=n_loaded)


def _run(run_id: int) -> int:
    audit  = AuditTrail(LOGS / "audit_trail.jsonl")
    lineage = DataLineage(LOGS / "data_lineage.jsonl")
    PROC.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)

    with managed_connection() as conn:
        segments = read_client_segments(conn)
    audit.log("system:phase2a", EventType.DATA_INGESTION, "run_phase2a",
              {"source": "staging.stg_client_segments", "n_rows": len(segments)})

    # ── Niveau 0 : Macro Baseline ─────────────────────────────────────────
    print("\n[1/6] Génération de la trajectoire Macro Baseline (60 mois) ...")
    macro_df = generate_macro_baseline()
    macro_df.to_parquet(PROC / "macro_baseline.parquet", index=False)
    print(f"  Taux directeur BCEAO moyen: {macro_df['taux_directeur_bceao'].mean():.2%}")
    print(f"  Croissance PIB moyenne:     {macro_df['croissance_pib_annualisee'].mean():.2%}")
    audit.log("system:phase2a", EventType.DATA_TRANSFORMATION, "synthetic.macro_generator",
              {"n_months": len(macro_df), "hash": hash_dataframe(macro_df)})

    # ── Calibration β₀ ────────────────────────────────────────────────────
    print("\n[2/6] Calibration empirique de β₀ ...")
    beta0_calibre = calibrate_beta0(segments, macro_df, target_rate=cfg.RETAIL_DEFAULT_RATE_TARGET)

    # ── Niveaux 1-5 Retail ────────────────────────────────────────────────
    print("\n[3/6] Génération Retail complète (Niveaux 1-5) ...")
    retail_accounts = generate_retail_accounts(segments, macro_df, beta0_override=beta0_calibre)
    retail_panel    = simulate_dpd_panel(retail_accounts, macro_df)

    n_def_retail  = retail_panel[retail_panel["is_default"]]["account_id"].nunique()
    rate_retail   = n_def_retail / len(retail_accounts)
    print(f"  Comptes Retail générés : {len(retail_accounts):,}")
    print(f"  Taux de défaut cumulé  : {rate_retail:.2%} (cible: {cfg.RETAIL_DEFAULT_RATE_TARGET:.0%})")
    print(f"  PD initiale moyenne    : {retail_accounts['pd_initiale'].mean():.4f}")

    retail_accounts.to_parquet(PROC / "retail_credit_accounts.parquet", index=False)
    retail_panel.to_parquet(PROC / "retail_credit_monthly_panel.parquet", index=False)
    audit.log("system:phase2a", EventType.DATA_TRANSFORMATION, "synthetic.retail_generator",
              {"n_accounts": len(retail_accounts), "n_panel_rows": len(retail_panel),
               "default_rate": rate_retail})

    # ── Niveaux 1-5 Corporate ─────────────────────────────────────────────
    print("\n[4/6] Génération Corporate (Niveaux 1-5) ...")
    corp_accounts  = build_corporate_universe(segments, macro_df)
    corp_panel     = simulate_rating_panel(corp_accounts, macro_df)

    n_def_corp   = corp_panel[corp_panel["is_default"]]["account_id"].nunique()
    rate_corp    = n_def_corp / len(corp_accounts)
    mix_corp     = corp_accounts["credit_amount_xof"].sum() / (
        retail_accounts["credit_amount_xof"].sum() + corp_accounts["credit_amount_xof"].sum()
    )
    print(f"  Comptes Corporate     : {len(corp_accounts):,} (réels: {corp_accounts['is_real_client'].sum()})")
    print(f"  Taux de défaut cumulé : {rate_corp:.2%} (cible: {cfg.CORPORATE_DEFAULT_RATE_TARGET:.0%})")
    print(f"  Mix de valeur Corporate: {mix_corp:.2%} (cible: {cfg.CORPORATE_VALUE_MIX_TARGET:.0%})")

    corp_accounts.to_parquet(PROC / "corporate_credit_accounts.parquet", index=False)
    corp_panel.to_parquet(PROC / "corporate_rating_quarterly_panel.parquet", index=False)
    audit.log("system:phase2a", EventType.DATA_TRANSFORMATION, "synthetic.corporate_generator",
              {"n_accounts": len(corp_accounts), "n_panel_rows": len(corp_panel),
               "default_rate": rate_corp, "mix_corp": mix_corp})

    # ── Niveau 7 : Recovery / LGD / EAD ──────────────────────────────────
    print("\n[5/6] Génération Recovery / LGD / EAD (Niveau 7) ...")
    recovery_retail = generate_recovery(retail_accounts, retail_panel, macro_df, "RETAIL")
    recovery_corp   = generate_recovery(corp_accounts, corp_panel, macro_df, "CORPORATE")
    recovery_all    = pd.concat([recovery_retail, recovery_corp], ignore_index=True)

    n_lgd_violations = ((recovery_all["lgd_observed"] < 0) | (recovery_all["lgd_observed"] > 1)).sum()
    if n_lgd_violations > 0:
        raise AssertionError(f"FATAL: {n_lgd_violations} violations LGD hors [0,1] — vérifier la formule recovery")

    print(f"  Défauts Retail avec recovery : {len(recovery_retail)}")
    print(f"  Défauts Corporate avec recovery: {len(recovery_corp)}")
    print(f"  LGD moyen global : {recovery_all['lgd_observed'].mean():.2%}")
    print(f"  Violations LGD [0,1] : {n_lgd_violations} ✅")

    recovery_all.to_parquet(PROC / "fact_defaults_recovery.parquet", index=False)

    # ── Niveau 8 : Validation Layer ───────────────────────────────────────
    print("\n[6/7] Validation Layer (14 checks automatiques) ...")
    validation_results = run_validation(
        retail_accounts, retail_panel,
        corp_accounts, corp_panel,
        recovery_all,
    )
    print_validation_report(validation_results)

    n_pass = sum(1 for r in validation_results if r["status"] == "PASS")
    n_fail = sum(1 for r in validation_results if r["status"] == "FAIL")

    if n_fail > 0:
        print(f"\n⚠️  {n_fail} checks FAILED — réviser les paramètres de calibration")

    audit.log("system:phase2a", EventType.DATA_VALIDATION, "synthetic.validation_layer",
              {"n_checks": len(validation_results), "n_pass": n_pass, "n_fail": n_fail,
               "checks": validation_results})

    # ── DQ Gate + Chargement PostgreSQL (staging.dim_*/fact_*) ────────────
    print("\n[7/7] DQ Gate + Chargement PostgreSQL (staging) ...")
    n_loaded = 0
    with managed_connection() as conn:
        enforce_dq_gate(conn, run_id, "phase2a", retail_accounts, "staging.fact_credit_accounts[RETAIL]",
                         key_cols=["account_id"], required_cols=["account_id", "CODECLIENT", "credit_amount_xof", "annual_rate"])
        enforce_dq_gate(conn, run_id, "phase2a", corp_accounts, "staging.fact_credit_accounts[CORPORATE]",
                         key_cols=["account_id"], required_cols=["account_id", "CODECLIENT", "credit_amount_xof", "z_score_initial"])
        enforce_dq_gate(conn, run_id, "phase2a", retail_panel, "staging.fact_monthly_dpd_panel",
                         key_cols=["account_id", "month"], required_cols=["account_id", "month", "dpd_state"])
        enforce_dq_gate(conn, run_id, "phase2a", corp_panel, "staging.fact_quarterly_rating_panel",
                         key_cols=["account_id", "quarter"], required_cols=["account_id", "quarter", "rating"])
        enforce_dq_gate(conn, run_id, "phase2a", recovery_all, "staging.fact_defaults_recovery",
                         key_cols=["account_id"], required_cols=["account_id", "lgd_observed"])

        n_loaded += load_dim_time(conn)
        n_loaded += load_dim_macro(conn, run_id, macro_df)
        n_loaded += load_dim_client(conn, run_id, segments, corp_accounts)
        n_loaded += load_dim_product(conn)
        n_loaded += load_fact_credit_accounts(conn, run_id, retail_accounts, corp_accounts)
        n_loaded += load_fact_monthly_dpd_panel(conn, run_id, retail_panel)
        n_loaded += load_fact_quarterly_rating_panel(conn, run_id, corp_panel)
        n_loaded += load_fact_defaults_recovery(conn, run_id, recovery_all)
    print(f"  staging.* : {n_loaded:,} lignes chargées (run_id={run_id})")

    # ── Résumé ────────────────────────────────────────────────────────────
    summary = {
        "beta0_calibre": float(cfg.PD_LATENTE_BETA_0),
        "retail": {
            "n_accounts": len(retail_accounts),
            "default_rate": float(rate_retail),
            "default_rate_target": cfg.RETAIL_DEFAULT_RATE_TARGET,
        },
        "corporate": {
            "n_accounts": len(corp_accounts),
            "n_real": int(corp_accounts["is_real_client"].sum()),
            "default_rate": float(rate_corp),
            "default_rate_target": cfg.CORPORATE_DEFAULT_RATE_TARGET,
            "mix_corp": float(mix_corp),
            "mix_corp_target": cfg.CORPORATE_VALUE_MIX_TARGET,
        },
        "recovery": {
            "n_events": len(recovery_all),
            "lgd_mean": float(recovery_all["lgd_observed"].mean()),
            "lgd_violations": int(n_lgd_violations),
        },
        "validation": {
            "n_pass": n_pass,
            "n_fail": n_fail,
            "checks": validation_results,
        },
    }
    (DOCS / "phase2a_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str)
    )

    print("\n" + "=" * 70)
    print("PHASE 2a TERMINÉE")
    print(f"  Comptes Retail       : {len(retail_accounts):,}")
    print(f"  Comptes Corporate    : {len(corp_accounts):,}")
    print(f"  Défauts avec recovery: {len(recovery_all)}")
    print(f"  Validation           : {n_pass}/{len(validation_results)} checks PASS")
    print("=" * 70)

    return n_loaded


if __name__ == "__main__":
    main()
