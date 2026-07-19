"""
run_phase7.py — Phase 7 : Profitability Engine (RAROC / EVA / Pricing)
=======================================================================

Calcule la rentabilité ajustée au risque pour tout le portefeuille :
  1. RAROC par compte et par segment
  2. EVA (Economic Value Added)
  3. Risk-based pricing (taux suggéré)
  4. Analyse sous stress (impact stress sur rentabilité)

Lecture risk.fact_ifrs9_ecl / features.* depuis PostgreSQL ; écriture
risk.fact_profitability (DQ Gate inclus).
"""
import sys, json
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent / "src"))

import pandas as pd
import numpy as np
import mlflow

from engines.profitability_engine import ProfitabilityEngine
from engines.stress_engine import StressEngine
from data_engineering import (
    managed_connection, start_run, complete_run, enforce_dq_gate,
    read_fact_ifrs9_ecl, read_feature_retail_snapshots, read_feature_corporate_snapshots,
    load_fact_profitability,
)

ROOT   = Path(__file__).resolve().parent
PROC   = ROOT / "data" / "processed"
MODELS = PROC / "models"
LOGS   = ROOT / "logs"


def main():
    with managed_connection() as run_conn:
        run_id = start_run(run_conn, "phase7")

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
    print("=" * 65)
    print("PHASE 7 — Profitability Engine (RAROC / EVA / Pricing)")
    print("=" * 65)

    # ── Chargement ─────────────────────────────────────────────
    print("\n[1/4] Chargement des résultats ECL Phase 5 (PostgreSQL) ...")
    with managed_connection() as conn:
        ecl_df    = read_fact_ifrs9_ecl(conn)
        retail_fs = read_feature_retail_snapshots(conn)
        corp_fs   = read_feature_corporate_snapshots(conn)

    snap_r = retail_fs[retail_fs["snapshot_age"] == retail_fs["snapshot_age"].max()]
    snap_c = corp_fs[corp_fs["snapshot_age"] == corp_fs["snapshot_age"].max()]

    rate_r = snap_r[["account_id","annual_rate"]].drop_duplicates("account_id")
    rate_c = snap_c[["account_id","annual_rate"]].drop_duplicates("account_id")
    rates  = pd.concat([rate_r, rate_c], ignore_index=True)

    ecl_enriched = ecl_df.merge(rates, on="account_id", how="left")
    ecl_enriched["annual_rate"] = ecl_enriched["annual_rate"].fillna(0.145)

    print(f"  {len(ecl_enriched):,} comptes | "
          f"Taux moyen Retail : {ecl_enriched[ecl_enriched['segment']=='RETAIL']['annual_rate'].mean():.2%} | "
          f"Corporate : {ecl_enriched[ecl_enriched['segment']=='CORPORATE']['annual_rate'].mean():.2%}")

    # ── MLflow ─────────────────────────────────────────────────
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlruns/mlflow.db'}")
    mlflow.set_experiment("credit_risk_uemoa_phase7")

    with mlflow.start_run(run_name="phase7_profitability"):

        # ── Profitability Engine Baseline ─────────────────────
        print("\n[2/4] Profitability Engine — Baseline")
        prof = ProfitabilityEngine(
            hurdle_retail    = 0.13,
            hurdle_corporate = 0.15,
            bceao_rate       = 0.055,
            spread_financing = 0.015,
            opex_rate        = 0.020,
            capital_ratio    = 0.080,
        )
        prof.fit(ecl_enriched, annual_rate_col="annual_rate")
        prof.print_report()

        k = prof.portfolio_kpis_
        mlflow.log_metric("raroc_portfolio_pct",   k["raroc_portfolio_pct"])
        mlflow.log_metric("eva_total_mxof",         k["eva_total_mxof"])
        mlflow.log_metric("revenu_net_mxof",        k["revenu_net_mxof"])
        mlflow.log_metric("el_total_mxof",          k["el_total_mxof"])
        mlflow.log_metric("pct_above_hurdle",       k["pct_above_hurdle"])
        mlflow.log_metric("pct_sous_prix",          k["pct_sous_prix"])
        mlflow.log_param("hurdle_retail",           prof.hurdle_retail)
        mlflow.log_param("hurdle_corporate",        prof.hurdle_corporate)
        mlflow.log_param("bceao_rate",              prof.bceao_rate)

        # ── Profitability sous stress ─────────────────────────
        print("\n[3/4] Profitability sous stress — impact sur RAROC / EVA")
        stress = StressEngine.load(MODELS / "stress_engine.joblib")

        stress_results = {}
        for scen_key in ["baseline","adverse","severe"]:
            ecl_s = stress.ecl_stressed_[scen_key].copy()
            ecl_s = ecl_s.merge(rates, on="account_id", how="left")
            ecl_s["annual_rate"] = ecl_s["annual_rate"].fillna(0.145)

            prof_s = ProfitabilityEngine(
                hurdle_retail=0.13, hurdle_corporate=0.15,
                bceao_rate=0.055, spread_financing=0.015,
                opex_rate=0.020,  capital_ratio=0.080,
            )
            prof_s.fit(ecl_s, annual_rate_col="annual_rate")
            ks = prof_s.portfolio_kpis_

            stress_results[scen_key] = {
                "scenario":         stress.results_[scen_key]["scenario"],
                "raroc_pct":        ks["raroc_portfolio_pct"],
                "eva_mxof":         ks["eva_total_mxof"],
                "pct_above_hurdle": ks["pct_above_hurdle"],
            }
            print(f"  {stress.results_[scen_key]['scenario']:<12} : "
                  f"RAROC={ks['raroc_portfolio_pct']:.2f}%  "
                  f"EVA={ks['eva_total_mxof']:.1f}M  "
                  f"Au-dessus hurdle={ks['pct_above_hurdle']:.1f}%")

            mlflow.log_metric(f"stress_{scen_key}_raroc_pct",   ks["raroc_portfolio_pct"])
            mlflow.log_metric(f"stress_{scen_key}_eva_mxof",     ks["eva_total_mxof"])

        # ── DQ Gate + Chargement PostgreSQL ────────────────────
        print("\n[4/4] DQ Gate + Chargement PostgreSQL (risk) ...")

        results_cols = [
            "account_id","segment","stage","pd_used","lgd","ead_xof",
            "annual_rate","taux_suggere","revenu_net_xof","el_xof",
            "opex_xof","capital_eco_xof","raroc","hurdle_rate",
            "eva_xof","above_hurdle","taux_sous_prix","marge_nette_pct"
        ]
        available = [c for c in results_cols if c in prof.results_df_.columns]
        results_out = prof.results_df_[available]
        results_out.to_parquet(PROC / "profitability_results.parquet", index=False)

        with managed_connection() as conn:
            enforce_dq_gate(conn, run_id, "phase7", results_out, "risk.fact_profitability",
                             key_cols=["account_id"],
                             required_cols=["account_id", "segment", "raroc", "eva_xof"])
            n_loaded = load_fact_profitability(conn, run_id, results_out)
        print(f"  risk.fact_profitability : {n_loaded:,} lignes")

        top_eva  = prof.top_accounts_by_eva(10, ascending=False)
        bot_eva  = prof.top_accounts_by_eva(10, ascending=True)

        summary = {
            "portfolio_kpis":   k,
            "segment_summary":  prof.segment_summary().to_dict("records"),
            "stress_impact":    stress_results,
            "pricing_params": {
                "bceao_rate":       prof.bceao_rate,
                "spread_financing": prof.spread_financing,
                "opex_rate":        prof.opex_rate,
                "capital_ratio":    prof.capital_ratio,
                "hurdle_retail":    prof.hurdle_retail,
                "hurdle_corporate": prof.hurdle_corporate,
            },
        }
        (LOGS / "phase7_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, default=str)
        )

        prof.save(MODELS / "profitability_engine.joblib")
        mlflow.log_artifact(str(LOGS / "phase7_summary.json"), artifact_path="phase7")

        try:
            from governance import AuditTrail, EventType, DataLineage
            audit   = AuditTrail(LOGS / "audit_trail.jsonl")
            lineage = DataLineage(LOGS / "data_lineage.jsonl")
            audit.log("system:phase7", EventType.MODEL_TRAINING,
                      "run_phase7",
                      {"raroc_pct": k["raroc_portfolio_pct"],
                       "eva_mxof":  k["eva_total_mxof"]})
            lineage.register(
                dataset_name="risk.fact_profitability",
                dataset_version_hash="phase7_v1",
                source_type="derived",
                transformation="RAROC + EVA + Risk-based Pricing",
                module="run_phase7",
                parents=[{"dataset_name": "risk.fact_ifrs9_ecl"}],
                row_count=len(prof.results_df_), column_count=len(available),
            )
            print("  [GOV] AuditTrail ✅  DataLineage ✅")
        except Exception as e:
            print(f"  [GOV] Non disponible : {e}")

    print("\n" + "=" * 65)
    print("BILAN PHASE 7 — PROFITABILITY ENGINE")
    print("=" * 65)
    print(f"  RAROC portefeuille  : {k['raroc_portfolio_pct']:.2f}%")
    print(f"  EVA totale          : {k['eva_total_mxof']:.2f} M XOF")
    print(f"  Comptes > hurdle    : {k['pct_above_hurdle']:.1f}%")
    print(f"  Comptes sous-prix   : {k['pct_sous_prix']:.1f}%")
    print()
    print("  Impact stress sur RAROC :")
    for scen, res in stress_results.items():
        print(f"    {res['scenario']:<12} : {res['raroc_pct']:.2f}%")
    print("=" * 65)

    return n_loaded


if __name__ == "__main__":
    main()
