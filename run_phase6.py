"""
run_phase6.py — Phase 6 : Portfolio Loss Forecasting + Stress Testing
======================================================================

Orchestre :
  1. Monte Carlo (10 000 simulations, VaR 95%, CVaR 95%, EL, UL)
  2. Stress Testing (Baseline / Adverse / Sévère)
  3. Portfolio Optimization (simulation refus 1% à 30%)

Lecture risk.fact_ifrs9_ecl depuis PostgreSQL ; écriture
risk.fact_stress_scenarios / fact_stress_ecl / fact_mc_loss_percentiles /
fact_portfolio (DQ Gate inclus).
"""
import sys, json
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent / "src"))

import pandas as pd
import numpy as np
import mlflow

from engines.monte_carlo_engine import MonteCarloEngine
from engines.stress_engine import StressEngine
from engines.portfolio_optimizer import PortfolioOptimizer
from data_engineering import (
    managed_connection, start_run, complete_run, enforce_dq_gate,
    read_fact_ifrs9_ecl,
    load_fact_stress_scenarios, load_fact_stress_ecl,
    load_fact_mc_loss_percentiles, load_fact_portfolio,
)

ROOT   = Path(__file__).resolve().parent
PROC   = ROOT / "data" / "processed"
MODELS = PROC / "models"
LOGS   = ROOT / "logs"


def main():
    with managed_connection() as run_conn:
        run_id = start_run(run_conn, "phase6")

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
    print("PHASE 6 — Portfolio Loss Forecasting + Stress Testing")
    print("=" * 65)

    # ── Chargement ECL Phase 5 ─────────────────────────────────
    print("\n[1/4] Chargement des résultats ECL Phase 5 (PostgreSQL) ...")
    with managed_connection() as conn:
        ecl_df = read_fact_ifrs9_ecl(conn)
    print(f"  {len(ecl_df):,} comptes | "
          f"ECL total : {ecl_df['ecl_xof'].sum()/1e9:.3f} Mds XOF | "
          f"EAD total : {ecl_df['ead_xof'].sum()/1e9:.3f} Mds XOF")

    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlruns/mlflow.db'}")
    mlflow.set_experiment("credit_risk_uemoa_phase6")

    with mlflow.start_run(run_name="phase6_portfolio_risk"):

        # ── Monte Carlo Baseline ───────────────────────────────
        print("\n[2/4] Monte Carlo — Distribution des pertes (Baseline)")
        mc_baseline = MonteCarloEngine(
            n_simulations=10_000,
            confidence=0.95,
            random_state=42,
        )
        mc_baseline.fit(ecl_df)
        mc_baseline.print_report()

        m = mc_baseline.metrics_
        mlflow.log_metric("baseline_el_mxof",   m["el_mxof"])
        mlflow.log_metric("baseline_var95_mxof", m["var_mxof"])
        mlflow.log_metric("baseline_cvar95_mxof",m["cvar_mxof"])
        mlflow.log_metric("baseline_ul_mxof",    m["ul_mxof"])

        percentiles_df = mc_baseline.get_loss_percentiles()
        percentiles_df.to_parquet(PROC / "mc_loss_percentiles.parquet", index=False)

        # ── Stress Testing ─────────────────────────────────────
        print("\n[3/4] Stress Testing — 3 scénarios macro")
        stress = StressEngine(
            n_simulations=10_000,
            confidence=0.95,
            random_state=42,
        )
        stress.fit(ecl_df)

        comparison = stress.comparison_table()
        ratios     = stress.ecl_ratio_vs_baseline()
        print("\n  Tableau comparatif scénarios :")
        print(comparison[[
            "scenario","ecl_total_mxof","coverage_ratio_pct",
            "el_mxof","var_95_mxof","cvar_95_mxof","ul_mxof"
        ]].to_string(index=False))

        print(f"\n  Ratios ECL vs Baseline :")
        for scen, ratio in ratios.items():
            print(f"    {scen:<10} : ×{ratio:.2f}")

        for scen_key, res in stress.results_.items():
            pfx = f"stress_{scen_key}"
            mlflow.log_metric(f"{pfx}_ecl_mxof",     res["ecl_total_mxof"])
            mlflow.log_metric(f"{pfx}_coverage_pct",  round(res["coverage_ratio"]*100, 2))
            mlflow.log_metric(f"{pfx}_var95_mxof",    res["monte_carlo"]["var_mxof"])
            mlflow.log_metric(f"{pfx}_cvar95_mxof",   res["monte_carlo"]["cvar_mxof"])

        comparison.to_parquet(PROC / "stress_comparison.parquet", index=False)
        for scen_key, ecl_s in stress.ecl_stressed_.items():
            ecl_s.to_parquet(PROC / f"stress_ecl_{scen_key}.parquet", index=False)

        # ── Portfolio Optimization ─────────────────────────────
        print("\n[4/4] Portfolio Optimization — simulation de politique d'octroi")
        opt = PortfolioOptimizer(
            hurdle_rate   = 0.13,
            capital_ratio = 0.08,
            opex_rate     = 0.02,
        )
        opt.fit(ecl_df)

        results_opt = opt.simulate_rejection(
            pct_rejected=[0.0, 0.01, 0.03, 0.05, 0.10, 0.15, 0.20, 0.30]
        )
        opt.print_report(results_opt)

        optimal = opt.optimal_cutoff(results_opt, objective="raroc")
        print(f"\n  Taux de refus optimal (max RAROC) : {optimal['pct_refused']:.1f}%")
        print(f"  RAROC optimal : {optimal['raroc_pct']:.2f}%")
        print(f"  Delta RAROC vs baseline : {optimal['delta_raroc_pp']:+.2f} pp")

        mlflow.log_metric("opt_pct_refused",     optimal["pct_refused"])
        mlflow.log_metric("opt_raroc_pct",        optimal["raroc_pct"])
        mlflow.log_metric("opt_delta_raroc_pp",   optimal["delta_raroc_pp"])
        mlflow.log_metric("opt_ecl_mxof",         optimal["ecl_mxof"])

        results_opt.to_parquet(PROC / "portfolio_optimization.parquet", index=False)

        # ── DQ Gate + Chargement PostgreSQL ────────────────────
        print("\n[Chargement PostgreSQL (risk)] ...")
        with managed_connection() as conn:
            enforce_dq_gate(conn, run_id, "phase6", percentiles_df, "risk.fact_mc_loss_percentiles",
                             key_cols=["percentile"], required_cols=["percentile", "loss_mxof"])
            enforce_dq_gate(conn, run_id, "phase6", comparison, "risk.fact_stress_scenarios",
                             key_cols=["scenario"], required_cols=["scenario", "ecl_total_mxof"])
            enforce_dq_gate(conn, run_id, "phase6", results_opt, "risk.fact_portfolio",
                             key_cols=["pct_refused"], required_cols=["pct_refused", "raroc"])

            n_mc    = load_fact_mc_loss_percentiles(conn, run_id, percentiles_df)
            n_scen  = load_fact_stress_scenarios(conn, run_id, comparison)
            n_sec   = 0
            for scen_key, ecl_s in stress.ecl_stressed_.items():
                enforce_dq_gate(conn, run_id, "phase6", ecl_s, f"risk.fact_stress_ecl[{scen_key}]",
                                 key_cols=["account_id"],
                                 required_cols=["account_id", "segment", "stage", "pd_used", "ecl_xof"])
                n_sec += load_fact_stress_ecl(conn, run_id, scen_key, ecl_s)
            n_opt   = load_fact_portfolio(conn, run_id, results_opt)
        n_loaded = n_mc + n_scen + n_sec + n_opt
        print(f"  risk.fact_mc_loss_percentiles : {n_mc:,} lignes")
        print(f"  risk.fact_stress_scenarios    : {n_scen:,} lignes")
        print(f"  risk.fact_stress_ecl          : {n_sec:,} lignes")
        print(f"  risk.fact_portfolio           : {n_opt:,} lignes")

        # ── Sauvegarde engines ─────────────────────────────────
        mc_baseline.save(MODELS / "monte_carlo_engine.joblib")
        stress.save(MODELS / "stress_engine.joblib")

        summary = {
            "monte_carlo_baseline":  mc_baseline.metrics_,
            "stress_comparison":     comparison.to_dict("records"),
            "stress_ratios":         ratios,
            "portfolio_optimization":{
                "baseline_raroc":    opt.baseline_raroc,
                "optimal_cutoff":    optimal,
                "results":           results_opt.to_dict("records"),
            },
        }
        (LOGS / "phase6_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, default=str)
        )
        mlflow.log_artifact(str(LOGS / "phase6_summary.json"), artifact_path="phase6")

        try:
            from governance import AuditTrail, EventType, DataLineage
            audit   = AuditTrail(LOGS / "audit_trail.jsonl")
            lineage = DataLineage(LOGS / "data_lineage.jsonl")
            audit.log("system:phase6", EventType.MODEL_TRAINING,
                      "run_phase6",
                      {"el_mxof": m["el_mxof"], "var95_mxof": m["var_mxof"],
                       "stress_severe_ecl": stress.results_["severe"]["ecl_total_mxof"]})
            lineage.register(
                dataset_name="risk.fact_stress_scenarios",
                dataset_version_hash="phase6_v1",
                source_type="derived",
                transformation="Monte Carlo + Stress Testing 3 scénarios",
                module="run_phase6",
                parents=[{"dataset_name": "risk.fact_ifrs9_ecl"}],
                row_count=3, column_count=len(comparison.columns),
            )
            print("\n  [GOV] AuditTrail ✅  DataLineage ✅")
        except Exception as e:
            print(f"\n  [GOV] Non disponible : {e}")

    print("\n" + "=" * 65)
    print("BILAN PHASE 6 — PORTFOLIO RISK")
    print("=" * 65)
    print(f"\n  Monte Carlo Baseline (10 000 simulations) :")
    print(f"    EL   : {m['el_mxof']:>8.2f} M XOF")
    print(f"    VaR  : {m['var_mxof']:>8.2f} M XOF")
    print(f"    CVaR : {m['cvar_mxof']:>8.2f} M XOF")
    print(f"    UL   : {m['ul_mxof']:>8.2f} M XOF")

    print(f"\n  Stress Testing :")
    for scen, ratio in ratios.items():
        ecl = stress.results_[scen]["ecl_total_mxof"]
        print(f"    {scen:<10} : ECL={ecl:.1f}M  (×{ratio:.2f} vs baseline)")

    print(f"\n  Portfolio Optimization :")
    print(f"    RAROC baseline : {opt.baseline_raroc:.2%}")
    print(f"    Cutoff optimal : {optimal['pct_refused']:.1f}% refus → RAROC {optimal['raroc_pct']:.2f}%")
    print("=" * 65)

    return n_loaded


if __name__ == "__main__":
    main()
