"""
run_phase8.py - Phase 8 : Decision Engine complet

Lecture features.*/risk.fact_ifrs9_ecl depuis PostgreSQL ; écriture
risk.fact_decisions (DQ Gate inclus). Le moteur reste .joblib (inchangé),
le journal d'audit des overrides humains reste JSONL (gouvernance,
hors périmètre de la migration Postgres — cf. plan).
"""
import sys, json
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent / "src"))

import pandas as pd
import numpy as np
import mlflow

from engines.model_pipeline import ModelPipeline
from engines.shap_engine import SHAPEngine
from engines.profitability_engine import ProfitabilityEngine
from engines.decision_engine import (
    DecisionEngine, WhatIfAnalyzer,
    CreditPolicyEngine, CounterfactualExplainer,
)
from credit_risk_models.data_split import split_retail, split_corporate
from data_engineering import (
    managed_connection, start_run, complete_run, enforce_dq_gate,
    read_feature_retail_snapshots, read_feature_corporate_snapshots,
    read_fact_ifrs9_ecl, load_fact_decisions, refresh_views,
)
from data_layer.hitl_queue import TICKET_SOURCE_DECISION

ROOT   = Path(__file__).resolve().parent
PROC   = ROOT / "data" / "processed"
MODELS = PROC / "models"
LOGS   = ROOT / "logs"


def main():
    with managed_connection() as run_conn:
        run_id = start_run(run_conn, "phase8")

    try:
        n_loaded = _run(run_id)
    except Exception:
        with managed_connection() as fail_conn:
            complete_run(fail_conn, run_id, "failed")
        raise
    else:
        with managed_connection() as conn:
            complete_run(conn, run_id, "success", row_count=n_loaded)

        # Phase 8 est la dernière du pipeline risk.* — rafraîchit les vues
        # reporting.* ici, hors transaction métier, best-effort (cf. plan :
        # un refresh de dashboard ne doit jamais faire échouer une phase).
        print("\nRafraîchissement des vues matérialisées reporting.* ...")
        try:
            results = refresh_views()
            for view, status in results.items():
                print(f"  {view:<28} : {status}")
        except Exception as e:
            print(f"  ⚠️  Refresh non disponible : {e}")


def _run(run_id: int) -> int:
    print("=" * 65)
    print("PHASE 8 - Decision Engine")
    print("=" * 65)

    print("\n[1/5] Chargement des engines + données (PostgreSQL) ...")
    pipeline = ModelPipeline.load(MODELS)
    prof     = ProfitabilityEngine.load(MODELS / "profitability_engine.joblib")
    shap_r   = SHAPEngine.load(MODELS / "shap_engine_retail.joblib")
    shap_c   = SHAPEngine.load(MODELS / "shap_engine_corporate.joblib")

    with managed_connection() as conn:
        retail_fs = read_feature_retail_snapshots(conn)
        corp_fs   = read_feature_corporate_snapshots(conn)
        ecl_df    = read_fact_ifrs9_ecl(conn)

    snap_r = retail_fs[retail_fs["snapshot_age"] == retail_fs["snapshot_age"].max()].copy()
    snap_c = corp_fs[corp_fs["snapshot_age"] == corp_fs["snapshot_age"].max()].copy()

    retail_split = split_retail(retail_fs)
    corp_split   = split_corporate(corp_fs)

    print("\n[2/5] Initialisation du Decision Engine ...")
    (LOGS / "decisions").mkdir(parents=True, exist_ok=True)
    engine = DecisionEngine(
        pd_retail=pipeline.pd_retail, pd_corporate=pipeline.pd_corporate,
        lgd_engine=pipeline.lgd, ead_engine=pipeline.ead, prof_engine=prof,
        shap_retail=shap_r, shap_corporate=shap_c,
        log_dir=str(LOGS / "decisions"),
    )
    engine.fit(snap_r)

    print("\n[3/5] Optimisation des seuils PD (F-beta) ...")
    thresholds = engine.optimize_thresholds(retail_split, corp_split)

    print("\n[4a] Decisions individuelles ...")
    for i in range(3):
        X_one = pd.DataFrame([snap_r.iloc[i]])
        acc_id = str(snap_r.iloc[i].get("account_id", f"TEST_{i}"))
        record = engine.decide(acc_id, X_one, "RETAIL",
                               annual_rate=float(snap_r.iloc[i].get("annual_rate", 0.145)))
        print(f"  Compte {i+1}: PD={record.pd_used:.2%} RAROC={record.raroc:.2%} -> {record.decision_label}")
        if record.conditions:
            print(f"    Conditions: {', '.join(record.conditions)}")

    print("\n[4b] What-if Analysis ...")
    whatif = WhatIfAnalyzer(
        pd_engine=pipeline.pd_retail, lgd_engine=pipeline.lgd,
        ead_engine=pipeline.ead, prof_engine=prof,
        policy_engine=engine.policy_engine, segment="RETAIL",
    )
    X_base = pd.DataFrame([snap_r.iloc[0]])
    sim = whatif.simulate(X_base, montant=15_000_000, duree=48, garantie="hypotheque")
    print(f"  Original : PD={sim['original']['pd']:.2%} ECL={sim['original']['ecl_xof']/1e3:.0f}k -> {sim['original']['decision']}")
    print(f"  Simule   : PD={sim['simulated']['pd']:.2%} ECL={sim['simulated']['ecl_xof']/1e3:.0f}k -> {sim['simulated']['decision']}")
    print(f"  Delta ECL: {sim['deltas']['delta_ecl']/1e3:+.0f}k XOF")

    print("\n[4c] Credit Policy Rules Engine ...")
    policy_rules = CreditPolicyEngine()
    test_cases = [
        ("Client A", 80_000_000,  0.35, 60, "RETAIL"),
        ("Client B", 150_000_000, 0.25, 72, "RETAIL"),
        ("Client C", 50_000_000,  0.55, 48, "RETAIL"),
    ]
    for nom, montant, dti, maturite, seg in test_cases:
        eligible, reason = policy_rules.check(seg, montant, dti, maturite)
        status = "Eligible" if eligible else "Rejete"
        print(f"  {nom}: {status} - {reason}")

    print("\n[4d] Counterfactual Explanation ...")
    cf = CounterfactualExplainer(whatif)
    X_cf = pd.DataFrame([snap_r.iloc[-1]])
    acc_cf = str(snap_r.iloc[-1].get("account_id", "CF_TEST"))
    dec_cf = engine.decide(acc_cf, X_cf, "RETAIL").decision
    result_cf = cf.find(X_cf, dec_cf)
    if result_cf.get("found"):
        print(f"  Decision actuelle: {dec_cf}")
        print(f"  Contrefactuel: {result_cf['message']}")
        print(f"  Delta ECL: {result_cf['delta_ecl']/1e3:+.0f}k XOF")
    else:
        print(f"  Decision: {dec_cf} - {result_cf.get('reason', 'OK')}")

    print("\n[4e] Override humain (simulation) ...")
    ov = engine.audit_logger.log_override(
        "DEMO_001", "REJECT", "APPROVE_WITH_CONDITIONS",
        "Client strategique - garantie renforcee acceptee par comite",
        "analyste_senior_001",
    )
    print(f"  {ov['original_decision']} -> {ov['override_decision']} | {ov['user']}")

    print("\n[5/5] Decisions batch sur le portefeuille ...")
    batch = engine.batch_decide(ecl_df, snap_r, snap_c)
    dist  = batch["decision"].value_counts()
    print("\n  Distribution des decisions:")
    for dec, n in dist.items():
        print(f"    {dec:<30}: {n:>6,} ({n/len(batch):.1%})")

    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlruns/mlflow.db'}")
    mlflow.set_experiment("credit_risk_uemoa_phase8")
    with mlflow.start_run(run_name="phase8_decision_engine"):
        mlflow.log_metric("threshold_retail",    thresholds["retail"]["threshold"])
        mlflow.log_metric("threshold_corporate", thresholds["corporate"]["threshold"])
        for dec, n in dist.items():
            clean = dec.lower().replace(" ", "_")
            mlflow.log_metric(f"n_{clean}", n)
            mlflow.log_metric(f"pct_{clean}", round(n/len(batch)*100, 2))

    batch.to_parquet(PROC / "decision_results.parquet", index=False)
    engine.audit_logger.save_parquet(LOGS / "decisions" / "decisions_batch.parquet")
    engine.save(MODELS / "decision_engine.joblib")

    # ── DQ Gate + Chargement PostgreSQL ────────────────────────
    print("\n  DQ Gate + Chargement PostgreSQL (risk) ...")
    with managed_connection() as conn:
        enforce_dq_gate(conn, run_id, "phase8", batch, "risk.fact_decisions",
                         key_cols=["account_id"],
                         required_cols=["account_id", "segment", "decision"])
        n_loaded = load_fact_decisions(conn, run_id, batch)
    print(f"  risk.fact_decisions : {n_loaded:,} lignes")

    # ── Création tickets HITL pour les MANUAL_REVIEW ──────────
    print("\n  Création tickets HITL (MANUAL_REVIEW) ...")
    try:
        import uuid, json
        from data_engineering import upsert_hitl_ticket
        manual_review = batch[batch["decision"] == "MANUAL_REVIEW"].copy()
        n_hitl = 0
        REASON_MAP = {
            "pd_zone_grise":             "PD en zone grise — décision automatique impossible",
            "raroc_insuffisant":         "RAROC insuffisant — révision tarifaire requise",
            "concentration_sectorielle": "Concentration sectorielle élevée — validation comité requise",
        }
        with managed_connection() as conn_h:
            for _, row in manual_review.iterrows():
                pd_val     = float(row.get("pd_used", 0) or 0)
                confidence = round(max(0.30, min(0.75, 1.0 - pd_val * 2.5)), 2)
                priority   = "HIGH" if pd_val > 0.15 else "MEDIUM"
                reason     = REASON_MAP.get(
                    row.get("rule_triggered", ""), "Cas limite — validation analyste requise"
                )
                from datetime import datetime

                class _T:
                    ticket_id         = str(uuid.uuid4())
                    client_id         = str(row.get("account_id", ""))
                    reason            = reason
                    confidence_before = confidence
                    features_pending  = {
                        "segment": str(row.get("segment", "")),
                        "pd_used": pd_val,
                        "raroc":   float(row.get("raroc", 0) or 0),
                        "ecl_xof": float(row.get("ecl_xof", 0) or 0),
                        "source":  "phase8_manual_review",
                    }
                    status            = type("S", (), {"value": "PENDING"})()
                    created_at        = datetime.now().isoformat()
                    resolved_at       = None
                    reviewer          = None
                    corrections       = None
                    rejection_reason  = None

                ticket = _T()
                rule_triggered = row.get("rule_triggered", "")
                # Ajouter priority dans l'INSERT via SQL direct
                with conn_h.cursor() as cur:
                    cur.execute("""
                        INSERT INTO governance.hitl_tickets
                        (ticket_id, run_id, client_id, reason, confidence_before,
                         features_pending, status, priority, created_at,
                         source, signal_types)
                        VALUES (%s,%s,%s,%s,%s,%s,'PENDING',%s,%s,%s,%s)
                        ON CONFLICT (ticket_id) DO NOTHING
                    """, (
                        ticket.ticket_id, run_id, ticket.client_id,
                        ticket.reason, ticket.confidence_before,
                        json.dumps(ticket.features_pending),
                        priority, ticket.created_at,
                        TICKET_SOURCE_DECISION,
                        json.dumps([rule_triggered] if rule_triggered else ["MANUAL_REVIEW_RULE"]),
                    ))
                n_hitl += 1
            conn_h.commit()
        print(f"  governance.hitl_tickets : {n_hitl:,} tickets PENDING créés")
    except Exception as e:
        print(f"  ⚠️  HITL tickets non créés : {e}")

    summary = {
        "thresholds":             thresholds,
        "decision_distribution":  dist.to_dict(),
        "n_total":                len(batch),
        "pct_approve":            round((dist.get("APPROVE", 0)/len(batch))*100, 2),
        "pct_conditions":         round((dist.get("APPROVE_WITH_CONDITIONS", 0)/len(batch))*100, 2),
        "pct_review":             round((dist.get("MANUAL_REVIEW", 0)/len(batch))*100, 2),
        "pct_reject":             round((dist.get("REJECT", 0)/len(batch))*100, 2),
        "whatif_example":         sim,
        "counterfactual_example": result_cf,
        "credit_policy_rules":    CreditPolicyEngine.DEFAULT_RULES,
    }
    (LOGS / "phase8_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str)
    )

    try:
        from governance import AuditTrail, EventType, DataLineage
        audit   = AuditTrail(LOGS / "audit_trail.jsonl")
        lineage = DataLineage(LOGS / "data_lineage.jsonl")
        audit.log("system:phase8", EventType.DECISION, "run_phase8",
                  {"n_decisions": len(batch), "pct_approve": summary["pct_approve"]})
        lineage.register(
            dataset_name="risk.fact_decisions",
            dataset_version_hash="phase8_v2",
            source_type="derived",
            transformation="DecisionEngine + CreditPolicy + Counterfactual + Override",
            module="run_phase8",
            parents=[{"dataset_name": "risk.fact_ifrs9_ecl"}],
            row_count=len(batch), column_count=len(batch.columns),
        )
        print("  [GOV] AuditTrail OK  DataLineage OK")
    except Exception as e:
        print(f"  [GOV] Non disponible: {e}")

    print("\n" + "=" * 65)
    print("BILAN PHASE 8 - DECISION ENGINE")
    print("=" * 65)
    print(f"  Seuil PD Retail    : {thresholds['retail']['threshold']:.2%}")
    print(f"  Seuil PD Corporate : {thresholds['corporate']['threshold']:.2%}")
    print(f"  Total decisions    : {len(batch):,}")
    for dec, n in dist.items():
        print(f"    {dec:<30}: {n:,} ({n/len(batch):.1%})")
    print("=" * 65)

    return n_loaded


if __name__ == "__main__":
    main()