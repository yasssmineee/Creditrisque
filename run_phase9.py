"""
run_phase9.py — Phase 9 : Client Intelligence & Data Integration Layer
=======================================================================

Flux correct :
  DocumentAI → ExtractionResult
      ↓
  VerificationAgent.run() → VerificationReport
      ↓
  PipelineGateway.process() → PipelineDecision
      ↓
  si APPROVED  → FeatureBuilder → DQ Gate → features.* → Scoring → Snapshot
  si HELD      → HITLQueue (bloqué)
  si REJECTED  → pipeline stoppé

Lecture du Feature Store (features.feature_retail_snapshots/
feature_corporate_snapshots) depuis PostgreSQL — même source que les
Risk Engines, pas de second Feature Store. Écriture risk.*/features.*/
governance.hitl_tickets au fil de l'exécution online + batch.
"""
import sys, json, time
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent / "src"))

import pandas as pd

from data_layer.client_manager import ClientLifecycleManager, ClientLifecycleState
from data_layer.document_ai import DocumentAIEngine
from data_layer.verification_agent import VerificationAgent, VerificationRouting
from data_layer.hitl_queue import HITLQueue, PipelineGateway, PipelineStatus, HITLStatus
from data_layer.anomaly_detection import AnomalyDetectionEngine
from data_layer.feature_builder import FeatureBuilder
from data_layer.snapshot_manager import SnapshotManager
from data_layer.external_providers import ExternalDataLayer
from data_layer.pipeline_connector import PipelineConnector
from data_engineering import (
    managed_connection, start_run, complete_run, enforce_dq_gate,
    read_feature_retail_snapshots, read_feature_corporate_snapshots,
    load_doc_extraction, load_verification_report, load_feature_document_snapshot,
    load_client_snapshot, load_phase9_batch_scores,
)

ROOT  = Path(__file__).resolve().parent
PROC  = ROOT / "data" / "processed"
DOCS  = ROOT / "data" / "documents" / "samples"
LOGS  = ROOT / "logs"


def run_online_mode(run_id, connector, doc_ai, verif_agent, gateway, hitl_queue,
                    anomaly_r, anomaly_c, client_mgr, ext_layer,
                    feat_builder, snap_mgr):
    print("\n" + "=" * 65)
    print("MODE ONLINE — flux avec PipelineGateway")
    print("=" * 65)

    # ─── CAS 1 : Client existant + nouveau bulletin (AUTO) ────
    print("\n[CAS 1] Client existant — flux AUTO")
    client_id = "R0000001"
    profile   = client_mgr.find(client_id)
    if profile:
        client_mgr.transition(client_id, ClientLifecycleState.PROFILE_UPDATE)
        print(f"  Client : EXISTING → PROFILE_UPDATE | {profile.segment}")

    # Document AI
    doc_path   = DOCS / "bulletin_salaire_CLI001234.pdf"
    ocr_result = doc_ai.process(doc_path, client_id=client_id,
                                 existing_features=profile.base_features if profile else {})
    print(f"  OCR : {ocr_result.document_type} conf={ocr_result.ocr_confidence:.1%}")
    with managed_connection() as conn:
        load_doc_extraction(conn, run_id, ocr_result)

    # VerificationAgent — cycle agentique complet
    verif_report = verif_agent.run(
        client_id      = client_id,
        ocr_results    = [ocr_result],
        client_history = profile.base_features if profile else {},
    )
    print(f"  Agent : Observe→{verif_report.observation.n_documents}doc | "
          f"Raisonne→{len(verif_report.issues_summary)}issues | "
          f"Décide→{verif_report.routing.value} conf={verif_report.overall_confidence:.1%}")
    print(f"  Actions : {[a.action_type for a in verif_report.actions]}")
    with managed_connection() as conn:
        load_verification_report(conn, run_id, verif_report)

    # PipelineGateway — gardien du flux
    decision = gateway.process(verif_report, client_id)
    print(f"\n  PipelineGateway : {decision.status.value}")
    print(f"  can_proceed : {decision.can_proceed}")

    if not decision.can_proceed:
        if decision.status == PipelineStatus.HELD:
            print(f"  → BLOQUÉ — en attente HITL : {decision.reason}")
        elif decision.status == PipelineStatus.REJECTED:
            print(f"  → REJETÉ — pipeline stoppé : {decision.reason}")
        print("  FeatureBuilder NON appelé ✅ (gardien fonctionne)")
        return

    # Seulement ici : données approuvées → pipeline continue
    print(f"  Features approuvées : {len(decision.approved_features)}")

    # Anomaly Detection
    anom_rep = anomaly_r.detect(
        features=decision.approved_features,
        history=profile.base_features if profile else {},
        ocr_confidence=ocr_result.ocr_confidence, client_id=client_id,
    )
    print(f"  Anomaly : {anom_rep.risk_level} | {anom_rep.routing}")
    if anom_rep.routing == "MANUAL_REVIEW":
        anomaly_decision = gateway.process_anomaly(anom_rep, client_id, decision.approved_features)
        print(f"  PipelineGateway (anomaly) : {anomaly_decision.status.value} — ticket {anomaly_decision.ticket_id}")
        print("  → Anomalie bloquante — ticket HITL créé, pipeline suspendu ✅")
        return

    # Feature Builder — reçoit SEULEMENT les données approuvées
    features_df, provenance = feat_builder.build(
        segment="RETAIL",
        base_features     = profile.base_features if profile else {},
        verified_features = decision.approved_features,  # ← uniquement approuvées
        external_data     = ext_layer.get_all(client_id),
        loan_request      = {"montant_xof": 5_000_000, "duree_mois": 36, "taux": 0.145},
        ocr_confidence    = ocr_result.ocr_confidence,
    )
    print(f"  Feature Builder : {len(features_df.columns)} features | {len(provenance)} avec provenance")

    # DQ Gate + features.* (même Feature Store que Phase 2c)
    with managed_connection() as conn:
        enforce_dq_gate(conn, run_id, "phase9", features_df, "features.feature_document_snapshots",
                         key_cols=["credit_amount_xof", "annual_rate"],
                         required_cols=["credit_amount_xof", "annual_rate"])
        load_feature_document_snapshot(
            conn, run_id, client_id, "RETAIL",
            features_df.iloc[0].to_dict(), provenance, verif_report.overall_confidence,
        )

    # Scoring
    result = connector.score_online(client_id, "RETAIL", features_df, annual_rate=0.145)
    s = result["scores"]
    print(f"  PD={s['pd']:.2%} ECL={s['ecl_xof']/1e3:.0f}k RAROC={s['raroc']:.2%}")
    print(f"  Décision : {result['decision']['label']}")

    # Snapshot
    snap = snap_mgr.create(client_id, "RETAIL", features_df.iloc[0].to_dict(),
                            scores=s, decision=result["decision"]["decision"],
                            source_documents=[str(doc_path)], provenance=provenance,
                            overall_confidence=verif_report.overall_confidence)
    print(f"  Snapshot {snap.snapshot_id[:8]}... ✅")
    with managed_connection() as conn:
        load_client_snapshot(conn, run_id, snap)

    # ─── CAS 2 : Document incohérent → HELD ──────────────────
    print("\n[CAS 2] Document incohérent → HITLQueue HOLD")
    client_id2 = "R0000002"
    profile2   = client_mgr.find(client_id2)

    doc2        = DOCS / "bulletin_salaire_CLI001235.pdf"
    ocr2        = doc_ai.process(doc2, client_id=client_id2)
    # Simuler incohérence forte
    ocr2.risk_features["revenu_mensuel_xof"] = 8_000_000
    ocr2.ocr_confidence = 0.45
    with managed_connection() as conn:
        load_doc_extraction(conn, run_id, ocr2)

    verif2 = verif_agent.run(client_id2, [ocr2],
                              client_history={"revenu_mensuel_xof": 280_000})
    print(f"  Agent : {verif2.routing.value} conf={verif2.overall_confidence:.1%}")
    print(f"  HITL auto : {verif2.hitl_triggered}")
    with managed_connection() as conn:
        load_verification_report(conn, run_id, verif2)

    # Sans callback → le ticket reste PENDING → pipeline HELD
    decision2 = gateway.process(verif2, client_id2)
    print(f"  PipelineGateway : {decision2.status.value}")
    print(f"  can_proceed : {decision2.can_proceed}")
    assert not decision2.can_proceed, "Le gardien doit bloquer les données non approuvées"
    print(f"  FeatureBuilder NON appelé ✅ (gardien bloque données non validées)")

    # Simuler intervention humaine
    if decision2.ticket_id:
        hitl_queue.resolve(
            ticket_id   = decision2.ticket_id,
            decision    = "CORRECTED",
            reviewer    = "analyste_senior_001",
            corrections = {"revenu_mensuel_xof": 290_000},
            reason      = "Bulletin vérifié en agence — montant corrigé",
        )
        decision2_resolved = hitl_queue.get_decision(decision2.ticket_id)
        print(f"  Après HITL : {decision2_resolved.status.value}")
        print(f"  Revenu corrigé : {decision2_resolved.approved_features.get('revenu_mensuel_xof'):,.0f} XOF")
        print(f"  can_proceed : {decision2_resolved.can_proceed} ✅")

    # ─── CAS 3 : Nouveau client Corporate ────────────────────
    print("\n[CAS 3] Nouveau client Corporate — nouveau crédit")
    new_id = "CORP_NEW_001"
    if not client_mgr.exists(new_id):
        client_mgr.create(new_id, "CORPORATE",
                          state=ClientLifecycleState.NEW_LOAN_APPLICATION)

    doc_corp   = DOCS / "bilan_CORP000234.pdf"
    ocr_corp   = doc_ai.process(doc_corp, client_id=new_id)
    with managed_connection() as conn:
        load_doc_extraction(conn, run_id, ocr_corp)

    verif_corp = verif_agent.run(new_id, [ocr_corp])
    with managed_connection() as conn:
        load_verification_report(conn, run_id, verif_corp)

    decision_c = gateway.process(verif_corp, new_id)
    print(f"  PipelineGateway : {decision_c.status.value}")

    if decision_c.can_proceed:
        feat_c, prov_c = feat_builder.build(
            segment="CORPORATE",
            verified_features=decision_c.approved_features,
            external_data=ext_layer.get_all(new_id),
            loan_request={"montant_xof": 100_000_000, "duree_mois": 60, "taux": 0.11},
        )
        with managed_connection() as conn:
            enforce_dq_gate(conn, run_id, "phase9", feat_c, "features.feature_document_snapshots",
                             key_cols=["credit_amount_xof", "annual_rate"],
                             required_cols=["credit_amount_xof", "annual_rate"])
            load_feature_document_snapshot(
                conn, run_id, new_id, "CORPORATE",
                feat_c.iloc[0].to_dict(), prov_c, verif_corp.overall_confidence,
            )
        result_c = connector.score_online(new_id, "CORPORATE", feat_c, annual_rate=0.11)
        sc = result_c["scores"]
        print(f"  PD={sc['pd']:.2%} ECL={sc['ecl_xof']/1e6:.2f}M RAROC={sc['raroc']:.2%}")
        print(f"  Décision : {result_c['decision']['label']}")
        snap_c = snap_mgr.create(new_id, "CORPORATE", feat_c.iloc[0].to_dict(),
                                  scores=sc, source_documents=[str(doc_corp)])
        with managed_connection() as conn:
            load_client_snapshot(conn, run_id, snap_c)


def run_batch_mode(run_id, connector):
    print("\n" + "=" * 65)
    print("MODE BATCH — Portefeuille complet")
    print("=" * 65)
    with managed_connection() as conn:
        retail_fs = read_feature_retail_snapshots(conn)
        corp_fs   = read_feature_corporate_snapshots(conn)
    snap_r = retail_fs[retail_fs["snapshot_age"] == retail_fs["snapshot_age"].max()]
    snap_c = corp_fs[corp_fs["snapshot_age"] == corp_fs["snapshot_age"].max()]
    print(f"  {len(snap_r):,} Retail + {len(snap_c):,} Corporate")
    t0    = time.time()
    batch = connector.score_batch(snap_r, snap_c)
    print(f"  {len(batch):,} comptes en {time.time()-t0:.1f}s")
    print(f"  ECL={batch['ecl_xof'].sum()/1e9:.3f} Mds | Coverage={batch['ecl_xof'].sum()/batch['ead_xof'].sum():.2%}")
    batch.to_parquet(PROC / "phase9_batch_results.parquet", index=False)

    with managed_connection() as conn:
        enforce_dq_gate(conn, run_id, "phase9", batch, "risk.fact_phase9_batch_scores",
                         key_cols=["account_id"],
                         required_cols=["account_id", "segment", "pd_cal", "ecl_xof"])
        n_batch_loaded = load_phase9_batch_scores(conn, run_id, batch)
    print(f"  risk.fact_phase9_batch_scores : {n_batch_loaded:,} lignes")
    return batch


def main():
    with managed_connection() as run_conn:
        run_id = start_run(run_conn, "phase9")

    try:
        n_total = _run(run_id)
    except Exception:
        with managed_connection() as fail_conn:
            complete_run(fail_conn, run_id, "failed")
        raise
    else:
        with managed_connection() as conn:
            complete_run(conn, run_id, "success", row_count=n_total)


def _run(run_id: int) -> int:
    print("=" * 65)
    print("PHASE 9 — Client Intelligence & Data Integration Layer")
    print("=" * 65)

    print("\n[INIT] Chargement engines Phase 1-8 ...")
    connector = PipelineConnector.load_engines()

    print("[INIT] Entraînement Anomaly Detection (PostgreSQL) ...")
    with managed_connection() as conn:
        retail_fs = read_feature_retail_snapshots(conn)
        corp_fs   = read_feature_corporate_snapshots(conn)
    snap_r    = retail_fs[retail_fs["snapshot_age"] == retail_fs["snapshot_age"].max()]
    snap_c    = corp_fs[corp_fs["snapshot_age"] == corp_fs["snapshot_age"].max()]
    anomaly_r = AnomalyDetectionEngine("RETAIL"); anomaly_r.fit(snap_r)
    anomaly_c = AnomalyDetectionEngine("CORPORATE"); anomaly_c.fit(snap_c)
    anomaly_r.save(PROC / "models" / "anomaly_engine_retail.joblib")
    anomaly_c.save(PROC / "models" / "anomaly_engine_corporate.joblib")
    print("  Anomaly Detection ✅")

    # Composants Phase 9 — HITLQueue/ClientLifecycleManager branchés sur Postgres
    doc_ai      = DocumentAIEngine()
    verif_agent = VerificationAgent()
    hitl_queue  = HITLQueue(run_id=run_id)
    gateway     = PipelineGateway(hitl_queue)
    client_mgr  = ClientLifecycleManager(run_id=run_id)
    ext_layer   = ExternalDataLayer()
    feat_builder= FeatureBuilder()
    snap_mgr    = SnapshotManager()

    run_online_mode(run_id, connector, doc_ai, verif_agent, gateway, hitl_queue,
                    anomaly_r, anomaly_c, client_mgr, ext_layer, feat_builder, snap_mgr)
    batch = run_batch_mode(run_id, connector)

    summary = {
        "phase": "9_final",
        "pipeline_gateway": "PipelineGateway contrôle accès au FeatureBuilder",
        "hitl_queue":       "HITLQueue bloque données non approuvées",
        "flux": "DocumentAI → VerificationAgent → PipelineGateway → FeatureBuilder",
        "n_batch": len(batch),
        "ecl_mxof": round(batch["ecl_xof"].sum()/1e6, 2),
    }
    (LOGS / "phase9_summary.json").write_text(
        json.dumps(summary, indent=2, default=str))

    try:
        from governance import AuditTrail, EventType
        AuditTrail(LOGS / "audit_trail.jsonl").log(
            "system:phase9", EventType.DATA_INGESTION, "run_phase9",
            {"n_batch": len(batch), "gateway": "PipelineGateway"})
        print("\n  [GOV] AuditTrail ✅")
    except Exception as e:
        print(f"\n  [GOV] {e}")

    print("\n" + "=" * 65)
    print("BILAN PHASE 9 FINAL")
    print("=" * 65)
    print("  Flux correct : DocumentAI → Agent → Gateway → FeatureBuilder ✅")
    print("  PipelineGateway bloque données non approuvées ✅")
    print("  HITLQueue : PENDING → HELD → résolution → APPROVED ✅")
    print("  Cycle agentique : Observe/Raisonne/Décide/Agit ✅")
    print("  Batch portefeuille complet ✅")
    print("=" * 65)

    return len(batch)


if __name__ == "__main__":
    main()
