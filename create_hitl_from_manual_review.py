"""
create_hitl_from_manual_review.py
==================================

Crée des tickets HITL dans governance.hitl_tickets
pour tous les comptes MANUAL_REVIEW de Phase 8.

À lancer UNE SEULE FOIS après run_phase8.py.
Les prochains runs de Phase 8 le feront automatiquement
(voir run_phase8.py modifié).

Usage :
    python create_hitl_from_manual_review.py
"""
import sys, uuid, json
from pathlib import Path
from datetime import datetime

sys.path.append(str(Path(__file__).resolve().parent / "src"))

from data_engineering import managed_connection, latest_run_id
from data_layer.hitl_queue import TICKET_SOURCE_DECISION

ROOT  = Path(__file__).resolve().parent

# Raisons HITL par règle déclenchée
REASON_MAP = {
    "pd_zone_grise":          "PD en zone grise — décision automatique impossible",
    "raroc_insuffisant":      "RAROC insuffisant mais PD acceptable — révision tarifaire requise",
    "concentration_sectorielle": "Concentration sectorielle élevée — validation comité requise",
    "stage2_high_pd":         "Stage 2 avec PD élevée — analyse approfondie requise",
    "default":                "Cas limite — validation analyste requise",
}


def get_confidence(pd: float) -> float:
    """Confiance inversement proportionnelle à la PD pour les MANUAL_REVIEW."""
    # PD entre 0.12 et 0.20 (Retail) → confiance entre 0.40 et 0.70
    if pd is None:
        return 0.50
    return round(max(0.30, min(0.75, 1.0 - pd * 2.5)), 2)


def main():
    print("=" * 60)
    print("Création tickets HITL depuis MANUAL_REVIEW Phase 8")
    print("=" * 60)

    with managed_connection() as conn:
        # Récupérer le run_id Phase 8
        run_id_p8 = latest_run_id(conn, "phase8")
        run_id_p9 = latest_run_id(conn, "phase9") if True else None
        print(f"  Phase 8 run_id : {run_id_p8}")

        # Récupérer tous les MANUAL_REVIEW
        with conn.cursor() as cur:
            cur.execute("""
                SELECT account_id, segment, pd_used, raroc, ecl_xof,
                       rule_triggered, conditions
                FROM risk.fact_decisions
                WHERE run_id = %s AND decision = 'MANUAL_REVIEW'
                ORDER BY pd_used DESC
            """, (run_id_p8,))
            rows = cur.fetchall()

        print(f"  MANUAL_REVIEW trouvés : {len(rows)}")

        if not rows:
            print("  Aucun MANUAL_REVIEW trouvé.")
            return

        # Vérifier combien de tickets existent déjà
        with conn.cursor() as cur:
            cur.execute("""
                SELECT COUNT(*) FROM governance.hitl_tickets
                WHERE run_id = %s
            """, (run_id_p8,))
            existing = cur.fetchone()[0]

        print(f"  Tickets existants pour ce run : {existing}")

        if existing > 0:
            print(f"  Des tickets existent déjà — skip les doublons via ON CONFLICT")

        # Créer les tickets
        created = 0
        with conn.cursor() as cur:
            for row in rows:
                account_id, segment, pd_used, raroc, ecl_xof, rule, conditions = row

                # Déterminer la raison
                reason = REASON_MAP.get(rule or "default", REASON_MAP["default"])

                # Confiance basée sur la PD
                confidence = get_confidence(float(pd_used) if pd_used else None)

                # Priorité : HIGH si PD > 15%, MEDIUM sinon
                priority = "HIGH" if (pd_used and float(pd_used) > 0.15) else "MEDIUM"

                ticket_id = str(uuid.uuid4())

                features_pending = {
                    "segment":   segment,
                    "pd_used":   float(pd_used) if pd_used else None,
                    "raroc":     float(raroc) if raroc else None,
                    "ecl_xof":   float(ecl_xof) if ecl_xof else None,
                    "rule":      rule,
                    "conditions": conditions if isinstance(conditions, list) else [],
                    "source":    "phase8_manual_review",
                }

                cur.execute("""
                    INSERT INTO governance.hitl_tickets
                    (ticket_id, run_id, client_id, reason, confidence_before,
                     features_pending, status, priority, created_at,
                     resolved_at, reviewer, corrections, rejection_reason,
                     source, signal_types)
                    VALUES (%s,%s,%s,%s,%s,%s,'PENDING',%s,%s,NULL,NULL,NULL,NULL,%s,%s)
                    ON CONFLICT (ticket_id) DO NOTHING
                """, (
                    ticket_id,
                    run_id_p8,
                    account_id,
                    reason,
                    confidence,
                    json.dumps(features_pending),
                    priority,
                    datetime.now().isoformat(),
                    TICKET_SOURCE_DECISION,
                    json.dumps([rule] if rule else ["MANUAL_REVIEW_RULE"]),
                ))
                created += 1

        conn.commit()
        print(f"  Tickets créés : {created}")

        # Vérification finale
        with conn.cursor() as cur:
            cur.execute("""
                SELECT status, priority, COUNT(*)
                FROM governance.hitl_tickets
                WHERE run_id = %s
                GROUP BY status, priority
                ORDER BY status, priority
            """, (run_id_p8,))
            for status, priority, count in cur.fetchall():
                print(f"  {status:10s} | {priority:6s} | {count:6,} tickets")

    print("\nDone ✅")
    print("Relance l'interface — les tickets apparaîtront dans la page HITL")


if __name__ == "__main__":
    main()
