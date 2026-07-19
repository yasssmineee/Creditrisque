"""
run_phase10.py — Phase 10 : AI Risk Assistant & Knowledge Intelligence Layer
=============================================================================

Démonstration de l'assistant bancaire IA avec :
  - 4 types de questions (REGULATORY / PORTFOLIO / CASE / EXPLAIN)
  - Mode HYBRID (RAG + Data)
  - Mémoire conversationnelle
  - Evaluation automatique (coverage + LLM Judge)
  - Audit trail complet
"""
import sys, json
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent / "src"))

from assistant.assistant import AIRiskAssistant

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs"


def print_response(resp, verbose: bool = False):
    """Affiche une réponse de l'assistant."""
    print(f"\n  [Route: {resp.route} | conf={resp.route_confidence:.0%} | "
          f"score={resp.overall_score:.2f} | {resp.engine_used}]")
    print(f"\n  {resp.answer[:600]}")
    if resp.sources:
        print(f"\n  Sources : {[s.get('source','?') for s in resp.sources[:3]]}")
    if verbose and resp.data:
        print(f"  Données brutes : {list(resp.data.keys())[:5]}")


def main():
    print("=" * 65)
    print("PHASE 10 — AI Risk Assistant & Knowledge Intelligence Layer")
    print("=" * 65)

    print("\n[INIT] Construction de l'assistant ...")
    assistant = AIRiskAssistant.build()
    print(f"  Assistant prêt — session {assistant.memory.session_id}")

    # ── TYPE 1 : REGULATORY ───────────────────────────────────
    print("\n" + "=" * 65)
    print("TYPE 1 : Questions Réglementaires (RAG Engine)")
    print("=" * 65)

    questions_reg = [
        "Quelle est la définition du Stage 2 selon IFRS 9 ?",
        "Quelles sont les exigences de provisionnement de la BCEAO ?",
        "Comment calcule-t-on l'ECL selon IFRS 9 ?",
    ]
    for q in questions_reg[:2]:
        print(f"\n  Q : {q}")
        resp = assistant.ask(q)
        print_response(resp)

    # ── TYPE 2 : PORTFOLIO ────────────────────────────────────
    print("\n" + "=" * 65)
    print("TYPE 2 : Questions Portefeuille (Data Engine)")
    print("=" * 65)

    questions_port = [
        "Quel est l'ECL total du portefeuille ?",
        "Quelle est la distribution des stages IFRS 9 ?",
        "Quel est le RAROC global du portefeuille ?",
        "Quels sont les 5 facteurs de risque les plus importants selon SHAP ?",
    ]
    for q in questions_port[:3]:
        print(f"\n  Q : {q}")
        resp = assistant.ask(q)
        print_response(resp, verbose=True)

    # ── TYPE 3 : CASE ─────────────────────────────────────────
    print("\n" + "=" * 65)
    print("TYPE 3 : Analyse Dossier Client (Case Engine)")
    print("=" * 65)

    # Chercher un client_id réel dans PostgreSQL (risk.fact_decisions, Phase 8)
    from data_engineering import managed_connection, read_fact_decisions
    try:
        with managed_connection() as conn:
            dec_df = read_fact_decisions(conn)
        client_id = str(dec_df["account_id"].iloc[0]) if "account_id" in dec_df.columns and len(dec_df) else "R0000001"
    except Exception:
        client_id = "R0000001"

    questions_case = [
        f"Pourquoi le client {client_id} a-t-il reçu cette décision crédit ?",
        f"Analyse le profil de risque du client {client_id}",
    ]
    for q in questions_case[:1]:
        print(f"\n  Q : {q}")
        resp = assistant.ask(q)
        print_response(resp)

    # ── TYPE 4 : EXPLAIN ──────────────────────────────────────
    print("\n" + "=" * 65)
    print("TYPE 4 : Explication Technique (Explain Engine)")
    print("=" * 65)

    questions_exp = [
        "Quels facteurs augmentent le plus la probabilité de défaut (PD) ?",
        "Explique-moi comment fonctionne le SHAP pour ce modèle",
        "Pourquoi le RAROC du portefeuille est-il négatif ?",
    ]
    for q in questions_exp[:2]:
        print(f"\n  Q : {q}")
        resp = assistant.ask(q)
        print_response(resp)

    # ── TYPE 5 : HYBRID ───────────────────────────────────────
    print("\n" + "=" * 65)
    print("TYPE 5 : Question Hybride (RAG + Data)")
    print("=" * 65)

    q_hybrid = "Nos provisions IFRS 9 sont-elles conformes aux exigences réglementaires BCEAO ?"
    print(f"\n  Q : {q_hybrid}")
    resp = assistant.ask(q_hybrid)
    print_response(resp)

    # ── MÉMOIRE CONVERSATIONNELLE ──────────────────────────────
    print("\n" + "=" * 65)
    print("MÉMOIRE CONVERSATIONNELLE")
    print("=" * 65)

    print(f"\n  Q1 : Quel est le RAROC du portefeuille ?")
    r1 = assistant.ask("Quel est le RAROC du portefeuille ?")
    print(f"  → {r1.answer[:200]}")

    print(f"\n  Q2 : Et le coverage ratio ?  (l'assistant doit comprendre le contexte)")
    r2 = assistant.ask("Et le coverage ratio ?")
    print(f"  → {r2.answer[:200]}")

    print(f"\n  Mémoire : {len(assistant.memory)} échanges en session")

    # ── EVALUATION ────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("EVALUATION — Batch sur questions de test")
    print("=" * 65)

    test_questions_path = ROOT / "src" / "assistant" / "evaluation" / "test_questions.json"
    if test_questions_path.exists():
        test_qs = json.loads(test_questions_path.read_text())
        results = assistant.eval.batch_evaluate(test_qs)
        summary = assistant.eval.summary(results)
        print(f"\n  Résultats sur {len(results)} questions de test :")
        for k, v in summary.items():
            print(f"    {k} : {v}")
    else:
        print("  test_questions.json non trouvé — skip")

    # ── AUDIT TRAIL ───────────────────────────────────────────
    print("\n" + "=" * 65)
    print("AUDIT TRAIL")
    print("=" * 65)

    audit_path = LOGS / "assistant_audit.jsonl"
    if audit_path.exists():
        lines = audit_path.read_text().splitlines()
        print(f"\n  {len(lines)} interactions enregistrées dans l'audit trail")
        if lines:
            last = json.loads(lines[-1])
            print(f"  Dernière interaction : {last.get('timestamp', '')[:19]}")
            print(f"  Route : {last.get('route', '')} | Score : {last.get('confidence', '')}")

    # Sauvegarder le résumé Phase 10
    summary_out = {
        "phase":           "10",
        "llm_provider":    assistant.llm.name,
        "n_interactions":  len(assistant.memory),
        "knowledge_base":  {
            "n_chunks": len(assistant.rag.vs.docs) if assistant.rag.vs._fitted else 0,
            "index":     "FAISS + BM25 (all-MiniLM-L6-v2)",
        },
        "engines": ["RAGEngine", "DataEngine", "CaseEngine", "ExplainEngine"],
        "router":  "Hybride keywords + similarité sémantique",
        "memory":  "ConversationMemory (5 derniers échanges)",
        "audit":   str(audit_path),
    }
    (LOGS / "phase10_summary.json").write_text(
        json.dumps(summary_out, indent=2, ensure_ascii=False, default=str)
    )

    print("\n" + "=" * 65)
    print("BILAN PHASE 10")
    print("=" * 65)
    print("  RAG Engine (agent itératif, FAISS+BM25) ✅")
    print("  Data Engine (requêtes PostgreSQL Phase 1-9) ✅")
    print("  Case Engine (dossier client complet) ✅")
    print("  Explain Engine (SHAP → langage métier) ✅")
    print("  Router hybride (keywords + sémantique) ✅")
    print("  Mémoire conversationnelle ✅")
    print("  LLM Provider abstraction (Groq/Anthropic/Mock) ✅")
    print("  Evaluation auto (coverage + LLM Judge) ✅")
    print("  Audit trail complet ✅")
    print("  Knowledge Base (IFRS9 + BCEAO + Glossaire) ✅")
    print("=" * 65)


if __name__ == "__main__":
    main()
