"""
Tests Phase 10 — AI Risk Assistant & Knowledge Intelligence Layer
pytest tests/test_phase10.py -v
"""
import sys, json
from pathlib import Path
import pytest

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

from assistant.router import QueryRouter, QueryRoute
from assistant.memory.conversation_memory import ConversationMemory
from assistant.llm.api_provider import MockProvider
from assistant.engines.data_engine import DataEngine
from assistant.engines.explain_engine import ExplainEngine
from assistant.engines.case_engine import CaseEngine, _extract_client_id
from assistant.evaluation.llm_judge import AutoEvaluator, AssistantEvaluator
from assistant.knowledge.loader import load_markdown, load_text, _chunk_text

ROOT   = Path(__file__).resolve().parent.parent
PROC   = ROOT / "data" / "processed"
LOGS   = ROOT / "logs"
KNOW   = ROOT / "data" / "knowledge"


# ── Router ─────────────────────────────────────────────────────

def test_router_regulatory():
    router = QueryRouter()
    route  = router.route("Quelle est la définition du Stage 2 selon IFRS 9 ?")
    assert route.category == "REGULATORY"
    assert route.confidence > 0.5

def test_router_portfolio():
    router = QueryRouter()
    route  = router.route("Quel est l'ECL total du portefeuille ?")
    assert route.category == "PORTFOLIO"

def test_router_case():
    router = QueryRouter()
    route  = router.route("Pourquoi le client R0000001 a-t-il été rejeté ?")
    assert route.category == "CASE"

def test_router_explain():
    router = QueryRouter()
    route  = router.route("Pourquoi le RAROC est-il négatif ? Explique-moi.")
    assert route.category in ("EXPLAIN", "PORTFOLIO")

def test_router_hybrid():
    router = QueryRouter()
    route  = router.route("Nos provisions IFRS 9 respectent-elles les normes BCEAO ?")
    assert route.category in ("HYBRID", "REGULATORY", "PORTFOLIO")

def test_router_returns_dataclass():
    router = QueryRouter()
    route  = router.route("test question")
    assert isinstance(route, QueryRoute)
    assert hasattr(route, "category")
    assert hasattr(route, "confidence")
    assert hasattr(route, "reasoning")


# ── LLM Provider ───────────────────────────────────────────────

def test_mock_provider_available():
    mock = MockProvider()
    assert mock.is_available()

def test_mock_provider_generates():
    mock = MockProvider()
    resp = mock.generate("Qu'est-ce que le Stage 2 IFRS 9 ?")
    assert len(resp.content) > 20
    assert "stage" in resp.content.lower() or "ifrs" in resp.content.lower()

def test_mock_provider_portfolio():
    mock = MockProvider()
    resp = mock.generate("Quel est l'ECL total ?")
    assert "ecl" in resp.content.lower() or "xof" in resp.content.lower()

def test_mock_provider_name():
    mock = MockProvider()
    assert mock.name == "mock"


# ── Knowledge Base Loader ───────────────────────────────────────

def test_load_markdown_ifrs9():
    path = KNOW / "ifrs9" / "ifrs9_synthese.md"
    if not path.exists():
        pytest.skip("Fichier IFRS9 absent")
    docs = load_markdown(path)
    assert len(docs) > 0
    assert all("content" in d for d in docs)
    assert all("source" in d for d in docs)

def test_load_markdown_bceao():
    path = KNOW / "bceao" / "bceao_reglementation.md"
    if not path.exists():
        pytest.skip("Fichier BCEAO absent")
    docs = load_markdown(path)
    assert len(docs) > 0

def test_chunk_text_overlap():
    text  = " ".join([f"word{i}" for i in range(1000)])
    chunks= _chunk_text(text, "test.md")
    assert len(chunks) > 1
    # Vérifier que les chunks se chevauchent (overlap)
    contents = [c["content"].split() for c in chunks]
    if len(contents) >= 2:
        last_prev  = set(contents[0][-30:])
        first_next = set(contents[1][:30])
        assert len(last_prev & first_next) > 0

def test_chunk_metadata():
    chunks = _chunk_text("word " * 100, "test_source.md", page=5)
    for c in chunks:
        assert c["source"] == "test_source.md"
        assert c["page"] == 5


# ── Data Engine ─────────────────────────────────────────────────

@pytest.fixture(scope="module")
def data_engine():
    return DataEngine(MockProvider())

def test_data_engine_ecl(data_engine):
    result = data_engine.run("Quel est l'ECL total du portefeuille ?")
    assert "answer" in result
    assert "engine" in result
    assert result["engine"] == "data"

def test_data_engine_portfolio(data_engine):
    result = data_engine.run("Statistiques globales du portefeuille")
    assert "data" in result
    assert len(result["answer"]) > 10

def test_data_engine_shap(data_engine):
    result = data_engine.run("Quels sont les facteurs SHAP les plus importants ?")
    assert "answer" in result

def test_data_engine_stage(data_engine):
    result = data_engine.run("Distribution des stages IFRS 9")
    data   = result.get("data", {})
    assert "stage_distribution" in data or len(result["answer"]) > 0

def test_data_engine_raroc(data_engine):
    result = data_engine.run("Quel est le RAROC du portefeuille ?")
    assert "answer" in result


# ── Explain Engine ───────────────────────────────────────────────

@pytest.fixture(scope="module")
def explain_engine():
    return ExplainEngine(MockProvider())

def test_explain_pd(explain_engine):
    result = explain_engine.run("Pourquoi la PD est-elle élevée ?")
    assert "answer" in result
    assert result["engine"] == "explain"

def test_explain_raroc(explain_engine):
    result = explain_engine.run("Pourquoi le RAROC est négatif ?")
    assert "raroc" in result["context"].lower() or "raroc" in result["answer"].lower()

def test_explain_shap(explain_engine):
    result = explain_engine.run("Quels facteurs SHAP influencent la PD ?")
    assert "answer" in result

def test_explain_lgd(explain_engine):
    result = explain_engine.run("Comment interpréter le LGD ?")
    assert "answer" in result


# ── Case Engine ───────────────────────────────────────────────────

def test_extract_client_id_retail():
    cid = _extract_client_id("Pourquoi R0000001 a été rejeté ?")
    assert cid == "R0000001"

def test_extract_client_id_cli():
    cid = _extract_client_id("Analyse le dossier CLI001234")
    assert cid == "CLI001234"

def test_extract_client_id_none():
    cid = _extract_client_id("Quel est l'ECL total ?")
    assert cid is None

def test_case_engine_no_id():
    engine = CaseEngine(MockProvider())
    result = engine.run("Analyse le dossier de ce client")
    assert "préciser" in result["answer"].lower() or "identifiant" in result["answer"].lower()

def test_case_engine_with_id():
    engine = CaseEngine(MockProvider())
    result = engine.run("Analyse le dossier de R0000001")
    assert "answer" in result
    assert result["engine"] == "case"


# ── Conversation Memory ────────────────────────────────────────────

def test_memory_add_turn():
    mem = ConversationMemory(max_turns=3)
    mem.add("Q1", "A1", "PORTFOLIO")
    assert len(mem) == 1

def test_memory_max_turns():
    mem = ConversationMemory(max_turns=2)
    for i in range(5):
        mem.add(f"Q{i}", f"A{i}", "PORTFOLIO")
    assert len(mem) == 2

def test_memory_history_text():
    mem = ConversationMemory()
    mem.add("Quel est l'ECL ?", "ECL = 2.3 Mds XOF", "PORTFOLIO")
    history = mem.get_history_text()
    assert "ECL" in history

def test_memory_last_client_id():
    mem = ConversationMemory()
    mem.add("Analyse R0000001", "Le client R0000001...", "CASE")
    cid = mem.get_last_client_id()
    assert cid == "R0000001"

def test_memory_clear():
    mem = ConversationMemory()
    mem.add("Q", "A", "PORTFOLIO")
    mem.clear()
    assert len(mem) == 0


# ── Evaluation ─────────────────────────────────────────────────────

def test_auto_evaluator_metrics():
    evaluator = AutoEvaluator()
    context   = "Le Stage 2 selon IFRS 9 correspond à une augmentation significative du risque de crédit."
    answer    = "Le Stage 2 en IFRS 9 est lié au SICR, c'est-à-dire une hausse notable du risque de crédit."
    metrics   = evaluator.evaluate("Qu'est-ce que le Stage 2 ?", context, answer)
    assert 0 <= metrics.fidelity_score <= 1
    assert 0 <= metrics.coverage_score <= 1
    assert 0 <= metrics.hierarchical_score <= 1

def test_llm_judge_with_mock():
    from assistant.evaluation.llm_judge import LLMJudge
    judge  = LLMJudge(MockProvider())
    result = judge.judge(
        "Qu'est-ce que le Stage 2 ?",
        "Stage 2 correspond au SICR selon IFRS 9 §5.5.3",
        "Le Stage 2 est déclenché par le SICR.",
    )
    assert 0 <= result.correctness <= 1
    assert 0 <= result.faithfulness <= 1
    assert 0 <= result.hallucination <= 1

def test_evaluator_batch():
    evaluator  = AssistantEvaluator(llm_provider=MockProvider(), use_llm_judge=False)
    test_items = [
        {"question": "ECL total ?", "context": "ECL = 2.3 Mds", "expected_answer": "ECL est 2.3 Mds XOF", "category": "PORTFOLIO"},
        {"question": "Stage 2 ?",   "context": "Stage 2 = SICR",  "expected_answer": "Stage 2 correspond au SICR", "category": "REGULATORY"},
    ]
    results = evaluator.batch_evaluate(test_items)
    assert len(results) == 2
    summary = evaluator.summary(results)
    assert "avg_overall_score" in summary


# ── Phase 10 Outputs ────────────────────────────────────────────────

def test_phase10_audit_exists():
    """L'audit trail de l'assistant doit exister après run_phase10."""
    path = LOGS / "assistant_audit.jsonl"
    if not path.exists():
        pytest.skip("run_phase10.py non encore exécuté")
    lines = path.read_text().splitlines()
    assert len(lines) > 0

def test_phase10_audit_schema():
    path = LOGS / "assistant_audit.jsonl"
    if not path.exists():
        pytest.skip("run_phase10.py non encore exécuté")
    record = json.loads(path.read_text().splitlines()[0])
    for key in ["user_question", "route", "sources_used", "answer", "timestamp"]:
        assert key in record

def test_phase10_summary():
    path = LOGS / "phase10_summary.json"
    if not path.exists():
        pytest.skip("run_phase10.py non encore exécuté")
    s = json.loads(path.read_text())
    assert s["phase"] == "10"
    assert "engines" in s
    assert len(s["engines"]) >= 4
