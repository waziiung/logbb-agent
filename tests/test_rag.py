"""RAG 证据层测试：检索有效性 + 数值不变红线。"""
from logbb_agent.rag.enrich import enrich_explanation, term_answer
from logbb_agent.rag.retriever import get_retriever


def test_corpus_loaded():
    r = get_retriever()
    assert r is not None
    assert len(r.docs) >= 10


def test_retrieve_tpsa():
    r = get_retriever()
    hits = r.retrieve("TPSA 极性表面积", top_k=3)
    assert hits
    assert any("TPSA" in h.title for h in hits)


def test_retrieve_applicability_domain():
    r = get_retriever()
    hits = r.retrieve("适用域 外推 杠杆", top_k=2)
    assert hits
    assert any("适用域" in h.title for h in hits)


def test_term_answer():
    ans = term_answer("TPSA 是什么")
    assert ans is not None and "极性表面积" in ans


def test_term_answer_no_match():
    assert term_answer("完全不相关的量子色动力学问题") is None


def test_rag_never_changes_prediction():
    """红线测试：加 RAG 前后 logBB 必须逐位相同。"""
    from logbb_agent.agent.orchestrator import AgentOrchestrator

    result = AgentOrchestrator().run("NC(Cc1ccccc1CF)C(=O)O")
    before = result.prediction.logbb
    enriched, hits = enrich_explanation(result)
    assert result.prediction.logbb == before
    assert enriched.startswith(result.explanation)
    assert len(hits) > 0
