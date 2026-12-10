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


def test_stopword_not_hijacking_ranking():
    """疑问虚词不得让无关条目抢占排序首位（回归：XGBoost 曾被 C10「为什么」抢）。"""
    r = get_retriever()
    hits = r.retrieve("XGBoost 是什么", top_k=1)
    assert hits and "XGBoost" in hits[0].title


def test_infix_question_still_matches():
    """插词问法应命中：「模型有什么局限」中的「有什么」不应阻断术语匹配。"""
    assert term_answer("模型有什么局限") is not None
    assert term_answer("TPSA 是什么意思") is not None


def test_stopword_guard_still_rejects():
    """去虚词匹配不得放过无关问题。"""
    for q in ("量子色动力学是什么", "今天天气如何", "红烧肉怎么做"):
        assert term_answer(q) is None


def test_rag_never_changes_prediction():
    """红线测试：加 RAG 前后 logBB 必须逐位相同。"""
    from logbb_agent.agent.orchestrator import AgentOrchestrator

    result = AgentOrchestrator().run("NC(Cc1ccccc1CF)C(=O)O")
    before = result.prediction.logbb
    enriched, hits = enrich_explanation(result)
    assert result.prediction.logbb == before
    assert enriched.startswith(result.explanation)
    assert len(hits) > 0
