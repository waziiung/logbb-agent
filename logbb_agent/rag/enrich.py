"""RAG 接入层：三个场景的统一封装，供 CLI 与 FastAPI 复用。

场景 1 term_answer —— 术语问答（「TPSA 是什么」）
场景 2 enrich_explanation —— 预测后附证据（描述符与 BBB 的关系）
场景 3 域外归因 —— 判定域外时附加适用域背景

红线：本模块只返回/拼接文字，绝不修改 prediction.logbb 或任何描述符值。
"""
from __future__ import annotations

import re
from typing import TYPE_CHECKING

from .retriever import Hit, get_retriever, _ZH_STOPWORDS

if TYPE_CHECKING:
    from ..agent.orchestrator import AgentResult


def _fmt_hit(h: Hit) -> str:
    return f"- {h.title}（来源：{h.source}）：{h.text}"


def _query_terms(text: str) -> set[str]:
    """提取查询里的术语候选：英文整词 + 中文连续串（不只取 bigram）。"""
    out: set[str] = set()
    for seg in re.findall(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]+", text.lower()):
        out.add(seg)
    return out


def _strip_zh_stopwords(seg: str) -> str:
    """剥掉中文疑问/虚词，得到查询骨架。

    例如「模型有什么局限」→「模型局限」，使被「有什么」隔断的 tag 仍能命中。
    长词优先替换，避免「什么」被单字「什」截断这类错误。
    """
    for w in sorted(_ZH_STOPWORDS, key=len, reverse=True):
        seg = seg.replace(w, "")
    return seg


def _has_term_signal(query: str) -> bool:
    """确定性守门：问题必须命中语料中的完整术语，否则不算术语问题。

    匹配规则（避免 BM25 常见字弱匹配）：
      - 英文：整词相等（TPSA、logBB、BCUT...）
      - 中文：查询连续串包含某个完整 tag，或某 tag 包含查询连续串；
              另用去虚词后的查询骨架再比一次（应对「模型有什么局限」这类问法）
    """
    retriever = get_retriever()
    if retriever is None:
        return False
    q_terms = _query_terms(query)
    tags: set[str] = set()
    title_words: set[str] = set()
    for doc in retriever.docs:
        title_words |= _query_terms(doc.title)
        for tag in doc.tags:
            tags.add(tag.lower())

    # 英文整词相等
    if q_terms & {t for t in tags | title_words if t[0].isascii()}:
        return True
    # 中文：完整 tag 出现在任一查询中文串里，或查询串是某 tag 的子串（长度>=2）
    zh_query = [t for t in q_terms if t and not t[0].isascii()]
    # 查询骨架：去掉「什么 / 有什么 / 如何」等疑问虚词后再比，覆盖插词问法
    zh_skeletons = [s for s in (_strip_zh_stopwords(q) for q in zh_query) if len(s) >= 2]
    for tag in tags:
        if tag and not tag[0].isascii():
            if any(tag in q or q in tag for q in zh_query):
                return True
            if any(tag in s or s in tag for s in zh_skeletons):
                return True
    return False


def term_answer(query: str, top_k: int = 2) -> str | None:
    """场景1：术语问答。无匹配时返回 None（让调用方决定如何回应）。"""
    retriever = get_retriever()
    if retriever is None or not _has_term_signal(query):
        return None
    hits = retriever.retrieve(query, top_k=top_k)
    if not hits:
        return None
    return "\n".join(_fmt_hit(h) for h in hits)


def collect_evidence(result: "AgentResult", top_k: int = 3) -> list[Hit]:
    """场景2+3：根据预测结果收集相关证据。

    检索词由「域内/域外状态 + 贡献最大的描述符名」组成，均为文字，
    不把 logBB 数值送进检索（避免数值通过 RAG 绕回来）。
    """
    retriever = get_retriever()
    if retriever is None:
        return []

    seen: set[str] = set()
    hits: list[Hit] = []

    # 场景3：域外时优先取适用域背景
    if not result.ad.in_domain:
        for h in retriever.retrieve("适用域 外推 杠杆 可靠性", top_k=1):
            if h.doc_id not in seen:
                seen.add(h.doc_id)
                hits.append(h)

    # 场景2：贡献最大的两个描述符各自的证据
    top = sorted(result.prediction.contributions, key=lambda c: -abs(c.weight))[:2]
    for c in top:
        for h in retriever.retrieve(c.descriptor, top_k=2):
            if h.doc_id not in seen:
                seen.add(h.doc_id)
                hits.append(h)
            if len(hits) >= top_k:
                break
        if len(hits) >= top_k:
            break

    return hits[:top_k]


def enrich_explanation(result: "AgentResult", top_k: int = 3) -> tuple[str, list[Hit]]:
    """把证据附加到解释文本末尾，返回（新解释, 证据列表）。"""
    hits = collect_evidence(result, top_k=top_k)
    if not hits:
        return result.explanation, []
    block = "\n【文献证据 · 仅供背景参考，不参与数值计算】\n" + "\n".join(_fmt_hit(h) for h in hits)
    return result.explanation + block, hits
