"""BM25 检索器：零 API 消耗、无需 embedding，适合小规模文献语料。

设计要点：
  - 中文按字符 bigram 切分，英文按单词切分（避免依赖 jieba）
  - 单例 + 缓存索引：语料只在首次 retrieve 时建索引
  - 输出 Hit（含 score），供 explainer / api 作为文字证据附加
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from rank_bm25 import BM25Okapi

from .ingest import Document, load_documents


@dataclass
class Hit:
    doc_id: str
    title: str
    text: str
    source: str
    score: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.doc_id,
            "title": self.title,
            "text": self.text,
            "source": self.source,
            "score": round(self.score, 4),
        }


def _tokenize(text: str) -> list[str]:
    """中英文混合分词：英文/数字按词，中文按字符 bigram。"""
    import re
    tokens: list[str] = []
    for seg in re.findall(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]+", text.lower()):
        if seg[0].isdigit() or seg[0].isascii():
            tokens.append(seg)
        else:
            if len(seg) == 1:
                tokens.append(seg)
            else:
                tokens.extend(seg[i:i + 2] for i in range(len(seg) - 1))
    return tokens


class Retriever:
    def __init__(self, docs: list[Document]):
        self.docs = docs
        self.bm25 = BM25Okapi([_tokenize(d.searchable_text()) for d in docs]) if docs else None

    def retrieve(self, query: str, top_k: int = 3) -> list[Hit]:
        if not self.docs or self.bm25 is None:
            return []
        scores = self.bm25.get_scores(_tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: -scores[i])
        hits: list[Hit] = []
        for i in ranked[:top_k]:
            if scores[i] <= 0:
                continue
            d = self.docs[i]
            hits.append(Hit(d.id, d.title, d.text, d.source, float(scores[i])))
        return hits


@lru_cache(maxsize=1)
def get_retriever(corpus_dir: str | None = None) -> Retriever | None:
    """获取单例检索器（首次调用建索引）。无语料时返回 None。"""
    docs = load_documents(corpus_dir)
    return Retriever(docs) if docs else None
