"""语料加载：读取 data/corpus/*.json，标准化为 Document 列表。

语料是可插拔的：把新的 JSON 文件丢进 data/corpus/ 即可被自动加载。
每条格式：{id, title, text, source, tags}
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ..config import DATA

CORPUS_DIR = DATA / "corpus"


@dataclass
class Document:
    id: str
    title: str
    text: str
    source: str
    tags: list[str]

    def searchable_text(self) -> str:
        """标题、正文、标签一起参与检索，中文按字符切分以适配 BM25。"""
        return " ".join([self.title, self.text, " ".join(self.tags)])


def load_documents(corpus_dir: Path | str | None = None) -> list[Document]:
    """加载语料目录下所有 JSON 文件（每个文件是文档数组）。"""
    directory = Path(corpus_dir) if corpus_dir else CORPUS_DIR
    docs: list[Document] = []
    if not directory.exists():
        return docs
    for path in sorted(directory.glob("*.json")):
        with open(path, encoding="utf-8") as f:
            items = json.load(f)
        for item in items:
            docs.append(Document(
                id=item.get("id", path.stem),
                title=item.get("title", ""),
                text=item.get("text", ""),
                source=item.get("source", ""),
                tags=item.get("tags", []),
            ))
    return docs
