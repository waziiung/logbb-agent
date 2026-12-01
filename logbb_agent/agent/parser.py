"""输入解析：从用户输入里提取分子标识。

设计取舍：不用 LLM 做实体抽取（会引入不确定性），而是确定性判断：
  - 含结构符号（括号/键号）-> 当作 SMILES
  - 否则当作化合物名 -> PubChem 查询
LLM 只在最后解读环节介入。
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class ParsedInput:
    molecule_text: str      # SMILES 或化合物名
    input_kind: str         # "smiles" | "name"
    question: str           # 原始问题（供解读参考）


# 中文/英文问句后缀（这些词之后的内容不是化合物名的一部分）
_QUESTION_SUFFIXES = [
    "能过血脑屏障吗", "能通过血脑屏障吗", "的血脑屏障渗透性", "的血脑屏障透过率",
    "的logbb是多少", "的logbb", "能透过血脑屏障吗", "过血脑屏障吗",
    "能bb吗", "的bbb", "是什么", "是多少", "怎么样", "如何",
    " can cross the blood-brain barrier", " blood-brain barrier permeability",
    " logbb", " logbb?", " bbb", " permeability",
]
_STOPWORDS = {"logbb", "bbb", "blood", "brain", "barrier", "predict", "what", "the",
              "能", "能否", "多少", "预测", "渗透", "血脑", "屏障", "吗", "呢", "的", "过"}


def _strip_question(text: str) -> str:
    """去掉问句外壳，留下化合物名。"""
    s = text.strip()
    for suf in _QUESTION_SUFFIXES:
        idx = s.lower().find(suf.lower())
        if idx > 0:
            s = s[:idx]
            break
    return s.strip("，。？? ,.!")


def parse_user_input(text: str) -> ParsedInput:
    """确定性解析用户输入。"""
    question = text.strip()
    # 1. SMILES：带结构符号且能被 RDKit 解析
    candidates = re.findall(r"[A-Za-z0-9@\[\]\(\)=#+\-\.]{3,}", question)
    smiles_like = [c for c in candidates if any(s in c for s in "()[]=#")]
    if smiles_like:
        return ParsedInput(smiles_like[0], "smiles", question)

    # 2. 名称：先去问句外壳，再取最长 token（兼容中文）
    core = _strip_question(question)
    words = [w for w in re.split(r"[\s，,。]+", core)
             if w and w.lower() not in _STOPWORDS]
    if words:
        name = max(words, key=len)
    else:
        name = core
    return ParsedInput(name, "name", question)
