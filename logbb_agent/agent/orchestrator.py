"""调度器：把确定性工具串成完整预测链路。

流程（数值全部来自工具层，LLM 不参与任何计算）：
  用户输入 -> 解析分子 -> 算10个描述符 -> 闭式公式预测 -> 适用域判定 -> 结构化结果

设计要点：LLM 调用被隔离在 explainer 里，即使 LLM 完全不可用，
本模块仍能产出完整的结构化预测结果（CLI 会降级为纯文本解读）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..tools import descriptors as desc_tools
from ..tools import smiles as smiles_tools
from ..tools.applicability import ADResult, calculate_ad
from ..tools.confidence import ConfidenceReport, assess
from ..tools.formula import FormulaEngine, Prediction
from .parser import ParsedInput, parse_user_input


@dataclass
class AgentResult:
    parsed: ParsedInput
    canonical_smiles: str
    descriptor_values: dict[str, float | None]
    prediction: Prediction
    ad: ADResult
    explanation: str = ""
    confidence: ConfidenceReport | None = None

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "input": self.parsed.question,
            "canonical_smiles": self.canonical_smiles,
            "descriptors": self.descriptor_values,
            "prediction": self.prediction.as_dict(),
            "applicability_domain": self.ad.as_dict(),
            "explanation": self.explanation,
        }
        if self.confidence is not None:
            out["confidence"] = self.confidence.as_dict()
        return out


class AgentOrchestrator:
    def __init__(self):
        self.formula = FormulaEngine()

    def run(self, user_input: str, use_llm: bool = False) -> AgentResult:
        """执行完整预测链路。"""
        # 1. 解析输入
        parsed = parse_user_input(user_input)

        # 2. 分子标准化（名称->SMILES 或 SMILES 校验）
        canonical, mol = smiles_tools.resolve_molecule(parsed.molecule_text)

        # 3. 计算 10 个描述符
        values = desc_tools.calculate_descriptors(canonical)

        # 4. 闭式公式预测（唯一数值来源）
        prediction = self.formula.predict(values)

        # 5. 适用域判定
        ad = calculate_ad(values)

        # 5b. 可信度评估：区间 + 边界敏感性 + 完整性（不改 prediction.logbb）
        confidence = assess(prediction, values, ad)

        result = AgentResult(parsed, canonical, values, prediction, ad, confidence=confidence)

        # 6. 解读（可选 LLM，失败不影响结果）
        from .explainer import generate_explanation
        result.explanation = generate_explanation(result, use_llm=use_llm)
        return result
