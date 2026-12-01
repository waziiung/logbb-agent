"""闭式公式引擎 —— 整个项目唯一产生数值的模块。

输入 10 个描述符的值，按 Supporting Information 表 3 的分段权重查表求和，
输出 logBB 预测值及逐描述符贡献分解。纯 Python 实现，不依赖 rdkit/mordred/sklearn。

设计要点：
  1. 权重全部来自 artifacts/formula_params.json（论文的定稿参数），代码里不硬编码任何数字
  2. 缺失值走各描述符专属的 "missing or outside training range" 权重
  3. 每个描述符输出贡献分解，供 Agent 做可解释解读
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# 参数文件路径（相对项目根）
_PARAMS_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "formula_params.json"

# 边界容差：Supporting Information 表格里的描述符值只显示 4-6 位小数，
# 而分箱边界是全精度（如 0.4999999999999999 显示为 0.5，
# 18.88348407499998 显示为 18.8835）。为补偿这种表格截断，判定区间时
# 对边界放宽 1e-4。该值仍小于表3中绝大多数相邻段的间距，只有极少数
# 真实值恰好落在 1e-4 邻域内的样本会受影响（见 tests/test_formula.py 说明）。
_BOUNDARY_EPS = 1e-4


@dataclass
class Contribution:
    """单个描述符的贡献分解。"""
    descriptor: str
    value: float | None
    segment_text: str
    weight: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "descriptor": self.descriptor,
            "value": self.value,
            "segment": self.segment_text,
            "weight": round(self.weight, 10),
        }


@dataclass
class Prediction:
    """完整预测结果。"""
    logbb: float
    intercept: float
    contributions: list[Contribution]

    def as_dict(self) -> dict[str, Any]:
        return {
            "logbb": round(self.logbb, 10),
            "intercept": self.intercept,
            "contributions": [c.as_dict() for c in self.contributions],
        }


class FormulaEngine:
    """闭式分段加性公式引擎。

    用法：
        engine = FormulaEngine()
        pred = engine.predict({"LIT_TPSA": 63.32, "MDEO-11": 0.5, ...})
        print(pred.logbb)  # -0.7958...
    """

    def __init__(self, params_path: Path | str | None = None):
        path = Path(params_path) if params_path else _PARAMS_PATH
        with open(path, encoding="utf-8") as f:
            params = json.load(f)
        self.intercept: float = params["intercept"]
        self.descriptors: dict[str, list[dict]] = params["descriptors"]
        self.descriptor_order: list[str] = params["descriptor_order"]

    @staticmethod
    def _is_missing(value: Any) -> bool:
        return value is None or (isinstance(value, float) and math.isnan(value))

    def _find_segment(self, descriptor: str, value: Any) -> dict:
        """按值查找所属分段（返回含 segment/weight 的 dict）。"""
        segments = self.descriptors[descriptor]
        if self._is_missing(value):
            for seg in segments:
                if seg["segment"]["kind"] == "missing":
                    return seg
            raise ValueError(f"描述符 {descriptor} 缺少 missing 权重")

        x = float(value)
        for seg in segments:
            spec = seg["segment"]
            kind = spec["kind"]
            if kind == "discrete" and abs(x - spec["value"]) <= _BOUNDARY_EPS:
                return seg
            if kind == "interval":
                lo, hi = spec["lo"], spec["hi"]
                lower_ok = x >= lo - _BOUNDARY_EPS if spec["lo_inclusive"] else x > lo - _BOUNDARY_EPS
                if lower_ok and x <= hi + _BOUNDARY_EPS:
                    return seg

        # 值超出训练范围 -> 走 missing 权重（与论文编码一致）
        for seg in segments:
            if seg["segment"]["kind"] == "missing":
                return seg
        raise ValueError(f"描述符 {descriptor} 无法定位分段: {value}")

    def predict(self, descriptor_values: dict[str, Any]) -> Prediction:
        """输入描述符值字典，输出 logBB 预测与贡献分解。"""
        contributions: list[Contribution] = []
        total = self.intercept

        for desc in self.descriptor_order:
            if desc not in descriptor_values:
                raise KeyError(f"缺少描述符: {desc}")
            raw = descriptor_values[desc]
            value = None if self._is_missing(raw) else float(raw)
            seg = self._find_segment(desc, value)
            weight = seg["weight"]
            total += weight
            contributions.append(Contribution(
                descriptor=desc,
                value=value,
                segment_text=seg["segment_text"],
                weight=weight,
            ))

        return Prediction(logbb=total, intercept=self.intercept, contributions=contributions)


def format_explanation(pred: Prediction) -> str:
    """把贡献分解格式化成可读文本（不调用 LLM，供 CLI 兜底）。"""
    lines = [f"预测 logBB = {pred.logbb:.4f}（截距 {pred.intercept:.4f}）", "逐描述符贡献："]
    for c in sorted(pred.contributions, key=lambda x: -abs(x.weight)):
        val = "缺失" if c.value is None else f"{c.value:.4g}"
        lines.append(f"  {c.descriptor:<26} 值={val:<10} 权重={c.weight:+.4f}  [{c.segment_text}]")
    return "\n".join(lines)
