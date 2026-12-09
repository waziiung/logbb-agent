"""可信度层 —— 阶段 0：把点估计升级为「数值 + 区间 + 可信度信号」。

三项能力：
  1. 预测区间：基于论文 86 个测试样本的实测残差分布（经验分位数），
     域内/域外分开给区间 —— 域外更宽。这是非参数方法，不假设正态。
  2. 适用域：复用 applicability.calculate_ad，但描述符缺失不再判为域内。
  3. 边界敏感性：计算每个描述符到最近分段边界的相对距离，
     <5% 标记为「贴边界」，提示该预测坐在分段跳变的悬崖边。

设计红线（与全项目一致）：
  本模块只读 golden_cases.csv 和 formula_params.json，
  只做统计与判读，绝不改动 formula.py 产生的 logBB 点估计。
  RAG 和 LLM 均不参与本模块。

为什么区间这么宽：论文 R²=0.486、MAE≈0.83，这是模型本身的不确定性，
本模块如实呈现，不用窄区间伪装高精度。
"""
from __future__ import annotations

import csv
import json
import math
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import DESCRIPTOR_ORDER, GOLDEN_CASES_PATH, PARAMS_PATH
from .applicability import ADResult, calculate_ad
from .formula import Prediction, _BOUNDARY_EPS

# 边界敏感性阈值：到最近分段边界的相对距离 < 该值即标记
BOUNDARY_REL_TOL = 0.05
# 「紧贴」阈值：相对距离 < 该值视为几乎压在切分点上，权重最不稳定
BOUNDARY_CRITICAL_TOL = 0.005
# 区间覆盖率：域内 80%，域外 90%（域外更保守）
COVERAGE_IN = 0.80
COVERAGE_OUT = 0.90


def _quantile(sorted_vals: list[float], q: float) -> float:
    """线性插值分位数，输入需已排序。"""
    if not sorted_vals:
        return float("nan")
    pos = (len(sorted_vals) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


@dataclass
class ResidualCalibration:
    """从 86 个测试样本学到的残差分布。懒加载，全进程只算一次。"""
    residuals: list[float] = field(default_factory=list)
    residuals_sorted: list[float] = field(default_factory=list)
    mae: float = 0.0
    r2: float = 0.0
    n: int = 0

    @classmethod
    def load(cls, path: Path = GOLDEN_CASES_PATH) -> "ResidualCalibration":
        cal = cls()
        with open(path, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        # 残差 = 实测 - 论文 calc（推理时从 SMILES 算全精度描述符，更接近论文 calc 列，
        # 而非 CSV 中截断到 4-6 位小数的显示值）
        for row in rows:
            cal.residuals.append(float(row["logBB_exp"]) - float(row["logBB_calc_paper"]))
        cal.residuals_sorted = sorted(cal.residuals)
        cal.mae = statistics.mean(abs(r) for r in cal.residuals)
        mean_exp = statistics.mean(float(r["logBB_exp"]) for r in rows)
        ss_res = sum((float(r["logBB_exp"]) - float(r["logBB_calc_paper"])) ** 2 for r in rows)
        ss_tot = sum((float(r["logBB_exp"]) - mean_exp) ** 2 for r in rows)
        cal.r2 = 1.0 - ss_res / ss_tot
        cal.n = len(rows)
        return cal

    def interval(self, logbb: float, in_domain: bool, coverage: float | None = None) -> tuple[float, float]:
        """给点估计加经验残差区间：[logbb + q_lo, logbb + q_hi]。

        残差中位数不为 0（+0.15），所以区间整体相对点估计偏正 —— 这是模型的
        系统性偏差，如实保留，不做居中校正。
        """
        if coverage is None:
            coverage = COVERAGE_IN if in_domain else COVERAGE_OUT
        alpha = (1.0 - coverage) / 2.0
        q_lo = _quantile(self.residuals_sorted, alpha)
        q_hi = _quantile(self.residuals_sorted, 1.0 - alpha)
        return (round(logbb + q_lo, 4), round(logbb + q_hi, 4))

    def as_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "r2": round(self.r2, 4),
            "mae": round(self.mae, 4),
            "source": "86 个测试样本实测残差（经验分位数，非参数）",
        }


_CALIBRATION: ResidualCalibration | None = None


def get_calibration() -> ResidualCalibration:
    """全局单例，避免每次预测都重读 CSV 和重算 R²。"""
    global _CALIBRATION
    if _CALIBRATION is None:
        _CALIBRATION = ResidualCalibration.load()
    return _CALIBRATION


@dataclass
class BoundaryFlag:
    """单个描述符的贴边界标记。"""
    descriptor: str
    value: float
    nearest_boundary: float
    rel_distance: float
    severity: str  # "critical"（紧贴切分点）| "near"（接近边界）
    segment_text: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "descriptor": self.descriptor,
            "value": round(self.value, 6),
            "nearest_boundary": round(self.nearest_boundary, 8),
            "rel_distance": round(self.rel_distance, 6),
            "severity": self.severity,
            "segment": self.segment_text[:60],
        }


def _nearest_boundary(descriptor: str, value: float, params: dict) -> tuple[float, float]:
    """返回 (最近边界值, 相对距离)。

    相对距离 = |value - boundary| / max(|boundary|, 段宽, eps)
    用段宽做分母可以对数量级差异很大的描述符（TPSA ~ 50 vs MATS1se ~ 0.01）统一阈值。
    返回 (inf, inf) 表示无可用边界。
    """
    segments = params["descriptors"][descriptor]
    intervals = [s["segment"] for s in segments if s["segment"]["kind"] == "interval"]
    if not intervals:
        return (float("inf"), float("inf"))

    best_dist = float("inf")
    best_boundary = float("inf")
    for seg in intervals:
        lo, hi = seg["lo"], seg["hi"]
        width = max(abs(hi - lo), 1e-12)
        scale = max(abs(lo), abs(hi), width, 1e-12)
        for boundary in (lo, hi):
            dist = abs(value - boundary) / scale
            if dist < best_dist:
                best_dist = dist
                best_boundary = boundary
    return (best_boundary, best_dist)


def boundary_sensitivity(
    descriptor_values: dict[str, float | None], params: dict | None = None
) -> list[BoundaryFlag]:
    """扫描 10 个描述符，返回所有贴边界（相对距离 <5%）的标记。"""
    if params is None:
        with open(PARAMS_PATH, encoding="utf-8") as f:
            params = json.load(f)

    flags: list[BoundaryFlag] = []
    for desc in DESCRIPTOR_ORDER:
        value = descriptor_values.get(desc)
        if value is None:
            continue
        boundary, rel_dist = _nearest_boundary(desc, float(value), params)
        if rel_dist < BOUNDARY_REL_TOL:
            severity = "critical" if rel_dist < BOUNDARY_CRITICAL_TOL else "near"
            flags.append(BoundaryFlag(
                descriptor=desc,
                value=float(value),
                nearest_boundary=boundary,
                rel_distance=rel_dist,
                severity=severity,
                segment_text="",  # 段信息由调用方从 Prediction.contributions 补
            ))
    return flags


@dataclass
class ConfidenceReport:
    """完整的可信度输出。logbb 字段原样取自 Prediction，不做任何修改。"""
    logbb: float
    interval: tuple[float, float]
    coverage: float
    calibration: dict[str, Any]
    domain: ADResult
    boundary_flags: list[BoundaryFlag]
    n_missing: int
    missing_descriptors: list[str]
    verdict: str
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            # 与 Prediction.as_dict() 用同样的 round(...,10)，序列化规则一致；
            # 数值本身仍是公式引擎原样透传，未经任何改动
            "logbb": round(self.logbb, 10),
            "interval": list(self.interval),
            "coverage": self.coverage,
            "calibration": self.calibration,
            "domain": self.domain.as_dict(),
            "boundary_flags": [f.as_dict() for f in self.boundary_flags],
            "n_missing": self.n_missing,
            "missing_descriptors": self.missing_descriptors,
            "verdict": self.verdict,
            "warnings": self.warnings,
        }


def assess(
    prediction: Prediction,
    descriptor_values: dict[str, float | None],
    ad: ADResult | None = None,
) -> ConfidenceReport:
    """预测后调用：汇总区间、适用域、完整性、边界敏感性，输出可信度结论。

    Args:
        prediction: FormulaEngine.predict() 的结果（点估计唯一来源）
        descriptor_values: 10 个描述符值
        ad: 可选的适用域结果；不给则内部调 calculate_ad
    """
    if ad is None:
        ad = calculate_ad(descriptor_values)

    cal = get_calibration()
    in_domain = ad.in_domain
    coverage = COVERAGE_IN if in_domain else COVERAGE_OUT
    lo, hi = cal.interval(prediction.logbb, in_domain, coverage)

    # 描述符完整性
    missing = [d for d in DESCRIPTOR_ORDER if descriptor_values.get(d) is None]
    n_missing = len(missing)

    # 边界敏感性
    flags = boundary_sensitivity(descriptor_values)
    # 把每个 flag 的 segment_text 从贡献分解里补齐
    seg_map = {c.descriptor: c.segment_text for c in prediction.contributions}
    for f in flags:
        f.segment_text = seg_map.get(f.descriptor, "")

    # 组装告警与结论（critical 与 near 分开报，避免所有提示一个语气）
    warnings: list[str] = []
    if n_missing:
        warnings.append(f"{n_missing} 个描述符无法计算，预测使用 missing 权重：{', '.join(missing)}")
    if not in_domain:
        warnings.append(f"适用域判定为域外：{ad.reason}")
    critical = [f for f in flags if f.severity == "critical"]
    near = [f for f in flags if f.severity == "near"]
    if critical:
        warnings.append(
            f"{len(critical)} 个描述符几乎压在切分点上，权重最不稳定："
            f"{', '.join(f.descriptor for f in critical)}"
        )
    if near:
        warnings.append(
            f"{len(near)} 个描述符接近分段边界：{', '.join(f.descriptor for f in near)}"
        )
    if not ad.in_domain and n_missing:
        verdict = "不可信：域外且描述符缺失，仅作趋势参考"
    elif not ad.in_domain:
        verdict = "低可信：域外样本，区间已放宽"
    elif n_missing:
        verdict = "低可信：描述符缺失，预测使用兜底权重"
    elif critical:
        verdict = "需谨慎：域内但有描述符紧贴切分点，建议结合区间判断"
    elif near:
        verdict = "基本可用：域内、描述符完整，个别描述符接近边界"
    else:
        verdict = "可用：域内、描述符完整、远离分段边界"

    return ConfidenceReport(
        logbb=prediction.logbb,  # 原样透传，不改数值
        interval=(lo, hi),
        coverage=coverage,
        calibration=cal.as_dict(),
        domain=ad,
        boundary_flags=flags,
        n_missing=n_missing,
        missing_descriptors=missing,
        verdict=verdict,
        warnings=warnings,
    )
