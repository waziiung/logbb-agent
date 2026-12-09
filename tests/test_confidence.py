"""阶段 0 可信度层测试。

验证三件事：
  1. 预测区间存在、域外更宽、且 logbb 点估计未被改动
  2. None 描述符不再被误判为域内（修掉最危险的假阳性）
  3. 贴边界样本能被标记出来（用对账中发现的真实偏差样本）
"""
import json
import math

import pytest

from logbb_agent.config import DESCRIPTOR_ORDER, PARAMS_PATH
from logbb_agent.tools.applicability import heuristic_domain
from logbb_agent.tools.confidence import (
    ResidualCalibration,
    assess,
    boundary_sensitivity,
    get_calibration,
)
from logbb_agent.tools.formula import FormulaEngine

with open(PARAMS_PATH, encoding="utf-8") as _f:
    PARAMS = json.load(_f)


@pytest.fixture(scope="module")
def engine():
    return FormulaEngine()


def test_calibration_loads_real_residuals():
    cal = get_calibration()
    assert cal.n == 86
    assert 0.48 < cal.r2 < 0.49, f"R² 未复现论文 0.486: {cal.r2}"
    assert 0.8 < cal.mae < 0.9, f"MAE 异常: {cal.mae}"


def test_interval_wider_out_of_domain():
    """域外区间必须比域内宽（覆盖率更高）。"""
    cal = get_calibration()
    lo_in, hi_in = cal.interval(-0.8, in_domain=True)
    lo_out, hi_out = cal.interval(-0.8, in_domain=False)
    assert (hi_out - lo_out) > (hi_in - lo_in), (
        f"域外区间未放宽: 域内 {hi_in - lo_in} vs 域外 {hi_out - lo_out}"
    )
    # 点估计必须落在区间内
    assert lo_in <= -0.8 <= hi_in
    assert lo_out <= -0.8 <= hi_out


def test_none_descriptor_is_out_of_domain():
    """核心修复：描述符全缺失过去判 in_domain=True，现在必须判域外。"""
    values = {d: None for d in DESCRIPTOR_ORDER}
    result = heuristic_domain(values, PARAMS)
    assert result.in_domain is False
    assert "无法计算" in result.reason


def test_partial_none_is_out_of_domain():
    """部分缺失也不能蒙混过关。"""
    values = {d: 0.5 for d in DESCRIPTOR_ORDER}
    values["MDEO-11"] = None
    result = heuristic_domain(values, PARAMS)
    assert result.in_domain is False
    assert "MDEO-11" in result.reason


def test_normal_molecule_still_in_domain(engine):
    """回归：10 个描述符都能算且在范围内时仍判域内，不能误伤。"""
    values = {
        "LIT_TPSA": 63.32, "MDEO-11": 0.5, "LIT_SMR_VSA1": 20.0,
        "BCUTare-1l": 2.0, "LIT_PEOE_VSA8": 13.0, "MATS1se": -0.13,
        "LIT_SMR_VSA5": 18.0, "LIT_HalogenCount": 1.0,
        "Xp-0dv": 8.0, "LIT_NumAliphaticCarbocycles": 0.0,
    }
    assert heuristic_domain(values, PARAMS).in_domain is True


def test_boundary_sensitivity_flags_near_boundary():
    """用对账中发现的真实偏差样本：BCUTare-1l=2.19299 距边界 2.192993267 仅 3e-6。"""
    values = {d: 0.5 for d in DESCRIPTOR_ORDER}
    values["BCUTare-1l"] = 2.19299
    flags = boundary_sensitivity(values, PARAMS)
    bcut_flags = [f for f in flags if f.descriptor == "BCUTare-1l"]
    assert bcut_flags, "贴边界描述符未被标记"
    assert bcut_flags[0].rel_distance < 0.05


def test_boundary_sensitivity_ignores_far_values():
    """远离边界的值不应被标记。"""
    values = {d: 0.5 for d in DESCRIPTOR_ORDER}
    values["LIT_TPSA"] = 53.0  # 段 (49.77,57.39] 中点，相对距离 >5%，远离边界
    flags = boundary_sensitivity(values, PARAMS)
    assert not any(f.descriptor == "LIT_TPSA" for f in flags)


def test_assess_never_changes_logbb(engine):
    """红线：可信度层绝不改动公式引擎的点估计。"""
    values = {
        "LIT_TPSA": 63.32, "MDEO-11": 0.5, "LIT_SMR_VSA1": 20.0,
        "BCUTare-1l": 2.0, "LIT_PEOE_VSA8": 13.0, "MATS1se": -0.13,
        "LIT_SMR_VSA5": 18.0, "LIT_HalogenCount": 1.0,
        "Xp-0dv": 8.0, "LIT_NumAliphaticCarbocycles": 0.0,
    }
    pred = engine.predict(values)
    report = assess(pred, values)
    assert report.logbb == pred.logbb
    assert report.as_dict()["logbb"] == pred.as_dict()["logbb"]
    assert report.interval[0] < report.logbb < report.interval[1]
    assert report.verdict


def test_assess_flags_missing_completeness(engine):
    """缺失描述符要在报告里显式列出，并给出低可信结论。"""
    values = {
        "LIT_TPSA": 63.32, "MDEO-11": None, "LIT_SMR_VSA1": 20.0,
        "BCUTare-1l": 2.0, "LIT_PEOE_VSA8": 13.0, "MATS1se": -0.13,
        "LIT_SMR_VSA5": 18.0, "LIT_HalogenCount": 1.0,
        "Xp-0dv": 8.0, "LIT_NumAliphaticCarbocycles": 0.0,
    }
    pred = engine.predict(values)
    report = assess(pred, values)
    assert report.n_missing == 1
    assert "MDEO-11" in report.missing_descriptors
    assert "不可信" in report.verdict or "低可信" in report.verdict
    assert any("描述符无法计算" in w for w in report.warnings)
