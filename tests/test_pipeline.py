"""端到端验证：SMILES -> 10 描述符 -> 闭式公式 -> logBB。

需要在 Python 3.11 环境运行（mordred 依赖）：
    .venv311/Scripts/python tests/test_pipeline.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from logbb_agent.tools.descriptors import calculate_descriptors
from logbb_agent.tools.formula import FormulaEngine

# 手算样例 1407B-2-18F：SMILES 来自 PETBD_v20240912.csv，论文 logBB_calc = -0.7958
SMILES = "NC(Cc1ccccc1CF)C(=O)O"
PAPER_DESCRIPTORS = {
    "LIT_TPSA": 63.32, "MDEO-11": 0.5, "LIT_SMR_VSA1": 14.29148,
    "BCUTare-1l": 2.188148, "LIT_PEOE_VSA8": 0.0, "MATS1se": -0.109374,
    "LIT_SMR_VSA5": 19.137253, "LIT_HalogenCount": 1.0, "Xp-0dv": 7.611742,
    "LIT_NumAliphaticCarbocycles": 0.0,
}
PAPER_LOGBB = -0.7958


def test_descriptors_from_smiles():
    """从 SMILES 算出的 10 个描述符与论文表12一致。"""
    calc = calculate_descriptors(SMILES)
    print("描述符复现（计算值 vs 论文值）：")
    for name, paper_val in PAPER_DESCRIPTORS.items():
        v = calc[name]
        assert v is not None, f"{name} 计算失败"
        err = abs(v - paper_val)
        print(f"  {name:<26} {v:>14.6f} vs {paper_val:>10.6f}  误差={err:.2e}")
        assert err < 1e-3, f"{name} 不一致: {v} vs {paper_val}"


def test_end_to_end_prediction():
    """完整链路：SMILES -> 描述符 -> 公式 -> logBB 复现论文 -0.7958。"""
    values = calculate_descriptors(SMILES)
    pred = FormulaEngine().predict(values)
    print(f"\n端到端预测 logBB = {pred.logbb:.6f}（论文 {PAPER_LOGBB}）")
    assert abs(pred.logbb - PAPER_LOGBB) < 1e-3


if __name__ == "__main__":
    test_descriptors_from_smiles()
    test_end_to_end_prediction()
    print("\n端到端验证通过")
