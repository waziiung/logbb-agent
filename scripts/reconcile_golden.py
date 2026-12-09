"""86 个测试样本的只读对账脚本（阶段 0 第 1 步）。

目的：
  1. 用 data/golden_cases.csv 里现成的 10 个描述符值跑 FormulaEngine，
     与论文给出的 logBB_calc_paper 逐位对账 —— 验证公式引擎实现无误
  2. 计算 R²(calc, exp)，确认能复现论文的 0.486
  3. 输出残差分布，作为后续预测区间的地基

本脚本只读：不修改任何模块、不写回 CSV、不产生 artifacts。
用法：
    .venv311/Scripts/python.exe scripts/reconcile_golden.py
"""
from __future__ import annotations

import csv
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from logbb_agent.config import DESCRIPTOR_ORDER, PARAMS_PATH
from logbb_agent.tools.formula import FormulaEngine

GOLDEN = ROOT / "data" / "golden_cases.csv"


def r2(actual: list[float], predicted: list[float]) -> float:
    """决定系数 R² = 1 - SS_res / SS_tot。"""
    if len(actual) != len(predicted) or not actual:
        raise ValueError("样本数不一致或为空")
    mean = statistics.mean(actual)
    ss_res = sum((a - p) ** 2 for a, p in zip(actual, predicted))
    ss_tot = sum((a - mean) ** 2 for a in actual)
    return 1.0 - ss_res / ss_tot


def quantile(sorted_vals: list[float], q: float) -> float:
    """线性插值分位数。"""
    if not sorted_vals:
        return float("nan")
    pos = (len(sorted_vals) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def main() -> None:
    engine = FormulaEngine()
    print(f"描述符顺序: {DESCRIPTOR_ORDER}")
    print(f"参数文件: {PARAMS_PATH.relative_to(ROOT)}")
    print(f"截距: {engine.intercept:.10f}\n")

    with open(GOLDEN, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    print(f"样本数: {len(rows)}")

    calc: list[float] = []
    paper: list[float] = []
    exp: list[float] = []
    repro_err: list[float] = []
    residuals: list[float] = []
    missing_counts: list[int] = []

    for row in rows:
        values: dict[str, float | None] = {}
        for desc in DESCRIPTOR_ORDER:
            raw = row[desc].strip()
            values[desc] = float(raw) if raw else None
        missing_counts.append(sum(v is None for v in values.values()))

        pred = engine.predict(values)
        calc.append(pred.logbb)
        paper.append(float(row["logBB_calc_paper"]))
        exp.append(float(row["logBB_exp"]))

        repro_err.append(abs(pred.logbb - float(row["logBB_calc_paper"])))
        residuals.append(float(row["logBB_exp"]) - pred.logbb)

    # ---- 1. 公式引擎复现度 ----
    print("\n=== 1. 公式引擎 vs 论文 calc 列 ===")
    print(f"  最大绝对误差 : {max(repro_err):.6f}")
    print(f"  中位绝对误差 : {statistics.median(repro_err):.6f}")
    for tol in (1e-4, 5e-4, 1e-3, 1e-2):
        n = sum(e <= tol for e in repro_err)
        print(f"  |err| <= {tol:<8g}: {n:>2}/86 ({n / 86 * 100:.1f}%)")
    worst = sorted(range(len(repro_err)), key=lambda i: -repro_err[i])[:5]
    print("  误差最大的 5 个样本:")
    for i in worst:
        print(f"    {rows[i]['compound']:<16} calc={calc[i]:+.6f} "
              f"paper={paper[i]:+.6f} err={repro_err[i]:.6f}")

    # ---- 2. R² 复现 ----
    print("\n=== 2. R² 复现 ===")
    r2_paper = r2(exp, paper)
    r2_engine = r2(exp, calc)
    print(f"  R²(paper calc, exp) = {r2_paper:.4f}   <- 论文报告 0.486")
    print(f"  R²(engine calc, exp) = {r2_engine:.4f}   <- 本次实现")
    print(f"  差值 = {abs(r2_engine - r2_paper):.6f}")

    # ---- 3. 残差分布 ----
    print("\n=== 3. 残差分布 (exp - calc) ===")
    s = sorted(residuals)
    print(f"  n    = {len(s)}")
    print(f"  mean = {statistics.mean(s):+.4f}")
    print(f"  std  = {statistics.stdev(s):.4f}")
    print(f"  min  = {s[0]:+.4f}")
    print(f"  max  = {s[-1]:+.4f}")
    for q in (0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975):
        print(f"  q{int(q * 100):>2}  = {quantile(s, q):+.4f}")
    mae = statistics.mean(abs(r) for r in residuals)
    print(f"  MAE  = {mae:.4f}")
    within = lambda t: sum(abs(r) <= t for r in residuals)
    for t in (0.2, 0.3, 0.5):
        n = within(t)
        print(f"  |res| <= {t}: {n}/86 ({n / 86 * 100:.1f}%)")

    # ---- 4. 描述符缺失情况 ----
    print("\n=== 4. 描述符缺失情况 ===")
    n_missing = sum(c > 0 for c in missing_counts)
    print(f"  含缺失描述符的样本: {n_missing}/86")
    if n_missing:
        for i, c in enumerate(missing_counts):
            if c:
                miss = [d for d, v in zip(
                    DESCRIPTOR_ORDER,
                    [None if not rows[i][d].strip() else float(rows[i][d]) for d in DESCRIPTOR_ORDER],
                ) if v is None]
                print(f"    {rows[i]['compound']:<16} 缺 {c} 个: {miss}")

    # ---- 结论 ----
    ok_repro = max(repro_err) < 1e-2 and statistics.median(repro_err) < 1e-3
    ok_r2 = abs(r2_engine - r2_paper) < 0.02
    print("\n=== 结论 ===")
    print(f"  公式引擎复现论文 calc 列 : {'PASS' if ok_repro else 'FAIL'}")
    print(f"  R² 复现论文 0.486        : {'PASS' if ok_r2 else 'FAIL'}")
    print("  " + ("地基成立，可以继续做区间与边界敏感性。" if ok_repro and ok_r2
                 else "地基不成立，必须先查描述符计算，暂停后续改动。"))


if __name__ == "__main__":
    main()
