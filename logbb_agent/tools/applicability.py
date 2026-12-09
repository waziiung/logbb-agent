"""适用域（Applicability Domain）判定：Williams 图 leverage 方法。

论文 SI 表16 给出 h* = 0.0829（训练集杠杆警戒线）。
h = xᵀ(XᵀX)⁻¹x，其中 x 为 10 个描述符向量（缺失值以训练集中位数填补，
再做标准化）。h > h* 判为域外 —— 此时 Agent 明确告警，不强行下结论。

注意：完整 leverage 需要训练集的 X 矩阵。仓库不分发原始训练数据，
因此本模块提供两级策略：
  1. 若存在 artifacts/train_descriptors.npy（用户本地生成），做精确 leverage
  2. 否则用 heuristic：任一描述符超出其训练范围（表3的 missing 段边界）即判域外
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import PARAMS_PATH

H_STAR = 0.0829  # SI 表16


@dataclass
class ADResult:
    in_domain: bool
    method: str
    leverage: float | None
    reason: str

    def as_dict(self) -> dict:
        return {
            "in_domain": self.in_domain,
            "method": self.method,
            "leverage": self.leverage,
            "reason": self.reason,
        }


def heuristic_domain(
    descriptor_values: dict[str, float | None], params: dict
) -> ADResult:
    """无训练集时的启发式判定：描述符缺失或超出训练区间即域外。

    注意：缺失值（None）过去被 `continue` 跳过，导致所有描述符都算不出的分子
    反而拿到 in_domain=True —— 这是最危险的假阳性。现在缺失直接判域外。
    """
    violations = []
    missing = []
    for desc, value in descriptor_values.items():
        if value is None:
            missing.append(desc)
            continue
        segments = params["descriptors"][desc]
        intervals = [s["segment"] for s in segments if s["segment"]["kind"] == "interval"]
        if not intervals:
            continue
        lo = min(s["lo"] for s in intervals)
        hi = max(s["hi"] for s in intervals)
        if value < lo or value > hi:
            violations.append(f"{desc}={value:.4g} 超出训练范围 [{lo:.4g}, {hi:.4g}]")
    if missing:
        violations.insert(0, f"描述符无法计算：{', '.join(missing)}")
    if violations:
        return ADResult(False, "heuristic", None, "；".join(violations[:3]))
    return ADResult(True, "heuristic", None, "所有描述符均可计算且落在训练取值范围内")


def calculate_ad(descriptor_values: dict[str, float | None]) -> ADResult:
    """适用域判定入口。"""
    with open(PARAMS_PATH, encoding="utf-8") as f:
        params = json.load(f)

    train_matrix = PARAMS_PATH.parent / "train_descriptors.npy"
    if train_matrix.exists():
        # 精确 leverage（用户本地有训练集矩阵时启用）
        X_train = np.load(train_matrix)
        x = np.array([descriptor_values[d] if descriptor_values[d] is not None else np.nan
                      for d in params["descriptor_order"]], dtype=float)
        median = np.nanmedian(X_train, axis=0)
        x = np.where(np.isnan(x), median, x)
        mean, std = X_train.mean(axis=0), X_train.std(axis=0)
        std[std == 0] = 1.0
        xs = (x - mean) / std
        Xs = (X_train - mean) / std
        Xa = np.column_stack([np.ones(len(Xs)), Xs])
        xt = np.concatenate([[1.0], xs])
        try:
            h = float(xt @ np.linalg.pinv(Xa.T @ Xa) @ xt)
            return ADResult(h <= H_STAR, "leverage", h,
                            "杠杆值在警戒线内" if h <= H_STAR else "杠杆值超警戒线")
        except Exception:
            pass
    return heuristic_domain(descriptor_values, params)
