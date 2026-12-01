"""描述符计算：SMILES -> 论文最终入选的 10 个描述符。

6 个 LIT_ 描述符：用 RDKit 标准函数（对应 Supporting Information 表1 的 Calculation method）
4 个 Mordred 描述符：MDEO-11 / BCUTare-1l / MATS1se / Xp-0dv
"""
from __future__ import annotations

import math
from typing import Any

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors, Lipinski, MolSurf

RDLogger.DisableLog("rdApp.*")

# 论文描述符顺序（与 formula_params.json 一致）
DESCRIPTOR_ORDER = [
    "LIT_TPSA", "MDEO-11", "LIT_SMR_VSA1", "BCUTare-1l", "LIT_PEOE_VSA8",
    "MATS1se", "LIT_SMR_VSA5", "LIT_HalogenCount", "Xp-0dv",
    "LIT_NumAliphaticCarbocycles",
]

LIT_DESCRIPTORS = {
    "LIT_TPSA", "LIT_SMR_VSA1", "LIT_PEOE_VSA8", "LIT_SMR_VSA5",
    "LIT_HalogenCount", "LIT_NumAliphaticCarbocycles",
}
MORDRED_DESCRIPTORS = {"MDEO-11", "BCUTare-1l", "MATS1se", "Xp-0dv"}


def _safe(fn, *args, default=None):
    try:
        v = fn(*args)
        return default if v is None or (isinstance(v, float) and math.isnan(v)) else v
    except Exception:
        return default


def calc_lit_descriptors(mol: Chem.Mol) -> dict[str, float | None]:
    """计算 6 个文献描述符（RDKit 实现）。"""
    out: dict[str, float | None] = {}

    # TPSA
    out["LIT_TPSA"] = _safe(rdMolDescriptors.CalcTPSA, mol)

    # PEOE_VSA8 / SMR_VSA1 / SMR_VSA5: RDKit 的独立 VSA 函数
    out["LIT_PEOE_VSA8"] = _safe(MolSurf.PEOE_VSA8, mol)
    out["LIT_SMR_VSA1"] = _safe(MolSurf.SMR_VSA1, mol)
    out["LIT_SMR_VSA5"] = _safe(MolSurf.SMR_VSA5, mol)

    # HalogenCount: F/Cl/Br/I 原子计数
    out["LIT_HalogenCount"] = float(sum(
        1 for a in mol.GetAtoms() if a.GetSymbol() in ("F", "Cl", "Br", "I")
    ))

    # NumAliphaticCarbocycles: 脂肪族碳环数（Mordred 定义）
    # RDKit 用 SSSR：环内全为碳且无非芳香键
    out["LIT_NumAliphaticCarbocycles"] = float(_count_aliphatic_carbocycles(mol))

    return out


def _count_aliphatic_carbocycles(mol: Chem.Mol) -> int:
    """脂肪族碳环计数（近似 Mordred 的 nAliphaticCarbocycle）。"""
    if not mol.GetRingInfo().NumRings():
        return 0
    count = 0
    for ring in mol.GetRingInfo().AtomRings():
        if all(mol.GetAtomWithIdx(i).GetSymbol() == "C" for i in ring):
            # 环内键均为非芳香键
            ring_set = set(ring)
            if all(
                not mol.GetBondBetweenAtoms(i, j).GetIsAromatic()
                for i in ring for j in ring if i < j and j in ring_set
                and mol.GetBondBetweenAtoms(i, j) is not None
            ):
                count += 1
    return count


def calc_mordred_descriptors(mol: Chem.Mol) -> dict[str, float | None]:
    """计算 4 个 Mordred 描述符。"""
    try:
        from mordred import Calculator, descriptors
    except ImportError:
        return {d: None for d in MORDRED_DESCRIPTORS}

    calc = Calculator(descriptors, ignore_3D=True)
    # 直接对单个分子计算，返回 Mordred Result 对象（避免 pandas 版本差异）
    result = calc(mol)
    lookup = {str(k): v for k, v in result.items()}
    out: dict[str, float | None] = {}
    for d in MORDRED_DESCRIPTORS:
        v = lookup.get(d)
        if v is None:
            out[d] = None
            continue
        try:
            fv = float(v)
            out[d] = None if math.isnan(fv) else fv
        except (TypeError, ValueError):
            out[d] = None
    return out


def calculate_descriptors(smiles: str) -> dict[str, float | None]:
    """输入 SMILES，输出论文 10 个描述符的值字典。

    Raises:
        ValueError: SMILES 无法解析
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"无法解析 SMILES: {smiles}")
    result = calc_lit_descriptors(mol)
    result.update(calc_mordred_descriptors(mol))
    return {d: result.get(d) for d in DESCRIPTOR_ORDER}


def standardize_smiles(smiles: str) -> str:
    """RDKit 标准化：返回 canonical SMILES。"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"无法解析 SMILES: {smiles}")
    return Chem.MolToSmiles(mol, canonical=True)
