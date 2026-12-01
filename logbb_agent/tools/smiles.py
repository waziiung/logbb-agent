"""分子预处理：化合物名称 -> SMILES（PubChem）-> RDKit 校验标准化。

名称解析用 PubChem PUG REST（免费、无需 API key、不消耗中转站额度）。
网络不可用时可回退：调用方直接传 SMILES。
"""
from __future__ import annotations

import time
from urllib.parse import quote

import requests
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

PUG_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{name}/property/CanonicalSMILES/JSON"


def is_smiles(text: str) -> bool:
    """粗判输入是否已是 SMILES（含典型结构符号且能被 RDKit 解析）。"""
    text = text.strip()
    if any(c in text for c in "()[]=#"):
        return Chem.MolFromSmiles(text) is not None
    return False


def name_to_smiles(name: str, timeout: float = 10.0) -> str:
    """通过 PubChem 把化合物名转成 canonical SMILES。"""
    url = PUG_URL.format(name=quote(name, safe=""))
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    props = data["PropertyTable"]["Properties"][0]
    # PubChem 字段名几经变化：CanonicalSMILES / ConnectivitySMILES / SMILES
    smiles = (props.get("CanonicalSMILES") or props.get("ConnectivitySMILES")
              or props.get("SMILES"))
    if not smiles:
        raise ValueError(f"PubChem 未返回 SMILES: {name}")
    return smiles


def resolve_molecule(text: str) -> tuple[str, Chem.Mol]:
    """统一入口：输入名称或 SMILES，返回 (canonical_smiles, mol)。

    优先当 SMILES 解析；否则查 PubChem。
    """
    text = text.strip()
    if is_smiles(text):
        mol = Chem.MolFromSmiles(text)
    else:
        smiles = name_to_smiles(text)
        mol = Chem.MolFromSmiles(smiles)
        time.sleep(0.25)  # PubChem 礼貌间隔
    if mol is None:
        raise ValueError(f"无法解析分子: {text}")
    return Chem.MolToSmiles(mol, canonical=True), mol
