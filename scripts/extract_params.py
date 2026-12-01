"""从 Supporting Information_18.docx 提取公式参数和 golden cases。

一次性脚本：论文定稿后运行一次，产出 artifacts/formula_params.json 和 data/golden_cases.csv。
之后 Agent 运行只依赖这两个产物，不再依赖 docx。
"""
import csv
import json
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
SI_DOCX = Path(r"F:/我爱学习/BBB/BBB-article/Supporting Information_18.docx")
ROOT = Path(__file__).resolve().parents[1]


def read_tables(path):
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("word/document.xml"))
    tables = []
    for tbl in root.findall(".//" + W + "tbl"):
        rows = []
        for tr in tbl.findall(W + "tr"):
            cells = [
                "".join(t.text or "" for t in tc.iter(W + "t")).strip()
                for tc in tr.findall(W + "tc")
            ]
            rows.append(cells)
        tables.append(rows)
    return tables


def parse_segment(text):
    """把 '0.0 ≤ x <= 26.3' / '= 0' / 'missing or outside...' 解析成结构化区间。"""
    text = text.strip()
    if text.startswith("missing") or "outside" in text:
        return {"kind": "missing"}
    m = re.match(r"^([-\d.]+)\s*[≤<]\s*x\s*<=\s*([-\d.]+)$", text)
    if m:
        lo, hi = float(m.group(1)), float(m.group(2))
        # 首段写法为 '≤'，其余为 '<'
        lo_inclusive = "≤" in text
        return {"kind": "interval", "lo": lo, "hi": hi, "lo_inclusive": lo_inclusive}
    m = re.match(r"^=\s*(\d+)$", text)
    if m:
        return {"kind": "discrete", "value": int(m.group(1))}
    raise ValueError(f"无法解析分段: {text!r}")


def main():
    tables = read_tables(SI_DOCX)
    weight_rows = tables[3]      # 表3: Descriptor | Segment | Weight w
    calc_rows = tables[9]        # 表9: No | Compound | logBB_exp | logBB_calc | ...
    desc_a = tables[10]          # 表10: 5个描述符
    desc_b = tables[11]          # 表11: 另5个描述符
    hand_rows = tables[12]       # 表12: 手算验证样例

    # ---- 1. 权重表 ----
    descriptors = {}
    for desc, seg, w in weight_rows[1:]:
        if desc not in descriptors:
            descriptors[desc] = []
        descriptors[desc].append({
            "segment": parse_segment(seg),
            "segment_text": seg,
            "weight": float(w.replace("+", "")),
        })
    intercept = next(
        float(r[3]) for r in hand_rows[1:] if r[0] == "Intercept"
    )
    params = {
        "source": "Supporting Information_18.docx, Table 3 (weights) & Table 12 (intercept)",
        "intercept": intercept,
        "descriptors": descriptors,
        "descriptor_order": [d for d in descriptors],
    }
    out_json = ROOT / "artifacts" / "formula_params.json"
    out_json.write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] {out_json}  intercept={intercept}  descriptors={len(descriptors)}  "
          f"segments={sum(len(v) for v in descriptors.values())}")

    # ---- 2. golden cases: 86个测试集化合物 ----
    calc_map = {r[1]: r for r in calc_rows[1:]}
    a_map = {r[0]: r for r in desc_a[1:]}
    b_map = {r[0]: r for r in desc_b[1:]}
    columns = ["LIT_TPSA", "MDEO-11", "LIT_SMR_VSA1", "BCUTare-1l", "LIT_PEOE_VSA8",
               "MATS1se", "LIT_SMR_VSA5", "LIT_HalogenCount", "Xp-0dv",
               "LIT_NumAliphaticCarbocycles"]
    out_csv = ROOT / "data" / "golden_cases.csv"
    count = 0
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["compound", "logBB_exp", "logBB_calc_paper", *columns])
        for name, crow in calc_map.items():
            arow, brow = a_map.get(name), b_map.get(name)
            if not arow or not brow:
                continue
            # n.a. -> 空 (表示缺失值, 走 missing 权重)
            vals_a = [("" if v == "n.a." else v) for v in arow[1:6]]
            vals_b = [("" if v == "n.a." else v) for v in brow[1:6]]
            writer.writerow([name, crow[2], crow[3], *vals_a, *vals_b])
            count += 1
    print(f"[OK] {out_csv}  compounds={count}  columns={len(columns)}")

    # ---- 3. 手算样例单独存档 ----
    hand = {r[0]: {"value": r[1], "segment": r[2], "weight": r[3]}
            for r in hand_rows[1:]
            if r[0] not in ("Intercept",) and not r[0].startswith("Sum")}
    hand_json = ROOT / "data" / "hand_calculation_example.json"
    hand_json.write_text(json.dumps(hand, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] {hand_json}")


if __name__ == "__main__":
    main()
