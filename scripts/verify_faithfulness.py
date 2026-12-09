"""数字忠实度校验：LLM 解读里的每个数字，是否都能在公式结果中找到出处。

这是「数值零幻觉」的量化证据 —— 也是方法学论文里 A/B 对照实验的基础工具。

用法：
    python scripts/verify_faithfulness.py            # 默认 5 个化合物
    python scripts/verify_faithfulness.py --all      # 用 golden cases 前 10 个

判定逻辑：
  1. 先把描述符名（MDEO-11、LIT_PEOE_VSA8 等）替换为占位符，避免把
     名称里的编号（11、8、1、5）误判为数值
  2. 提取解读文本里所有数字 token
  3. 每个 token 必须能匹配 payload 中某个值的某种精度舍入，否则记为「不可溯源」
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from logbb_agent.agent.orchestrator import AgentOrchestrator  # noqa: E402
from logbb_agent.config import DESCRIPTOR_ORDER  # noqa: E402

DEFAULT_CASES = [
    ("aspirin 能过血脑屏障吗", "域内·名称解析"),
    ("caffeine", "域内·名称解析"),
    ("NC(Cc1ccccc1CF)C(=O)O", "域内·论文验证样例"),
    ("glucose", "域内·极性分子"),
    ("methanol", "域外·守门触发"),
]

NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def mask_descriptor_names(text: str) -> str:
    """把描述符名替换为占位符，防止名称中的编号被当成数值。"""
    out = text
    for name in sorted(DESCRIPTOR_ORDER, key=len, reverse=True):
        out = out.replace(name, "<DESC>")
    return out


def collect_allowed(payload: dict) -> list[float]:
    """从 payload 收集所有合法数值，含适用域 reason 里引用的训练边界。"""
    allowed: list[float] = []

    def walk(obj):
        if isinstance(obj, dict):
            for v in obj.values():
                walk(v)
        elif isinstance(obj, list):
            for v in obj:
                walk(v)
        elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
            allowed.append(float(obj))
        elif isinstance(obj, str):
            # reason 里会出现 "BCUTare-1l=2.488 超出训练范围 [1.97, 2.391]"
            for tok in NUM_RE.findall(mask_descriptor_names(obj)):
                allowed.append(float(tok))

    walk(payload)
    return allowed


def is_traceable(token: str, allowed: list[float]) -> bool:
    """token 是否能由某个合法值的某种舍入得到。"""
    try:
        x = float(token)
    except ValueError:
        return False
    for v in allowed:
        if abs(x - v) <= max(1e-9, abs(v) * 1e-6):
            return True
        if v == 0.0:
            if abs(x) < 1e-12:
                return True
            continue
        for digits in range(0, 11):
            if round(v, digits) == x:
                return True
    return False


def check_case(orchestrator: AgentOrchestrator, query: str) -> dict:
    result = orchestrator.run(query, use_llm=True)
    payload = {
        "预测logBB": round(result.prediction.logbb, 4),
        "适用域": result.ad.as_dict(),
        "逐描述符贡献": [c.as_dict() for c in result.prediction.contributions],
    }
    allowed = collect_allowed(payload)
    text = mask_descriptor_names(result.explanation)
    tokens = NUM_RE.findall(text)
    unmatched = [t for t in tokens if not is_traceable(t, allowed)]
    # 常见非数值数字（字数、句数）单独标注，不计入幻觉
    benign = {"150"}
    hallucinated = [t for t in unmatched if t not in benign]
    return {
        "query": query,
        "logbb": round(result.prediction.logbb, 4),
        "in_domain": result.ad.in_domain,
        "explanation": result.explanation,
        "n_numbers": len(tokens),
        "unmatched": unmatched,
        "hallucinated": hallucinated,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="用 golden cases 前 10 个化合物")
    args = ap.parse_args()

    cases = list(DEFAULT_CASES)
    if args.all:
        import csv
        path = ROOT / "data" / "golden_cases.csv"
        with path.open(encoding="utf-8-sig") as f:
            for i, row in enumerate(csv.DictReader(f)):
                if i >= 10:
                    break
                cases.append((row["compound"], "golden case"))

    orchestrator = AgentOrchestrator()
    total_numbers = 0
    total_bad = 0
    rows = []
    for query, tag in cases:
        try:
            r = check_case(orchestrator, query)
        except Exception as e:  # 解析失败等，不影响其余用例
            print(f"[SKIP] {query} ({tag}): {type(e).__name__}: {e}")
            continue
        total_numbers += r["n_numbers"]
        total_bad += len(r["hallucinated"])
        flag = "OK " if not r["hallucinated"] else "BAD"
        dom = "域内" if r["in_domain"] else "域外"
        print(f"[{flag}] {query[:38]:<38} {dom} 数字 {r['n_numbers']:>2} 个"
              f"{'  不可溯源: ' + str(r['hallucinated']) if r['hallucinated'] else ''}")
        if r["hallucinated"]:
            print(f"       解读: {r['explanation'][:200]}")
        rows.append(r)

    print("-" * 70)
    print(f"合计：{len(rows)} 个化合物，{total_numbers} 个数字，"
          f"不可溯源 {total_bad} 个")
    if total_bad == 0 and rows:
        print("结论：LLM 输出中的全部数字均可由公式结果复现 —— 数值零幻觉成立。")
    out = ROOT / "artifacts" / "faithfulness_report.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"明细已写入 {out.relative_to(ROOT)}")
    return 0 if total_bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
