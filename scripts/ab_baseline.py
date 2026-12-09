"""对照实验 A 组：裸 LLM（不给公式结果）能否给出可靠的 logBB。

与 verify_faithfulness.py 的 Agent 组（LLM 只解读已算好的结果）对照，
用于量化「LLM 直接估算数值」与「LLM 调用确定性工具」的差距。

用法：
    python scripts/ab_baseline.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from openai import OpenAI  # noqa: E402

from logbb_agent.agent.orchestrator import AgentOrchestrator  # noqa: E402
from logbb_agent.config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL  # noqa: E402

CASES = ["aspirin", "caffeine", "glucose", "methanol", "ibuprofen"]

PROMPT = (
    "你是药物化学专家。请给出化合物 {name}（SMILES: {smiles}）的 logBB 值"
    "（脑/血分布系数，log10(BB)）的估计。只输出一个数字，不要解释，"
    "不要加单位。如果你无法确定，输出 UNKNOWN。"
)

NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def ask_baseline(client: OpenAI, name: str, smiles: str) -> tuple[str, float | None]:
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": PROMPT.format(name=name, smiles=smiles)}],
        temperature=0.0,
        timeout=60,
    )
    text = (resp.choices[0].message.content or "").strip()
    if "UNKNOWN" in text.upper():
        return text, None
    nums = NUM_RE.findall(text)
    return text, (float(nums[0]) if nums else None)


def main() -> int:
    orchestrator = AgentOrchestrator()
    client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)

    print(f"模型: {LLM_MODEL}\n")
    print(f"{'化合物':<12}{'公式值':>9}{'裸LLM':>18}{'误差':>9}")
    print("-" * 50)

    rows = []
    numeric = 0
    errors = []
    for name in CASES:
        result = orchestrator.run(name, use_llm=False)
        tool_value = round(result.prediction.logbb, 4)
        try:
            raw, guess = ask_baseline(client, name, result.canonical_smiles)
        except Exception as e:
            print(f"{name:<12}{tool_value:>9.4f}{'CALL FAIL':>18}")
            continue
        if guess is None:
            print(f"{name:<12}{tool_value:>9.4f}{'拒答/UNKNOWN':>18}")
            rows.append({"compound": name, "tool": tool_value, "llm": None, "err": None})
            continue
        numeric += 1
        err = abs(guess - tool_value)
        errors.append(err)
        print(f"{name:<12}{tool_value:>9.4f}{guess:>18.4f}{err:>9.4f}")
        rows.append({"compound": name, "tool": tool_value, "llm": guess, "err": round(err, 4)})

    print("-" * 50)
    print(f"给出可解析数字: {numeric}/{len(CASES)}")
    if errors:
        mae = sum(errors) / len(errors)
        print(f"平均绝对误差: {mae:.4f}")
        print(f"误差 < 0.3 的比例: {sum(e < 0.3 for e in errors)}/{len(errors)}")
    print("\n对照结论：Agent 组数值 0 个不可溯源（见 verify_faithfulness.py），")
    print("裸 LLM 组的误差即为其数值幻觉的直接证据。")

    out = ROOT / "artifacts" / "ab_baseline_report.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"明细已写入 {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
