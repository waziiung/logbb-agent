"""命令行入口。

用法：
    python -m logbb_agent.cli "阿司匹林能过血脑屏障吗"
    python -m logbb_agent.cli "NC(Cc1ccccc1CF)C(=O)O" --llm
    python -m logbb_agent.cli "caffeine" --json
"""
from __future__ import annotations

import argparse
import json

from .agent.orchestrator import AgentOrchestrator

# 说明：.env 由 logbb_agent.config 在导入时加载（显式指向项目根目录），
# 因此这里无需再调用 load_dotenv()。


def main():
    parser = argparse.ArgumentParser(description="logBB Agent：自然语言驱动的血脑屏障渗透预测")
    parser.add_argument("input", help="化合物名称或 SMILES")
    parser.add_argument("--llm", action="store_true", help="启用 LLM 解读（默认用模板）")
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    args = parser.parse_args()

    result = AgentOrchestrator().run(args.input, use_llm=args.llm)

    if args.json:
        print(json.dumps(result.as_dict(), ensure_ascii=False, indent=2))
        return

    print("=" * 60)
    print(f"输入：{result.parsed.question}")
    print(f"标准化 SMILES：{result.canonical_smiles}")
    print(f"预测 logBB：{result.prediction.logbb:.4f}")
    print(f"适用域：{'域内' if result.ad.in_domain else '域外'} ({result.ad.reason})")
    print("-" * 60)
    print(result.explanation)
    print("=" * 60)


if __name__ == "__main__":
    main()
