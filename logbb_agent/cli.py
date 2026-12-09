"""命令行入口。

用法：
    python -m logbb_agent.cli "阿司匹林能过血脑屏障吗"
    python -m logbb_agent.cli "NC(Cc1ccccc1CF)C(=O)O" --llm
    python -m logbb_agent.cli "caffeine" --json
    python -m logbb_agent.cli "aspirin" --rag          # 附 RAG 文献证据
    python -m logbb_agent.cli "TPSA 是什么" --term     # 术语问答（RAG）

.env 由 logbb_agent.config 在导入时加载（显式指向项目根目录），
因此这里无需再调用 load_dotenv()。
"""
from __future__ import annotations

import argparse
import json

from .agent.orchestrator import AgentOrchestrator


def main():
    parser = argparse.ArgumentParser(description="logBB Agent：自然语言驱动的血脑屏障渗透预测")
    parser.add_argument("input", help="化合物名称或 SMILES（--term 时为术语问题）")
    parser.add_argument("--llm", action="store_true", help="启用 LLM 解读（默认用模板）")
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    parser.add_argument("--rag", action="store_true", help="附加 RAG 文献证据（背景参考，不改数值）")
    parser.add_argument("--term", action="store_true", help="术语问答模式：检索概念定义，不做预测")
    args = parser.parse_args()

    # 术语问答模式：只走 RAG，不碰预测链路
    if args.term:
        from .rag.enrich import term_answer
        answer = term_answer(args.input)
        if answer is None:
            print(f"未在语料库中找到与「{args.input}」相关的条目。")
        else:
            print(f"【{args.input} · 文献定义】")
            print(answer)
            print("（以上为背景资料，不参与任何数值计算）")
        return

    result = AgentOrchestrator().run(args.input, use_llm=args.llm)

    evidence = None
    if args.rag:
        from .rag.enrich import enrich_explanation
        result.explanation, evidence = enrich_explanation(result)

    if args.json:
        payload = result.as_dict()
        if evidence is not None:
            payload["evidence"] = [h.as_dict() for h in evidence]
        print(json.dumps(payload, ensure_ascii=False, indent=2))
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
