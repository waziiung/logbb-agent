"""解读生成：唯一允许调用 LLM 的模块。

红线：LLM 只接收已经算好的结构化结果，负责"翻译成人话"；
不允许 LLM 计算、修改或推测任何数值。prompt 明确要求原样引用数字。
LLM 不可用时自动降级为纯模板文本（数值链路不受影响）。
"""
from __future__ import annotations

import json
import os

from ..config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, ENABLE_LLM
from ..tools.formula import format_explanation
from .orchestrator import AgentResult

SYSTEM_PROMPT = """你是药物化学助手。用户给出一个化合物的 logBB（脑/血分布系数）预测结果。
严格规则：
1. 原样引用所有数值，禁止计算、四舍五入或改动任何数字
2. 只根据提供的逐描述符贡献做解释，不要编造未提供的信息
3. 如果适用域判定为域外，必须明确提醒用户预测可靠性有限
4. 用中文回答，控制在 150 字以内
5. 用纯文本回答，不要使用 Markdown 标记（不要用 ** 加粗、# 标题、` 代码符号）"""


def generate_explanation(result: AgentResult, use_llm: bool = False) -> str:
    """生成解读文本。LLM 失败或关闭时降级为模板。"""
    fallback = _template_explanation(result)
    if not (use_llm and ENABLE_LLM and LLM_API_KEY and LLM_BASE_URL):
        return fallback
    try:
        from openai import OpenAI
        client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)
        payload = {
            "预测logBB": round(result.prediction.logbb, 4),
            "适用域": result.ad.as_dict(),
            "逐描述符贡献": [c.as_dict() for c in result.prediction.contributions],
        }
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            temperature=0.2,
            timeout=30,
        )
        return resp.choices[0].message.content.strip() or fallback
    except Exception as e:
        return fallback + f"\n（LLM 解读不可用，已用模板兜底：{type(e).__name__}）"


def _template_explanation(result: AgentResult) -> str:
    """纯模板解读，不调用任何外部服务。"""
    logbb = result.prediction.logbb
    ad_note = ("✓ 适用域内：所有描述符位于训练取值范围内，预测相对可靠。"
               if result.ad.in_domain else
               f"⚠ 适用域外：{result.ad.reason}，请谨慎解读该预测。")
    if logbb > 0:
        tendency = "倾向较高的脑/血分布（较易透过血脑屏障）"
    elif logbb > -1:
        tendency = "中等脑/血分布"
    else:
        tendency = "倾向较低的脑/血分布（较难透过血脑屏障）"
    top = sorted(result.prediction.contributions, key=lambda c: -abs(c.weight))[:3]
    drivers = "；".join(f"{c.descriptor} 贡献 {c.weight:+.4f}" for c in top)
    return (f"预测 logBB = {logbb:.4f}，{tendency}。\n"
            f"{ad_note}\n主要贡献描述符：{drivers}。")
