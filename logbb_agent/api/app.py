"""FastAPI 服务层：把 CLI 的确定性预测链路暴露为 HTTP 接口。

设计原则与 CLI 完全一致：
  - 数值只在工具层产生，本模块不含任何计算逻辑
  - LLM/RAG 只是可选的解读增强，失败或关闭不影响预测结果
  - 全局单例复用 FormulaEngine，避免每个请求都重新读 109 段权重

启动：
    uvicorn logbb_agent.api.app:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import os
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ..agent.orchestrator import AgentOrchestrator
from ..config import DESCRIPTOR_ORDER, LLM_MODEL

# 全局单例：公式权重只读一次；描述符计算按请求执行（依赖 RDKit/Mordred）
_ORCHESTRATOR = AgentOrchestrator()

app = FastAPI(
    title="logBB Agent API",
    description="自然语言驱动的血脑屏障渗透预测 —— 确定性闭式公式，零数值幻觉",
    version="0.2.0",
)


# ----------------------------- 请求 / 响应模型 -----------------------------
class PredictRequest(BaseModel):
    molecule: str = Field(..., min_length=1, description="化合物名称（英文）或 SMILES")
    use_llm: bool = Field(False, description="是否启用 LLM 解读（默认模板，不消耗 API）")
    use_rag: bool = Field(False, description="是否附 RAG 文献证据（默认关闭）")


class PredictResponse(BaseModel):
    input: str
    canonical_smiles: str
    logbb: float
    in_domain: bool
    domain_reason: str
    explanation: str
    descriptors: dict[str, float | None] | None = None
    contributions: list[dict[str, Any]] | None = None
    evidence: list[dict[str, Any]] | None = None
    # 阶段 0 可信度输出
    interval: list[float] | None = None
    coverage: float | None = None
    verdict: str | None = None
    boundary_flags: list[dict[str, Any]] | None = None
    n_missing: int | None = None
    confidence: dict[str, Any] | None = None


class DescriptorInfo(BaseModel):
    order: int
    name: str


class HealthResponse(BaseModel):
    status: str
    version: str
    llm_enabled: bool
    llm_model: str
    rag_enabled: bool


# ----------------------------- 端点 -----------------------------
@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """健康检查：报告服务状态与可选能力是否开启。"""
    try:
        from ..rag.retriever import get_retriever
        rag_enabled = get_retriever() is not None
    except Exception:
        rag_enabled = False
    return HealthResponse(
        status="ok",
        version="0.2.0",
        llm_enabled=bool(os.getenv("OPENAI_API_KEY")),
        llm_model=LLM_MODEL,
        rag_enabled=rag_enabled,
    )


@app.get("/descriptors", response_model=list[DescriptorInfo])
def descriptors() -> list[DescriptorInfo]:
    """返回公式使用的 10 个描述符及其顺序（与论文权重表一致）。"""
    return [DescriptorInfo(order=i + 1, name=d) for i, d in enumerate(DESCRIPTOR_ORDER)]


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    """核心端点：分子 → logBB 预测 + 适用域 + 解读（+ 可选文献证据）。"""
    try:
        result = _ORCHESTRATOR.run(req.molecule, use_llm=req.use_llm)
    except (ValueError, KeyError) as e:
        raise HTTPException(status_code=422, detail=f"分子解析/计算失败：{e}") from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"预测失败：{type(e).__name__}: {e}") from e

    evidence: list[dict[str, Any]] | None = None
    if req.use_rag:
        try:
            from ..rag.enrich import enrich_explanation
            # 证据只作为文字附注附加，绝不进入数值链路
            result.explanation, hits = enrich_explanation(result)
            evidence = [h.as_dict() for h in hits]
        except Exception:
            # RAG 是旁路增强，失败静默降级，不影响预测
            pass

    conf = result.confidence.as_dict() if result.confidence else None
    return PredictResponse(
        input=result.parsed.question,
        canonical_smiles=result.canonical_smiles,
        logbb=round(result.prediction.logbb, 6),
        in_domain=result.ad.in_domain,
        domain_reason=result.ad.reason,
        explanation=result.explanation,
        descriptors=result.descriptor_values,
        contributions=[c.as_dict() for c in result.prediction.contributions],
        evidence=evidence,
        interval=conf["interval"] if conf else None,
        coverage=conf["coverage"] if conf else None,
        verdict=conf["verdict"] if conf else None,
        boundary_flags=conf["boundary_flags"] if conf else None,
        n_missing=conf["n_missing"] if conf else None,
        confidence=conf,
    )


class TermResponse(BaseModel):
    query: str
    answer: str | None


@app.get("/term", response_model=TermResponse)
def term(q: str) -> TermResponse:
    """术语问答端点：检索概念定义，不走预测链路。"""
    from ..rag.enrich import term_answer
    return TermResponse(query=q, answer=term_answer(q))


@app.post("/predict/batch", response_model=list[PredictResponse])
def predict_batch(reqs: list[PredictRequest]) -> list[PredictResponse]:
    """批量预测：逐个走同一条确定性链路，单次最多 50 个。"""
    if len(reqs) > 50:
        raise HTTPException(status_code=400, detail="单次最多 50 个分子")
    return [predict(r) for r in reqs]
