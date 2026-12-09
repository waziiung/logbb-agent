"""logBB Agent 交互界面（Streamlit）。

架构原则：前端只通过 HTTP 调用 FastAPI，不直接 import 公式引擎。
因此前后端边界清晰，可单独替换界面而不动数值链路。

启动：
    # 终端1：先起 API
    uvicorn logbb_agent.api.app:app --host 127.0.0.1 --port 8000
    # 终端2：再起界面
    streamlit run web/app.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

# 允许从项目根 import（仅用于读取配置常量，不 import 公式引擎）
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

API_BASE = os.getenv("LOGMBB_API", "http://127.0.0.1:8000")

# 色盲友好配色（与论文出图一致）
C_BLUE = "#0072B2"    # 域内 / 正贡献
C_AMBER = "#E69F00"   # 负贡献 / 警示
C_GREEN = "#009E73"   # 成功
C_RED = "#D55E00"     # 域外告警

st.set_page_config(page_title="logBB Agent", page_icon="◈", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
  .block-container { padding-top: 1.2rem; max-width: 1200px; }
  h1 { font-size: 26px; font-weight: 600; }
  .badge { display:inline-block; padding:2px 10px; border-radius:999px; font-size:12px; margin-right:6px; }
  .metric-card { background:#F5F7FA; border-radius:10px; padding:14px 18px; }
  .big-num { font-size:34px; font-weight:600; line-height:1.2; }
  .step { font-size:13px; padding:4px 0; color:#444; }
  div[data-testid="stExpander"] { border:1px solid #E5E7EB; border-radius:10px; }
</style>
""", unsafe_allow_html=True)


# --------------------------- 后端调用 ---------------------------
def api_get(path: str, **kwargs):
    return requests.get(f"{API_BASE}{path}", timeout=kwargs.pop("timeout", 30), **kwargs)


def api_post(path: str, payload, timeout: int = 120):
    return requests.post(f"{API_BASE}{path}", json=payload, timeout=timeout)


def check_api() -> bool:
    try:
        r = api_get("/health", timeout=4)
        return r.status_code == 200
    except Exception:
        return False


# --------------------------- 头部 ---------------------------
st.markdown("# logBB Agent")
st.caption("自然语言驱动的血脑屏障渗透性预测 · 数值由确定性闭式公式产生，LLM 只解读，RAG 只提供证据")
st.markdown(
    '<span class="badge" style="background:#E8F2FA;color:#0072B2;">确定性公式</span>'
    '<span class="badge" style="background:#E9F5EC;color:#009E73;">数值零幻觉</span>'
    '<span class="badge" style="background:#FDF2E3;color:#B57400;">适用域守门</span>'
    '<span class="badge" style="background:#F3E8FB;color:#7B3FA0;">RAG 证据层</span>',
    unsafe_allow_html=True,
)

if not check_api():
    st.error(f"连不上后端 API（{API_BASE}）。请先在另一个终端启动：\n\n"
             f"`uvicorn logbb_agent.api.app:app --host 127.0.0.1 --port 8000`")
    st.stop()

tab1, tab2, tab3 = st.tabs(["单分子预测", "批量预测", "术语问答（RAG）"])


# =========================== Tab 1：单分子 ===========================
with tab1:
    col_input, col_result = st.columns([1, 1.4], gap="large")

    with col_input:
        st.subheader("输入")
        if "question" not in st.session_state:
            st.session_state["question"] = "NC(Cc1ccccc1CF)C(=O)O"
        question = st.text_input(
            "化合物名称或 SMILES",
            key="question",
            help="支持英文名（如 aspirin）或直接粘贴 SMILES；中文问句请写英文名。",
        )
        st.markdown("**试试这些**")
        c1, c2, c3 = st.columns(3)
        for col, label, val in [
            (c1, "1407B-2-18F", "NC(Cc1ccccc1CF)C(=O)O"),
            (c2, "aspirin", "aspirin"),
            (c3, "methanol 域外", "methanol"),
        ]:
            if col.button(label, use_container_width=True):
                st.session_state["question"] = val
                st.rerun()
        question = st.session_state["question"]

        use_llm = st.checkbox("LLM 解读", value=False, help="调中转站生成自然语言解读；数字仍由公式产生。")
        use_rag = st.checkbox("RAG 文献证据", value=True, help="附描述符定义等背景资料，不参与数值计算。")
        run = st.button("开始预测", type="primary", use_container_width=True)

    with col_result:
        st.subheader("预测结果")
        if run and question.strip():
            with st.spinner("正在计算……"):
                try:
                    resp = api_post("/predict", {
                        "molecule": question.strip(),
                        "use_llm": use_llm,
                        "use_rag": use_rag,
                    })
                    data = resp.json()
                except Exception as e:
                    st.error(f"请求失败：{e}")
                    st.stop()
            if resp.status_code != 200:
                st.error(f"预测失败：{data.get('detail', resp.status_code)}")
            else:
                # 工具链进度（示意流程，均已完成）
                steps = ["① 解析输入", "② 分子标准化", "③ 计算 10 个描述符",
                         "④ 公式查表 → logBB", "⑤ 适用域判定", "⑥ 生成解读"]
                with st.status("执行链路（6 步全部完成）", expanded=False) as s:
                    for step in steps:
                        s.write(f"✓ {step}")
                    s.update(label="执行链路：6 步完成", state="complete")

                # 核心指标
                m1, m2 = st.columns(2)
                logbb = data["logbb"]
                in_domain = data["in_domain"]
                with m1:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.markdown(f'<div class="big-num" style="color:{C_BLUE};">{logbb:.4f}</div>', unsafe_allow_html=True)
                    st.caption("预测 logBB（来源：formula.py 确定性计算）")
                    st.markdown('</div>', unsafe_allow_html=True)
                with m2:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    if in_domain:
                        st.markdown(f'<div class="big-num" style="color:{C_GREEN};">域内</div>', unsafe_allow_html=True)
                        st.caption("所有描述符在训练取值范围内")
                    else:
                        st.markdown(f'<div class="big-num" style="color:{C_RED};">域外</div>', unsafe_allow_html=True)
                        st.caption(data["domain_reason"])
                    st.markdown('</div>', unsafe_allow_html=True)

                st.markdown(f"**标准化 SMILES**：`{data['canonical_smiles']}`")

                # 可信度信号（阶段 0）：区间 + 适用域 + 完整性 + 边界敏感性
                if data.get("confidence"):
                    conf = data["confidence"]
                    st.markdown("**可信度评估**")
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        interval = conf.get("interval") or []
                        if len(interval) == 2:
                            cov = conf.get("coverage", 0.8)
                            st.metric(
                                f"{cov:.0%} 预测区间",
                                f"[{interval[0]:.2f}, {interval[1]:.2f}]",
                            )
                            st.caption("基于 86 样本实测残差（经验分位数）")
                    with c2:
                        nm = conf.get("n_missing", 0)
                        st.metric("描述符完整性", f"{10 - nm}/10")
                        st.caption("可计算的描述符数量")
                    with c3:
                        nflag = len(conf.get("boundary_flags") or [])
                        st.metric("贴边界描述符", f"{nflag}")
                        st.caption("权重可能跳变的维度")
                    verdict = conf.get("verdict", "")
                    if "不可信" in verdict or "低可信" in verdict:
                        st.warning(f"**{verdict}**")
                    elif "需谨慎" in verdict:
                        st.info(f"**{verdict}**")
                    else:
                        st.success(f"**{verdict}**")
                    if conf.get("warnings"):
                        with st.expander(f"告警明细（{len(conf['warnings'])} 条）"):
                            for w in conf["warnings"]:
                                st.markdown(f"- {w}")
                    cal = conf.get("calibration", {})
                    st.caption(
                        f"校准依据：n={cal.get('n', 0)}，R²={cal.get('r2', 0):.3f}，"
                        f"MAE={cal.get('mae', 0):.3f} · 区间仅量化不确定性，不改动上方点估计"
                    )

                # 逐描述符贡献（蓝 = 正，橙 = 负）
                st.markdown("**逐描述符贡献**")
                contrib = sorted(data.get("contributions", []), key=lambda c: -abs(c["weight"]))
                for c in contrib:
                    w = c["weight"]
                    color = C_BLUE if w >= 0 else C_AMBER
                    st.markdown(
                        f'<div style="display:flex;align-items:center;gap:8px;margin:3px 0;">'
                        f'<code style="width:190px;font-size:12px;">{c["descriptor"]}</code>'
                        f'<div style="flex:1;background:#EDF0F4;border-radius:4px;height:12px;overflow:hidden;">'
                        f'<div style="width:{min(abs(w)/0.6*100,100):.0f}%;height:12px;background:{color};"></div></div>'
                        f'<b style="width:70px;text-align:right;color:{color};font-size:12px;">{w:+.4f}</b>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                # 解读
                st.markdown("**解读**")
                st.info(data["explanation"].split("【文献证据")[0].strip())

                # 手算复核
                with st.expander("手算复核：查看每个描述符的取值、分段与权重"):
                    df = pd.DataFrame(contrib)
                    if not df.empty:
                        st.dataframe(
                            df.rename(columns={"descriptor": "描述符", "value": "取值", "segment": "命中分段", "weight": "权重"})
                              [["描述符", "取值", "命中分段", "权重"]],
                            use_container_width=True, hide_index=True,
                        )
                    st.caption("logBB = 截距 + 上表 10 个权重之和；截距与全部分段权重见 formula_params.json。")

                # 证据
                if data.get("evidence"):
                    with st.expander(f"文献证据（{len(data['evidence'])} 条 · 不参与数值计算）"):
                        for ev in data["evidence"]:
                            st.markdown(f"**{ev['title']}**  \n来源：{ev['source']}  \n{ev['text']}")
                            st.divider()
        else:
            st.info("在左侧输入化合物或 SMILES，点击「开始预测」。")


# =========================== Tab 2：批量 ===========================
with tab2:
    st.subheader("批量预测（CSV）")
    st.caption("上传含 molecule 列的 CSV，一次最多 50 个分子。")
    uploaded = st.file_uploader("选择 CSV 文件", type=["csv"])
    if uploaded is not None:
        try:
            df_in = pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"读取 CSV 失败：{e}")
            st.stop()
        if "molecule" not in df_in.columns:
            st.error("CSV 必须包含 molecule 列。")
        elif st.button("开始批量预测", type="primary"):
            molecules = df_in["molecule"].astype(str).tolist()
            if len(molecules) > 50:
                st.error("单次最多 50 个分子，请拆分文件。")
            else:
                with st.spinner(f"正在预测 {len(molecules)} 个分子……"):
                    try:
                        resp = api_post("/predict/batch", [{"molecule": m} for m in molecules], timeout=300)
                        rows = resp.json()
                    except Exception as e:
                        st.error(f"请求失败：{e}")
                        st.stop()
                if resp.status_code == 200:
                    def _interval_str(r):
                        iv = r.get("interval")
                        return f"[{iv[0]:.2f}, {iv[1]:.2f}]" if iv and len(iv) == 2 else ""

                    out = pd.DataFrame([{
                        "molecule": r["input"],
                        "SMILES": r["canonical_smiles"],
                        "logBB": r["logbb"],
                        "预测区间": _interval_str(r),
                        "适用域": "域内" if r["in_domain"] else "域外",
                        "贴边界数": len(r.get("boundary_flags") or []),
                        "可信结论": r.get("verdict") or "",
                        "说明": r["domain_reason"],
                    } for r in rows])
                    st.dataframe(out, use_container_width=True, hide_index=True)
                    st.download_button("下载结果 CSV", out.to_csv(index=False).encode("utf-8-sig"),
                                       "logbb_predictions.csv", "text/csv")
                else:
                    st.error(f"批量预测失败：{rows}")


# =========================== Tab 3：术语问答 ===========================
with tab3:
    st.subheader("术语问答 · RAG 检索")
    st.caption("直接问概念定义，例如「TPSA 是什么」「什么是适用域」。检索自 data/corpus/，零 API 消耗。")
    q = st.text_input("输入你的问题", value="TPSA 是什么")
    if st.button("检索", type="primary") and q.strip():
        with st.spinner("正在检索语料库……"):
            try:
                r = api_get("/term", params={"q": q.strip()})
                ans = r.json().get("answer")
            except Exception as e:
                st.error(f"请求失败：{e}")
                st.stop()
        if ans:
            st.success("检索到相关定义")
            st.markdown(ans)
            st.caption("以上为背景资料，不参与任何数值计算。")
        else:
            st.warning("语料库中没有匹配的条目。试试 TPSA、logBB、适用域、BCUT、VSA 等关键词。")

    st.divider()
    st.caption("知识库当前包含 10 个概念条目；往 data/corpus/ 加 JSON 即可扩展，无需改代码。")

st.divider()
st.caption("logBB Agent · 确定性公式 + LLM 解读 + RAG 证据 · 数值零幻觉设计")
