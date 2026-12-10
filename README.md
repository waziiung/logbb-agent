# logBB Agent

自然语言驱动的血脑屏障渗透性预测工具。核心是**可解释闭式公式**——所有数值由确定性 Python 函数产生，LLM 只负责解析输入和生成解读，**不参与任何计算**。

> 输入「aspirin 能过血脑屏障吗」→ 输出 logBB 预测值、适用域判定、逐描述符贡献分解。

## 核心设计

| 卖点 | 实现方式 |
|---|---|
| **数值零幻觉** | 预测值 100% 来自 `formula.py` 查表求和；LLM 只接收已算好的结构化 JSON，prompt 禁止改动数字 |
| **可手算复核** | 输出每个描述符命中的分段与权重，109 个权重全部来自论文 Supporting Information 表 3，任何人都能在纸上复算 |
| **适用域守门** | 域外化合物明确告警并说明哪个描述符越界，不强行下结论 |
| **LLM 可降级** | 无 API key 或网络失败时自动切模板解读，核心预测链路照常运行 |

## 架构

```mermaid
flowchart TD
    U(["用户输入<br/>aspirin 能过血脑屏障吗"]) --> P["① parser<br/>剥离问句，提取化合物"]
    P --> S["② smiles<br/>PubChem 名称解析 + RDKit 标准化"]
    S --> D["③ descriptors<br/>SMILES → 10 个描述符"]
    D --> F["④ formula ★<br/>109 段权重查表 → logBB"]
    F --> A["⑤ applicability<br/>适用域判定"]
    A --> E["⑥ explainer ★<br/>LLM 生成解读"]
    E --> O(["输出<br/>logBB + 域内/域外 + 逐描述符贡献"])

    R["RAG 证据层<br/>BM25 检索语料"] -. "仅附文字，不改数值" .-> E
    C[("data/corpus/<br/>概念与文献片段")] --> R

    subgraph det ["确定性层 — 零 LLM、零网络调用"]
        D
        F
        A
    end

    subgraph llm ["LLM 层 — 只组织语言，不产生数字"]
        E
    end

    subgraph ev ["证据层 — 旁路增强"]
        R
        C
    end

    classDef detbox fill:#E8F2FA,stroke:#0072B2,stroke-width:1.5px,color:#1a1a1a
    classDef llmbox fill:#FDF2E3,stroke:#E69F00,stroke-width:1.5px,color:#1a1a1a
    classDef evbox fill:#E9F5EC,stroke:#009E73,stroke-width:1.5px,color:#1a1a1a
    class D,F,A detbox
    class E llmbox
    class R,C evbox
```

两条红线：**数值只在确定性层产生**；**RAG 只提供文字证据，绝不进入公式**。`tools/` 不 import 任何 LLM 库；`rag/` 不被 `tools/` 引用——二者可独立测试。

## 安装

需要 **Python 3.11**（`mordred` 1.2.0 依赖 `distutils`，在 3.12+ 上不可用）。

```bash
# 1. 建环境（Windows 用 py -3.11 -m venv .venv311）
python3.11 -m venv .venv311
source .venv311/bin/activate      # Windows: .venv311\Scripts\activate

# 2. 装依赖（版本上限是必须的：mordred 不兼容 numpy 2.x）
pip install "numpy==1.26.4" "pandas==2.1.4" "networkx<3" \
    mordred rdkit six requests python-dotenv openai pytest

# 3. 可选：FastAPI 服务 + RAG 证据层
pip install fastapi uvicorn rank_bm25 httpx

# 4. 可选：启用 LLM 解读
cp .env.example .env              # 填入 OpenAI 兼容端点
```

不填 `.env` 也能跑，解读自动走模板；不装第 3 步的依赖，CLI 预测与测试照常工作（API/RAG 是其上层可选能力）。

## 运行示例

以下输出为真实运行结果，未经修饰。

**① 域内化合物（论文手算验证样例 1407B-2-18F）**

```bash
python -m logbb_agent.cli "NC(Cc1ccccc1CF)C(=O)O"
```

```
============================================================
输入：NC(Cc1ccccc1CF)C(=O)O
标准化 SMILES：NC(Cc1ccccc1CF)C(=O)O
预测 logBB：-0.7958
适用域：域内 (所有描述符均在训练取值范围内)
------------------------------------------------------------
预测 logBB = -0.7958，中等脑/血分布。
✓ 适用域内：所有描述符位于训练取值范围内，预测相对可靠。
主要贡献描述符：MDEO-11 贡献 -0.2365；LIT_PEOE_VSA8 贡献 -0.1622；MATS1se 贡献 -0.1559。
============================================================
```

论文中该化合物的 logBB 为 −0.7958，此处逐位复现。

**② 自然语言输入 + PubChem 名称解析**

```bash
python -m logbb_agent.cli "aspirin 能过血脑屏障吗"
```

```
============================================================
输入：aspirin 能过血脑屏障吗
标准化 SMILES：CC(=O)Oc1ccccc1C(=O)O
预测 logBB：0.2456
适用域：域内 (所有描述符均在训练取值范围内)
------------------------------------------------------------
预测 logBB = 0.2456，倾向较高的脑/血分布（较易透过血脑屏障）。
✓ 适用域内：所有描述符位于训练取值范围内，预测相对可靠。
主要贡献描述符：BCUTare-1l 贡献 +0.4506；LIT_PEOE_VSA8 贡献 +0.3594；MATS1se 贡献 -0.1559。
============================================================
```

**③ 域外守门（训练集未覆盖的小分子）**

```bash
python -m logbb_agent.cli "methanol"
```

```
============================================================
输入：methanol
标准化 SMILES：CO
预测 logBB：0.6567
适用域：域外 (BCUTare-1l=2.488 超出训练范围 [1.97, 2.391]；Xp-0dv=1.447 超出训练范围 [2.239, 67.69])
------------------------------------------------------------
预测 logBB = 0.6567，倾向较高的脑/血分布（较易透过血脑屏障）。
⚠ 适用域外：BCUTare-1l=2.488 超出训练范围 [1.97, 2.391]；Xp-0dv=1.447 超出训练范围 [2.239, 67.69]，请谨慎解读该预测。
============================================================
```

注意：域外时仍给出数值（公式照算），但明确标注告警与越界原因，把判断权交回用户——这是与「直接给个数字」的网页工具的本质区别。

**④ 结构化输出（每个描述符的分段与权重，可手算复核）**

```bash
python -m logbb_agent.cli "caffeine" --json
```

```json
{
  "prediction": {
    "logbb": -1.8030820504,
    "intercept": -0.2692300524,
    "contributions": [
      { "descriptor": "LIT_TPSA", "value": 61.82,
        "segment": "57.39 < x <= 63.04499999999999", "weight": -0.3350894604 },
      { "descriptor": "MDEO-11", "value": 0.25,
        "segment": "0.1249999999999999 < x <= 0.4999999999999999", "weight": -0.2364803818 }
    ]
  }
}
```

**⑤ RAG 证据层（三个场景）**

```bash
# 术语问答：只检索概念定义，不走预测
python -m logbb_agent.cli "TPSA 是什么" --term

# 预测 + 文献证据附注（证据不参与数值计算）
python -m logbb_agent.cli "NC(Cc1ccccc1CF)C(=O)O" --rag
```

域外化合物会自动附加「适用域与 Williams 图」的背景片段，解释为什么超分布时可靠性低。检索用 BM25，零 API 消耗；术语问答有确定性守门，无关问题不会被硬塞答案。

**⑥ HTTP 服务（FastAPI）**

```bash
uvicorn logbb_agent.api.app:app --host 127.0.0.1 --port 8000
# 打开 http://127.0.0.1:8000/docs 查看自动生成的 Swagger 文档
```

```bash
curl http://127.0.0.1:8000/health
curl "http://127.0.0.1:8000/term?q=TPSA"
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"molecule":"aspirin 能过血脑屏障吗","use_llm":true,"use_rag":true}'
```

端点：`GET /health`、`GET /descriptors`、`GET /term`、`POST /predict`、`POST /predict/batch`。

**⑦ Web 交互界面（Streamlit）**

```bash
# 装前端依赖
pip install streamlit

# 终端1：起后端（8501 界面通过 HTTP 调它，不直接 import 公式引擎）
uvicorn logbb_agent.api.app:app --host 127.0.0.1 --port 8000

# 终端2：起界面
streamlit run web/app.py --server.port 8501
# 浏览器打开 http://127.0.0.1:8501
```

Windows 可用一键脚本：`bash web/start.sh`（同时拉起两个服务）。

界面三个 Tab：

| Tab | 能力 |
|---|---|
| 单分子预测 | 输入化合物/SMILES → logBB 大字 + 域内/域外徽章 + 逐描述符贡献条 + 解读 + 手算复核表 + 可展开的文献证据；内置 6 步执行链路 |
| 批量预测 | 上传 CSV（含 `molecule` 列）→ 批量结果表 → 下载 CSV |
| 术语问答（RAG） | 输入「TPSA 是什么」等 → 检索 `data/corpus/` 返回定义与来源，零 API 消耗 |

前端只通过 HTTP 调 FastAPI，不 import `formula.py`——前后端边界清晰，换界面不动数值链路。

## 项目结构

```
logbb-agent/
├── artifacts/formula_params.json      # 109 个分段权重 + 截距（SI 表3 提取）
├── data/
│   ├── golden_cases.csv               # 86 个测试集化合物（SI 表9/10/11）
│   ├── hand_calculation_example.json  # 手算验证样例（SI 表12）
│   └── corpus/                        # RAG 语料：四类真实语料，共 47 条
│       ├── bbb_concepts.json          # 10 条基础概念（C01–C10）
│       ├── methodology.json           # M 方法学：9 条（特征选择/建模/验证）
│       ├── literature.json            # R 文献背景：15 条（均带 DOI）
│       ├── drug_cases.json            # D 药物案例：6 条（PET 示踪剂实测 logBB）
│       └── results_limits.json        # L 结果局限：7 条（性能/适用域/局限）
├── scripts/
│   ├── extract_params.py              # 从 SI docx 重新生成参数
│   ├── verify_faithfulness.py         # LLM 解读的数字忠实度校验（零幻觉量化）
│   ├── ab_baseline.py                 # 对照实验：裸 LLM 直答 logBB 的误差
│   └── reconcile_golden.py            # 86 样本只读对账（R² 复现 + 残差分布）
├── logbb_agent/
│   ├── config.py                      # 路径与 LLM 配置
│   ├── tools/                         # 确定性层（不 import 任何 LLM 库）
│   │   ├── formula.py                 # ★ 闭式公式引擎，纯 Python 零依赖
│   │   ├── descriptors.py             # SMILES → 10 个描述符（RDKit + Mordred）
│   │   ├── smiles.py                  # 名称 ↔ SMILES（PubChem + RDKit）
│   │   ├── applicability.py           # 适用域判定（leverage / 启发式）
│   │   └── confidence.py              # ★ 可信度层：残差区间 + 边界敏感性（不改点估计）
│   ├── agent/
│   │   ├── parser.py                  # 输入解析（确定性）
│   │   ├── orchestrator.py            # 工具串联
│   │   └── explainer.py               # ★ 唯一调用 LLM 的模块
│   ├── rag/                           # 证据层（旁路，不碰数值）
│   │   ├── ingest.py                  # 语料加载（data/corpus/*.json）
│   │   ├── retriever.py              # BM25 检索（零 API 消耗）
│   │   └── enrich.py                 # 三场景封装 + 术语守门
│   ├── api/app.py                     # FastAPI：/health /predict /term /batch
│   └── cli.py                         # 命令行入口
├── web/
│   ├── app.py                         # Streamlit 界面（通过 HTTP 调 API）
│   ├── start.sh                       # 一键启动 API + 界面
│   └── .streamlit/config.toml         # 色盲友好主题
└── tests/
    ├── test_formula.py                # 公式数值验证（不依赖 rdkit）
    ├── test_pipeline.py               # 端到端：SMILES → 描述符 → logBB
    ├── test_api.py                    # HTTP 端点契约（不依赖真实 LLM）
    ├── test_rag.py                    # 检索有效性 + 数值不变红线
    └── test_confidence.py             # 区间 / None 假阳性 / 边界敏感性（9 tests）
```

## 验证结果

```bash
python -m pytest tests/ -q -s
```

| 验证项 | 结果 |
|---|---|
| 手算样例（SI 表12，从 SMILES 出发） | 10 个描述符误差 ≤ 4.2e-07，logBB = **−0.795757**（论文 −0.7958） |
| 86 个测试集化合物 | 4 位小数完全一致 **80/86**，中位误差 **0.000025**，MAE 0.0188 |
| 边界与缺失值 | 区间端点归属、NaN 走 missing 权重，均通过 |
| FastAPI 端点 | /health、/descriptors、/predict、/term、/batch 全通过；HTTP 返回的 logBB 与公式引擎一致 |
| RAG 红线 | 加证据前后 logBB 逐位相同；术语守门拦住无关问题 |
| RAG 语料 | 四类真实语料共 47 条（M9/R15/D6/L7 + 基础 10）；术语问答命中 TPSA、互信息、VIF、适用域、药物案例等 |
| 86 样本 R² 复现 | R²=**0.4966**（论文 0.4861，差 0.0104），地基成立 |
| 预测区间 | 域内 80% / 域外 90% 经验分位数区间，域外更宽 |
| None 假阳性修复 | 描述符缺失不再误判为域内（原 `applicability.py` 的 `continue` 漏洞） |
| 边界敏感性 | 相对距离 <5% 标记，`<0.5%` 标为 critical |
| pytest | **25 passed** |

**关于 6 个偏差样本（诚实说明）**：Supporting Information 表10/11 的描述符值只显示 4–6 位小数，而分箱边界是全精度（如 `18.88348407499998` 显示为 `18.8835`，`2.192993267` 显示为 `2.19299`）。极少数真实值卡在边界 1e-5 量级邻域内，用截断值查表会落错区间——这是**数据源显示精度限制，不是引擎错误**。扫描过 eps ∈ [0, 1e-4]，最优 5e-5 也只复现 81/86，说明这是输入精度上限，无法靠代码完全消除。引擎维持 1e-4 容差，并把这些情况交给边界敏感性模块显式告警，而不是伪装成精确输出。

## 可信度输出（阶段 0）

点估计之外，每次预测现在返回「数值 + 区间 + 可信度信号」：

```json
{
  "logbb": -0.7958,
  "interval": [-1.8905, 0.5051],
  "coverage": 0.8,
  "verdict": "需谨慎：域内但有描述符紧贴切分点，建议结合区间判断",
  "boundary_flags": [
    {"descriptor": "MDEO-11", "rel_distance": 0.0, "severity": "critical"}
  ],
  "n_missing": 0
}
```

- **区间来源**：86 个测试样本的实测残差（`logBB_exp − logBB_calc_paper`），经验分位数，非参数。R²=0.4861、MAE=0.8272 —— 这是低精度模型，区间因此很宽（80% 区间跨度约 2.4 logBB 单位），**如实呈现而非伪装高精度**。
- **域内 vs 域外**：域内给 80% 区间，域外给 90% 区间（更宽）。
- **边界敏感性**：每个描述符到最近分段边界的相对距离，<5% 标记，<0.5% 标 critical。分段模型在切分点处权重跳变，这是真实风险，不是理论担忧——对账中 6 个偏差样本全部落在此类。
- **完整性**：任一描述符算不出（None）即判域外，不再用 `continue` 跳过。

复现对账：`python scripts/reconcile_golden.py`（只读，不改任何模块）。

## 对照实验：LLM 直答 vs LLM+工具

「数值零幻觉」不能只靠架构声明，需要量化。两个脚本给出直接对照：

**B 组 · Agent（LLM 只解读已算好的结果）**

```bash
python scripts/verify_faithfulness.py
```

| 指标 | 结果 |
|---|---|
| 测试化合物 | 5 个（4 域内 + 1 域外） |
| LLM 输出中的数字总数 | 28 |
| **无法由公式结果溯源的数字** | **0** |
| 域外样本是否主动告警 | 是（"判定为域外，可靠性有限，请谨慎参考"） |

**A 组 · 裸 LLM（直接问它 logBB 是多少，不给任何计算结果）**

```bash
python scripts/ab_baseline.py
```

| 化合物 | 公式值 | 裸 LLM 直答 | 误差 |
|---|---|---|---|
| aspirin | 0.2456 | −0.7000 | 0.9456 |
| caffeine | −1.8031 | −0.1000 | 1.7031 |
| glucose | −0.0345 | −0.5000 | 0.4655 |
| methanol | 0.6567 | 0.0000 | 0.6567 |
| ibuprofen | −0.2950 | −0.5000 | 0.2050 |

裸 LLM **5/5 都给出了"看起来合理"的数字，平均绝对误差 0.7952，仅 1/5 落在 0.3 以内**——这正是 LLM 数值幻觉的直接证据，也是本项目把数值计算完全交给确定性代码的理由。

## 数据来源

公式参数与验证样例提取自论文 Supporting Information（表3、表9–12）。原始数据 PETBD 为公开数据集，遵循其使用条款；本项目不分发原始数据，仓库仅含参数文件与 86 个验证用例。

RAG 语料（`data/corpus/`）按**四类真实语料**组织，共 47 条：M 方法学 9 条、R 文献背景 15 条、D 药物案例 6 条、L 结果局限 7 条，另有 10 条基础概念。R 类每条均带可核 DOI（取自论文参考文献表）；D 类只用 `golden_cases.csv` 中的**实测** `logBB_exp`，并在正文明确标注实测与计算的区别，绝不把预测值写成实测值；L 类数值与论文 Table 3 及阶段 0 区间一致。M/L 类中源自本项目论文/SI 的条目，`source` 显式标注"数据未发表，暂无 DOI"，不伪造 DOI。

> 语料准入遵循五条一票否决 + 五维打分（详见各条目 `tags` 与 `source` 规范）：可追溯来源、不与结果冲突、不把预测当实测、不整段照抄、与本项目 logBB 及 10 个描述符相关。

## 路线图

- [x] MVP：确定性公式引擎 + 描述符计算 + 适用域 + CLI
- [x] LLM 解读实测（OpenAI 兼容端点；数字忠实度 28/28 可溯源）
- [x] 对照实验：裸 LLM vs LLM+工具（A/B 基线已跑，见上节）
- [x] FastAPI 服务（/health /descriptors /predict /term /batch + Swagger 文档）
- [x] RAG 证据层（BM25 术语解释、文献支撑、域外归因；零 API 消耗）
- [x] RAG 知识库补全：四类真实语料 47 条（M 方法学 / R 文献背景 / D 药物案例 / L 结果局限）
- [x] Web 前端（Streamlit 三 Tab：单分子 / 批量 / 术语问答）
- [x] 可信度体系阶段 0：残差区间 + None 假阳性修复 + 边界敏感性标注（25 tests）
- [ ] 阶段 1：精确 leverage（需要 `artifacts/train_descriptors.npy`，仓库未分发训练集矩阵）
- [ ] 扩大对照实验样本量（86 个 test 化合物全量），用于方法学论文
