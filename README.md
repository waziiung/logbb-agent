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

    subgraph det ["确定性层 — 零 LLM、零网络调用"]
        D
        F
        A
    end

    subgraph llm ["LLM 层 — 只组织语言，不产生数字"]
        E
    end

    classDef detbox fill:#E8F2FA,stroke:#0072B2,stroke-width:1.5px,color:#1a1a1a
    classDef llmbox fill:#FDF2E3,stroke:#E69F00,stroke-width:1.5px,color:#1a1a1a
    class D,F,A detbox
    class E llmbox
```

红线：**数值只在确定性层产生**。`tools/` 下所有模块不 import 任何 LLM 库，可脱离 API 独立测试。

## 安装

需要 **Python 3.11**（`mordred` 1.2.0 依赖 `distutils`，在 3.12+ 上不可用）。

```bash
# 1. 建环境（Windows 用 py -3.11 -m venv .venv311）
python3.11 -m venv .venv311
source .venv311/bin/activate      # Windows: .venv311\Scripts\activate

# 2. 装依赖（版本上限是必须的：mordred 不兼容 numpy 2.x）
pip install "numpy==1.26.4" "pandas==2.1.4" "networkx<3" \
    mordred rdkit six requests python-dotenv openai pytest

# 3. 可选：启用 LLM 解读
cp .env.example .env              # 填入 OpenAI 兼容端点
```

不填 `.env` 也能跑，解读自动走模板。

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

## 项目结构

```
logbb-agent/
├── artifacts/formula_params.json      # 109 个分段权重 + 截距（SI 表3 提取）
├── data/
│   ├── golden_cases.csv               # 86 个测试集化合物（SI 表9/10/11）
│   └── hand_calculation_example.json  # 手算验证样例（SI 表12）
├── scripts/extract_params.py          # 从 SI docx 重新生成参数
├── logbb_agent/
│   ├── config.py                      # 路径与 LLM 配置
│   ├── tools/                         # 确定性层（不 import 任何 LLM 库）
│   │   ├── formula.py                 # ★ 闭式公式引擎，纯 Python 零依赖
│   │   ├── descriptors.py             # SMILES → 10 个描述符（RDKit + Mordred）
│   │   ├── smiles.py                  # 名称 ↔ SMILES（PubChem + RDKit）
│   │   └── applicability.py           # 适用域判定（leverage / 启发式）
│   ├── agent/
│   │   ├── parser.py                  # 输入解析（确定性）
│   │   ├── orchestrator.py            # 工具串联
│   │   └── explainer.py               # ★ 唯一调用 LLM 的模块
│   └── cli.py                         # 命令行入口
└── tests/
    ├── test_formula.py                # 公式数值验证（不依赖 rdkit）
    └── test_pipeline.py               # 端到端：SMILES → 描述符 → logBB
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
| pytest | **5 passed** |

**关于 6 个偏差样本（诚实说明）**：Supporting Information 表10/11 的描述符值只显示 4–5 位小数，而分箱边界是全精度（如 `18.88348407499998` 显示为 `18.8835`）。极少数真实值恰好卡在边界 1e-4 邻域内，用截断值查表会落错区间——这是**数据源显示精度限制，不是引擎错误**。引擎用 1e-4 边界容差补偿，最大偏差 0.427。

## 数据来源

公式参数与验证样例提取自论文 Supporting Information（表3、表9–12）。原始数据 PETBD 为公开数据集，遵循其使用条款；本项目不分发原始数据，仓库仅含参数文件与 86 个验证用例。

## 路线图

- [x] MVP：确定性公式引擎 + 描述符计算 + 适用域 + CLI
- [ ] LLM 解读实测（接入 OpenAI 兼容端点）
- [ ] FastAPI 服务 + Web 前端
- [ ] RAG 证据层（术语解释、文献支撑、域外原因检索）
- [ ] 对照实验：裸 LLM vs LLM+工具（用于方法学论文）
