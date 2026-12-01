# logBB Agent

自然语言驱动的血脑屏障渗透性（logBB）预测工具。核心是**可解释闭式公式**——
所有数值由确定性 Python 函数产生，LLM 只负责解析输入和生成解读，不参与任何计算。

## 项目结构

```
logbb-agent/
├── artifacts/formula_params.json     # 109 个分段权重 + 截距（从 Supporting Information 表3提取）
├── data/
│   ├── golden_cases.csv              # 86 个测试集化合物（SI 表9/10/11）
│   └── hand_calculation_example.json # 手算验证样例（SI 表12）
├── scripts/extract_params.py         # 从 SI docx 重新生成参数的脚本
├── logbb_agent/
│   ├── config.py                     # 路径与 LLM 配置
│   ├── tools/
│   │   ├── formula.py                # ★ 核心：闭式公式引擎（纯 Python，零依赖）
│   │   ├── descriptors.py            # SMILES -> 10 个描述符（RDKit + Mordred）
│   │   ├── smiles.py                 # 名称<->SMILES（PubChem + RDKit）
│   │   └── applicability.py          # 适用域判定（leverage / 启发式）
│   ├── agent/
│   │   ├── parser.py                 # 输入解析（确定性）
│   │   ├── orchestrator.py           # 工具串联
│   │   └── explainer.py              # ★ 唯一调用 LLM 的模块
│   └── cli.py                        # 命令行入口
└── tests/test_formula.py             # 数值逐位验证
```

## 设计原则

1. **数值零幻觉**：预测值 100% 来自 `formula.py` 查表计算；LLM 只接收算好的结构化结果
2. **可解释**：输出每个描述符的分段、权重、贡献，可手算复核
3. **适用域守门**：域外化合物明确告警，不强行下结论
4. **LLM 可降级**：LLM 不可用时自动用模板解读，核心预测链路不受影响

## 安装

mordred 1.2.0 依赖 numpy 1.x 和 distutils，**不兼容 Python 3.12+**，
所以统一用 Python 3.11 作为运行环境：

```bash
F:/python3.11/python.exe -m venv .venv311
.venv311/Scripts/pip install "numpy==1.26.4" "pandas==2.1.4" "networkx<3" \
    mordred rdkit six requests python-dotenv openai pytest
```

复制 `.env.example` 为 `.env`，填入你的 OpenAI 兼容中转站配置。

## 使用

```bash
# 命令行预测（模板解读，不消耗 API）
.venv311/Scripts/python -m logbb_agent.cli "NC(Cc1ccccc1CF)C(=O)O"

# 启用 LLM 解读
.venv311/Scripts/python -m logbb_agent.cli "aspirin 能过血脑屏障吗" --llm

# JSON 输出
.venv311/Scripts/python -m logbb_agent.cli "caffeine" --json

# 验证公式引擎（不依赖 rdkit/mordred）
.venv311/Scripts/python tests/test_formula.py

# 端到端验证（SMILES -> 描述符 -> logBB，复现论文 -0.7958）
.venv311/Scripts/python tests/test_pipeline.py
```

## 数值验证说明

公式引擎做了三重验证（见 `tests/test_formula.py`）：

- **手算样例**：SI 表12 的 1407B-2-18F，全精度权重求和 = −0.795757，论文 −0.7958，逐位一致
- **86 个测试集化合物**：SI 表9/10/11 的 logBB_calc 复现，中位误差 0.000025，80/86 在 0.01 内
- **边界与缺失值**：区间端点归属、NaN 走 missing 权重

注意：SI 表10/11 的描述符值只显示 4-5 位小数，而分箱边界是全精度
（如 `18.88348407499998` 显示为 `18.8835`）。少数真实值卡在边界 1e-4 邻域内
的样本用截断值查表会落错区间，这是**数据源显示精度限制**，不是引擎错误。
引擎用 1e-4 边界容差补偿这一截断。

## 数据来源

公式参数、验证样例均提取自 Supporting Information_18.docx（表3、表9-12）。
原始数据 PETBD 为公开数据集，遵循其使用条款；本项目不分发原始数据。
