"""全局配置：路径与开关。"""
import os
from pathlib import Path

from dotenv import load_dotenv

# 必须在读取任何环境变量之前加载 .env。
# 用显式路径，保证从任意工作目录运行（CLI / pytest / 脚本）都能找到项目根目录的 .env。
ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

ARTIFACTS = ROOT / "artifacts"
DATA = ROOT / "data"
PARAMS_PATH = ARTIFACTS / "formula_params.json"
GOLDEN_CASES_PATH = DATA / "golden_cases.csv"

# LLM 配置（从环境变量读，.env 由 dotenv 注入）
LLM_BASE_URL = os.getenv("OPENAI_BASE_URL", "")
LLM_API_KEY = os.getenv("OPENAI_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
ENABLE_LLM = os.getenv("ENABLE_LLM", "true").lower() in ("1", "true", "yes")

# 论文最终入选的 10 个描述符（顺序与公式权重表一致）
DESCRIPTOR_ORDER = [
    "LIT_TPSA", "MDEO-11", "LIT_SMR_VSA1", "BCUTare-1l", "LIT_PEOE_VSA8",
    "MATS1se", "LIT_SMR_VSA5", "LIT_HalogenCount", "Xp-0dv",
    "LIT_NumAliphaticCarbocycles",
]
