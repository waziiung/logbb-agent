"""FastAPI 端点测试：不依赖真实 LLM / 网络，只验证接口契约与数值一致性。"""
import pytest

pytest.importorskip("fastapi", reason="FastAPI 属于 [api] 可选依赖")
from fastapi.testclient import TestClient  # noqa: E402

from logbb_agent.api.app import app  # noqa: E402

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "ok"
    assert "version" in d and "llm_model" in d


def test_descriptors():
    r = client.get("/descriptors")
    assert r.status_code == 200
    d = r.json()
    assert len(d) == 10
    assert d[0]["name"] == "LIT_TPSA"
    assert d[0]["order"] == 1


def test_predict_smiles_matches_formula():
    """核心：HTTP 端点返回的 logBB 必须与 CLI/公式引擎一致（−0.7958）。"""
    r = client.post("/predict", json={"molecule": "NC(Cc1ccccc1CF)C(=O)O"})
    assert r.status_code == 200
    d = r.json()
    assert abs(d["logbb"] - (-0.795757)) < 5e-4
    assert d["in_domain"] is True
    assert len(d["descriptors"]) == 10
    assert d["evidence"] is None  # 未开 RAG


def test_predict_invalid_molecule():
    r = client.post("/predict", json={"molecule": "NOT_A_VALID_MOLECULE_XYZ"})
    assert r.status_code in (422, 500)


def test_predict_batch_limit():
    r = client.post("/predict/batch", json=[{"molecule": "caffeine"}] * 51)
    assert r.status_code == 400
