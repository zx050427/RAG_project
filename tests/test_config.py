"""配置模块测试。"""
from app.config import Settings


def test_defaults():
    s = Settings(_env_file=None)
    assert s.chunk_size == 1000
    assert s.chunk_overlap == 100
    assert s.similarity_top_k == 3
    assert s.hybrid_search_enabled is True
    assert s.bm25_top_k == 3
    assert s.chat_model_name == "deepseek-v4-flash"
    assert s.embedding_model_name == "text-embedding-v4"
    assert s.dashscope_base_url == "https://dashscope.aliyuncs.com/compatible-mode/v1"
    assert s.api_key == ""  # 默认关闭 API-Key 校验


def test_env_override(monkeypatch):
    monkeypatch.setenv("CHAT_MODEL_NAME", "qwen-plus")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-test-123")
    s = Settings(_env_file=None)
    assert s.chat_model_name == "qwen-plus"
    assert s.dashscope_api_key.get_secret_value() == "sk-test-123"
