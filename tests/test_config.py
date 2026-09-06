"""配置模块测试。"""
from app.config import Settings


def test_defaults():
    s = Settings(_env_file=None)
    assert s.chunk_size == 1000
    assert s.chunk_overlap == 100
    assert s.parent_chunk_size == 3000
    assert s.parent_chunk_overlap == 200
    assert s.child_chunk_size == 500
    assert s.child_chunk_overlap == 50
    assert s.similarity_top_k == 3
    assert s.hybrid_search_enabled is True
    assert s.bm25_top_k == 3
    assert s.rrf_vector_weight == 0.6
    assert s.rrf_bm25_weight == 0.4
    assert s.query_rewrite_enabled is True
    assert s.query_rewrite_timeout == 15.0
    assert s.query_rewrite_failure_threshold == 3
    assert s.query_rewrite_cooldown == 30.0
    assert s.quality_check_enabled is True
    assert s.quality_check_timeout == 15.0
    assert s.quality_max_retries == 2
    assert "无法可靠回答" in s.fallback_answer
    assert s.tool_loop_max_iterations == 3
    assert s.tool_timeout == 5.0
    assert s.tool_max_chars == 3000
    assert "外部工具调用" in s.tool_fallback_answer
    assert s.web_search_url == ""
    assert s.business_api_url == ""
    assert s.tavily_search_url == "https://api.tavily.com/search"
    assert s.tavily_search_depth == "basic"
    assert s.tavily_max_results == 5
    assert s.chat_model_name == "deepseek-v4-flash"
    assert s.embedding_model_name == "text-embedding-v4"
    assert s.dashscope_base_url == "https://dashscope.aliyuncs.com/compatible-mode/v1"
    assert s.api_key == ""  # 默认关闭 API-Key 校验
    assert s.chroma_hnsw_space == "cosine"
    assert s.chroma_hnsw_m == 16
    assert s.chroma_hnsw_construction_ef == 200
    assert s.chroma_hnsw_search_ef == 100


def test_env_override(monkeypatch):
    monkeypatch.setenv("CHAT_MODEL_NAME", "qwen-plus")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-test-123")
    s = Settings(_env_file=None)
    assert s.chat_model_name == "qwen-plus"
    assert s.dashscope_api_key.get_secret_value() == "sk-test-123"
