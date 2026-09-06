"""集中配置管理:pydantic-settings 读取 .env,所有模块从这里取配置。

字段名即环境变量名(大小写不敏感),见 .env.example。
路径全部锚定项目根目录(BASE_DIR),不再依赖运行时的 cwd。
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# 锚定项目根目录(本文件位于 app/config.py,上两级即 RAG_project/)
BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """应用配置。默认值即生产可用值,敏感项从 .env / 环境变量读取。"""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---- 模型接入(阿里云百炼 DashScope OpenAI 兼容模式)----
    dashscope_api_key: SecretStr = Field(default="", description="百炼 API Key")
    dashscope_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    chat_api_key: SecretStr = Field(
        default="", description="对话模型 API Key(DeepSeek)"
    )
    chat_base_url: str = "https://api.deepseek.com"
    chat_model_name: str = "deepseek-v4-flash"
    embedding_model_name: str = "text-embedding-v4"
    embedding_chunk_size: int = 10  # DashScope 嵌入接口单次批量上限,控制限流
    llm_temperature: float = 0.7
    llm_timeout: float = 60.0  # 单次模型请求超时(秒)
    llm_max_retries: int = 3

    # ---- 文档切分 ----
    chunk_size: int = 1000
    chunk_overlap: int = 100
    separators: list[str] = ["\n\n", "\n", ".", "!", "?", "。", "!", "?", " ", ""]
    max_split_chars: int = 1000  # 短于该长度的文本不切分
    parent_chunk_size: int = 3000  # 父块:检索命中后回填给 LLM 的完整上下文
    parent_chunk_overlap: int = 200
    child_chunk_size: int = 500  # 子块:实际向量化与混合检索的索引粒度
    child_chunk_overlap: int = 50

    # ---- 检索 ----
    similarity_top_k: int = 3  # 检索返回的文档数量
    hybrid_search_enabled: bool = True  # True=向量+BM25 混合检索
    bm25_top_k: int = 3  # BM25 关键词检索取前 N 条参与融合
    rrf_vector_weight: float = 0.6  # RRF 融合时语义路径权重
    rrf_bm25_weight: float = 0.4  # RRF 融合时关键词路径权重

    # ---- 查询改写(统一使用 deepseek-v4-flash)----
    query_rewrite_enabled: bool = True
    query_rewrite_timeout: float = 15.0  # 改写模型单次请求超时(秒)
    query_rewrite_failure_threshold: int = 3  # 连续失败 N 次后熔断
    query_rewrite_cooldown: float = 30.0  # 熔断冷却时间(秒)

    # ---- 检索质检与兜底 ----
    quality_check_enabled: bool = True
    quality_check_timeout: float = 15.0  # 质检模型单次请求超时(秒)
    quality_max_retries: int = 2  # 资料不足时最多重写-重检索次数
    fallback_answer: str = (
        "抱歉，我暂时没有找到足够的相关资料，无法可靠回答这个问题。"
    )

    # ---- 工具调用 ----
    tool_loop_max_iterations: int = 3  # 决策-执行-再决策循环上限
    tool_timeout: float = 5.0  # 外部工具单次调用超时(秒)
    tool_max_chars: int = 3000  # 工具返回结果截断长度
    tool_fallback_answer: str = (
        "抱歉，我暂时无法完成外部工具调用，请稍后再试。"
    )
    web_search_url: str = ""  # 外部搜索接口,留空时工具优雅降级
    business_api_url: str = ""  # 业务 API 根地址,留空时工具优雅降级
    tavily_api_key: SecretStr = Field(default="", description="Tavily API Key")
    tavily_search_url: str = "https://api.tavily.com/search"
    tavily_search_depth: str = "basic"
    tavily_max_results: int = 5

    # ---- 存储路径(全部落在项目根下,与 cwd 无关)----
    data_dir: Path = BASE_DIR / "data"
    chroma_persist_dir: Path = BASE_DIR / "data" / "chroma_db"
    chroma_collection_name: str = "rag"
    chroma_hnsw_space: str = "cosine"  # Chroma 距离空间
    chroma_hnsw_m: int = 16  # HNSW 图连接密度,越大召回越好但内存越高
    chroma_hnsw_construction_ef: int = 200  # 建索引时的候选队列长度
    chroma_hnsw_search_ef: int = 100  # 查询时的候选队列长度
    sqlite_path: Path = BASE_DIR / "data" / "chat_history.db"
    log_dir: Path = BASE_DIR / "logs"
    log_level: str = "INFO"

    # ---- API 安全(可选)----
    api_key: str = ""  # 非空时启用 X-API-Key 校验
    max_upload_bytes: int = 10 * 1024 * 1024

    # ---- 前端调用后端的基础地址 ----
    api_base_url: str = "http://127.0.0.1:8000"


@lru_cache
def get_settings() -> Settings:
    """进程级单例配置。测试中需要覆盖时调用 get_settings.cache_clear()。"""
    return Settings()
