"""模型工厂:langchain-openai 兼容模式接入阿里云百炼。

qwen3-max 对话模型与 text-embedding-v4 嵌入模型均通过 DashScope 的
OpenAI 兼容端点(compatible-mode/v1)调用,彻底替代已停维护的
langchain-community(DashScopeEmbeddings / ChatTongyi)。

重试策略:
- 模型调用:openai SDK 内置 max_retries(429/5xx/连接错误指数退避),无需再包装
- 向量库写入:tenacity 装饰器 retry_vector_db,仅针对瞬时 IO/网络故障
"""
from functools import lru_cache

import httpx
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.config import get_settings


@lru_cache
def get_chat_model() -> ChatOpenAI:
    """qwen3-max 对话模型单例。"""
    s = get_settings()
    return ChatOpenAI(
        model=s.chat_model_name,
        api_key=s.dashscope_api_key.get_secret_value(),
        base_url=s.dashscope_base_url,
        temperature=s.llm_temperature,
        streaming=True,
        max_retries=s.llm_max_retries,
        timeout=s.llm_timeout,
    )


@lru_cache
def get_embeddings() -> OpenAIEmbeddings:
    """text-embedding-v4 嵌入模型单例(与旧版同一模型,向量维度一致)。

    注意:DashScope 兼容端点不支持 OpenAI 新的 token 化/ base64 输入格式,
    必须关掉 check_embedding_ctx_length 并指定 encoding_format="float",
    否则会报 "contents is neither str nor list of str"。
    """
    s = get_settings()
    return OpenAIEmbeddings(
        model=s.embedding_model_name,
        api_key=s.dashscope_api_key.get_secret_value(),
        base_url=s.dashscope_base_url,
        chunk_size=s.embedding_chunk_size,
        max_retries=s.llm_max_retries,
        check_embedding_ctx_length=False,
        encoding_format="float",
    )


def retry_vector_db(fn):
    """向量库写入重试:3 次指数退避(1s→10s),仅捕获瞬时传输故障。"""
    return retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type(
            (httpx.TransportError, ConnectionError, TimeoutError)
        ),
        reraise=True,
    )(fn)
