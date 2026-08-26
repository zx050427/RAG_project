"""FastAPI 请求/响应模型。"""
from typing import Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000, description="用户提问")
    session_id: str = Field(
        default="default",
        pattern=r"^[\w\-.]{1,64}$",
        description="会话ID",
    )


class ChatResponse(BaseModel):
    answer: str
    session_id: str


class DocumentUploadResponse(BaseModel):
    filename: str
    sha256: str
    status: Literal["created", "duplicate"]  # created=新入库 duplicate=重复跳过
    chunk_count: int
    message: str  # 中文提示:"内容已成功载入向量库" / "内容已存在知识库"


class HistoryMessage(BaseModel):
    role: str  # human / ai / system / tool
    content: str


class HistoryResponse(BaseModel):
    session_id: str
    messages: list[HistoryMessage]


class SessionListResponse(BaseModel):
    session_ids: list[str]


class DeleteResponse(BaseModel):
    status: Literal["deleted"]
    session_id: str


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str
    chroma_documents: int | None = None  # 向量库当前文档块数


class IngestResult(BaseModel):
    """knowledge 层内部结果(映射到 DocumentUploadResponse)。"""

    status: Literal["created", "duplicate"]
    sha256: str
    chunk_count: int
    message: str
