"""FastAPI 请求/响应模型(字段说明均为中文,直接显示在 /docs 文档里)。"""
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """问答请求。"""

    question: str = Field(
        min_length=1, max_length=4000, description="用户提问内容", examples=["如何保养衣物?"]
    )
    session_id: str = Field(
        default="default",
        pattern=r"^[\w\-.]{1,64}$",
        description="会话ID(同一ID共享多轮对话历史)",
        examples=["user_001"],
    )


class ChatResponse(BaseModel):
    """问答响应。"""

    answer: str = Field(description="模型生成的回答")
    session_id: str = Field(description="会话ID(与请求一致)")
    sources: list[str] = Field(
        default_factory=list,
        description="本次回答引用的知识库文档名(检索来源)",
        examples=[["洗涤养护.txt", "颜色推荐.txt"]],
    )


class DocumentUploadResponse(BaseModel):
    """文档入库响应。"""

    filename: str = Field(description="文档文件名")
    sha256: str = Field(description="文档内容的 SHA-256 指纹(用于去重)")
    status: Literal["created", "duplicate"] = Field(
        description="入库结果:created=新入库,duplicate=内容已存在被跳过"
    )
    chunk_count: int = Field(description="切分后的文档块数量")
    message: str = Field(description="中文提示信息")


class HistoryMessage(BaseModel):
    """历史消息。"""

    role: str = Field(
        description="消息角色:user=用户,assistant=助手,system=系统"
    )
    content: str = Field(description="消息内容")


class HistoryResponse(BaseModel):
    """会话历史响应。"""

    session_id: str = Field(description="会话ID")
    messages: list[HistoryMessage] = Field(description="按时间顺序排列的消息列表")


class SessionListResponse(BaseModel):
    """会话列表响应。"""

    session_ids: list[str] = Field(description="会话ID列表,最近活跃的在前")


class DeleteResponse(BaseModel):
    """删除结果。"""

    status: Literal["deleted"] = Field(description="固定为 deleted")
    session_id: str = Field(description="已清空的会话ID")


class HealthResponse(BaseModel):
    """健康检查响应。"""

    status: Literal["ok"] = Field(description="固定为 ok")
    version: str = Field(description="应用版本号")
    chroma_documents: int | None = Field(
        default=None, description="向量库当前文档块数"
    )


class DocumentInfo(BaseModel):
    """文档清单条目。"""

    filename: str = Field(description="文件名")
    sha256: str = Field(description="SHA-256 指纹")
    chunk_count: int = Field(description="分块数量")
    created_at: datetime = Field(description="入库时间")


class DocumentListResponse(BaseModel):
    """文档清单响应。"""

    total: int = Field(description="文档总数")
    documents: list[DocumentInfo] = Field(description="文档列表,最新入库在前")


class DocumentDeleteResponse(BaseModel):
    """文档删除响应。"""

    status: Literal["deleted", "not_found"] = Field(description="deleted 或 not_found")
    sha256: str = Field(description="请求删除的 SHA-256 指纹")


class IngestResult(BaseModel):
    """知识库服务内部入库结果(映射到 DocumentUploadResponse)。"""

    status: Literal["created", "duplicate"] = Field(description="created 或 duplicate")
    sha256: str = Field(description="文档 SHA-256 指纹")
    chunk_count: int = Field(description="文档块数量")
    message: str = Field(description="中文提示信息")
