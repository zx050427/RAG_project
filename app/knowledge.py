"""知识库入库:多格式文档解析 + SHA-256 去重 + 切分 + 向量化。

格式扩展:在 LOADERS 注册表加一行"扩展名 → 解析函数"即可。
去重:字节级 SHA-256 存 document_hashes 表(替代旧版 md5.text 文件)。
"""
import hashlib
import io
from datetime import datetime
from pathlib import Path
from typing import Callable, Protocol

from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.db import DocumentHash
from app.monitoring import MonitoringService
from app.schemas import DocumentInfo, IngestResult

SUPPORTED_EXTENSIONS = ("txt", "md", "markdown", "pdf", "docx")


class UnsupportedFileTypeError(ValueError):
    """不支持的扩展名(HTTP 400 映射)。"""


class RefreshableRetriever(Protocol):
    """可刷新索引的检索器协议(混合检索器实现 refresh)。"""

    def refresh(self) -> None:
        ...


def _load_plain_text(content: bytes) -> str:
    return content.decode("utf-8")  # TXT/MD 共用;GBK 文件会报错,提示另存为 UTF-8


def _load_pdf(content: bytes) -> str:
    from pypdf import PdfReader  # 延迟导入,减少启动开销

    reader = PdfReader(io.BytesIO(content))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _load_docx(content: bytes) -> str:
    from docx import Document  # python-docx

    doc = Document(io.BytesIO(content))
    return "\n".join(p.text for p in doc.paragraphs)


LOADERS: dict[str, Callable[[bytes], str]] = {
    "txt": _load_plain_text,
    "md": _load_plain_text,
    "markdown": _load_plain_text,
    "pdf": _load_pdf,
    "docx": _load_docx,
}


def extract_text(filename: str, content: bytes) -> str:
    """按扩展名分发解析器,统一返回文本。"""
    ext = Path(filename).suffix.lower().lstrip(".")
    if ext not in LOADERS:
        raise UnsupportedFileTypeError(
            f"不支持的文件类型: {ext}(支持: {', '.join(SUPPORTED_EXTENSIONS)})"
        )
    return LOADERS[ext](content)


def sha256_of(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def build_splitter(
    chunk_size: int, chunk_overlap: int, separators: list[str]
) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators,
        length_function=len,
    )


class KnowledgeService:
    """知识库入库服务:SHA-256 去重 → 解析 → 切分 → 嵌入 → Chroma → 记录哈希。"""

    def __init__(
        self,
        vector_store: Chroma,
        splitter: RecursiveCharacterTextSplitter,
        session_factory: sessionmaker[Session],
        max_split_chars: int,
        operator: str = "客户",
        monitoring: MonitoringService | None = None,
        retriever: RefreshableRetriever | None = None,
    ) -> None:
        self.vector_store = vector_store
        self.splitter = splitter
        self.session_factory = session_factory
        self.max_split_chars = max_split_chars
        self.operator = operator
        self.monitoring = monitoring
        self.retriever = retriever

    def is_duplicate(self, digest: str) -> bool:
        with self.session_factory() as s:
            return (
                s.execute(
                    select(DocumentHash.id).where(DocumentHash.sha256 == digest)
                ).first()
                is not None
            )

    async def ingest(self, filename: str, content: bytes) -> IngestResult:
        """主入库流程(async)。

        :param filename: 原始文件名(含扩展名,用于解析与元数据)
        :param content: 文件字节
        """
        digest = sha256_of(content)
        if self.is_duplicate(digest):
            return IngestResult(
                status="duplicate",
                sha256=digest,
                chunk_count=0,
                message="[Repeat] 内容已存在知识库",
            )

        text = extract_text(filename, content)
        if not text.strip():
            return IngestResult(
                status="duplicate",
                sha256=digest,
                chunk_count=0,
                message="[Error] 文档内容为空",
            )

        # 短文本不切分,与旧版行为一致
        chunks = (
            self.splitter.split_text(text)
            if len(text) > self.max_split_chars
            else [text]
        )

        metadata = {
            "source": filename,
            "create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "operator": self.operator,
            "sha256": digest,
        }
        # 确定性 ID,保证同内容重试幂等
        ids = [f"{digest}-{i}" for i in range(len(chunks))]

        await self.vector_store.aadd_texts(
            chunks, metadatas=[dict(metadata) for _ in chunks], ids=ids
        )
        with self.session_factory() as s, s.begin():
            s.add(
                DocumentHash(
                    sha256=digest, filename=filename, chunk_count=len(chunks)
                )
            )

        self.refresh_monitoring_stats()
        if self.retriever:
            self.retriever.refresh()
        return IngestResult(
            status="created",
            sha256=digest,
            chunk_count=len(chunks),
            message="[Success] 内容已经成功载入向量库",
        )

    def list_documents(self) -> list[DocumentInfo]:
        """已入库文档清单(最新入库在前)。"""
        with self.session_factory() as s:
            rows = s.scalars(
                select(DocumentHash).order_by(DocumentHash.id.desc())
            ).all()
            return [
                DocumentInfo(
                    filename=r.filename,
                    sha256=r.sha256,
                    chunk_count=r.chunk_count,
                    created_at=r.created_at,
                )
                for r in rows
            ]

    def delete_document(self, digest: str) -> bool:
        """按 SHA-256 删除文档:先删向量,成功后再删去重记录。

        :return: 是否真实删除了文档(False=该哈希不存在)
        """
        # 先删向量库中该文档的所有分块(metadata.sha256 匹配)
        self.vector_store.delete(where={"sha256": digest})
        deleted = False
        with self.session_factory() as s, s.begin():
            row = s.scalars(
                select(DocumentHash).where(DocumentHash.sha256 == digest)
            ).first()
            if row is None:
                return False
            s.delete(row)
            deleted = True
        if deleted:
            self.refresh_monitoring_stats()
            if self.retriever:
                self.retriever.refresh()
        return True

    def refresh_monitoring_stats(self) -> None:
        """把文档数/分块数同步到监控服务(入库、删除后调用)。"""
        if self.monitoring is None:
            return
        docs = self.list_documents()
        self.monitoring.update_knowledge_stats(
            doc_count=len(docs),
            chunk_count=sum(d.chunk_count for d in docs),
        )
