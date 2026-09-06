"""知识库入库服务。"""

from datetime import datetime
from typing import Protocol

from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy import delete, select
from sqlalchemy.orm import Session, sessionmaker

from app.db import DocumentHash, ParentChunk
from app.knowledge.loaders import extract_text, sha256_of
from app.monitoring import MonitoringService
from app.schemas import DocumentInfo, IngestResult


class RefreshableRetriever(Protocol):
    def refresh(self) -> None:
        ...


class KnowledgeService:
    def __init__(
        self,
        vector_store: Chroma,
        splitter: RecursiveCharacterTextSplitter,
        session_factory: sessionmaker[Session],
        max_split_chars: int,
        operator: str = "客户",
        monitoring: MonitoringService | None = None,
        retriever: RefreshableRetriever | None = None,
        parent_splitter: RecursiveCharacterTextSplitter | None = None,
    ) -> None:
        self.vector_store = vector_store
        self.splitter = splitter
        self.session_factory = session_factory
        self.max_split_chars = max_split_chars
        self.operator = operator
        self.monitoring = monitoring
        self.retriever = retriever
        self.parent_splitter = parent_splitter

    def is_duplicate(self, digest: str) -> bool:
        with self.session_factory() as session:
            return (
                session.execute(
                    select(DocumentHash.id).where(DocumentHash.sha256 == digest)
                ).first()
                is not None
            )

    async def ingest(self, filename: str, content: bytes) -> IngestResult:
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

        created_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        base_metadata = {
            "source": filename,
            "create_time": created_time,
            "operator": self.operator,
            "sha256": digest,
        }

        if self.parent_splitter is None:
            chunks = (
                self.splitter.split_text(text)
                if len(text) > self.max_split_chars
                else [text]
            )
            ids = [f"{digest}-{i}" for i in range(len(chunks))]
            await self.vector_store.aadd_texts(
                chunks,
                metadatas=[dict(base_metadata) for _ in chunks],
                ids=ids,
            )
            with self.session_factory() as session, session.begin():
                session.add(
                    DocumentHash(
                        sha256=digest,
                        filename=filename,
                        chunk_count=len(chunks),
                    )
                )
            index_chunk_count = len(chunks)
        else:
            parent_texts = self.parent_splitter.split_text(text)
            child_texts: list[str] = []
            child_metadatas: list[dict] = []
            child_ids: list[str] = []
            parent_chunks: list[ParentChunk] = []

            for parent_idx, parent_text in enumerate(parent_texts):
                parent_id = f"{digest}-p{parent_idx}"
                parent_chunks.append(
                    ParentChunk(
                        id=parent_id,
                        sha256=digest,
                        source=filename,
                        content=parent_text,
                    )
                )
                for child_idx, child_text in enumerate(
                    self.splitter.split_text(parent_text)
                ):
                    child_texts.append(child_text)
                    child_metadatas.append(
                        {**base_metadata, "parent_chunk_id": parent_id}
                    )
                    child_ids.append(f"{parent_id}-c{child_idx}")

            await self.vector_store.aadd_texts(
                child_texts,
                metadatas=child_metadatas,
                ids=child_ids,
            )
            try:
                with self.session_factory() as session, session.begin():
                    session.add_all(parent_chunks)
                    session.add(
                        DocumentHash(
                            sha256=digest,
                            filename=filename,
                            chunk_count=len(child_texts),
                        )
                    )
            except Exception:
                try:
                    await self.vector_store.adelete(ids=child_ids)
                except Exception:
                    pass
                raise
            index_chunk_count = len(child_texts)

        self.refresh_monitoring_stats()
        if self.retriever:
            self.retriever.refresh()
        return IngestResult(
            status="created",
            sha256=digest,
            chunk_count=index_chunk_count,
            message="[Success] 内容已经成功载入向量库",
        )

    def list_documents(self) -> list[DocumentInfo]:
        with self.session_factory() as session:
            rows = session.scalars(
                select(DocumentHash).order_by(DocumentHash.id.desc())
            ).all()
            return [
                DocumentInfo(
                    filename=row.filename,
                    sha256=row.sha256,
                    chunk_count=row.chunk_count,
                    created_at=row.created_at,
                )
                for row in rows
            ]

    def delete_document(self, digest: str) -> bool:
        self.vector_store.delete(where={"sha256": digest})
        deleted = False
        with self.session_factory() as session, session.begin():
            row = session.scalars(
                select(DocumentHash).where(DocumentHash.sha256 == digest)
            ).first()
            if row is None:
                return False
            session.execute(
                delete(ParentChunk).where(ParentChunk.sha256 == digest)
            )
            session.delete(row)
            deleted = True
        if deleted:
            self.refresh_monitoring_stats()
            if self.retriever:
                self.retriever.refresh()
        return True

    def refresh_monitoring_stats(self) -> None:
        if self.monitoring is None:
            return
        docs = self.list_documents()
        self.monitoring.update_knowledge_stats(
            doc_count=len(docs),
            chunk_count=sum(d.chunk_count for d in docs),
        )
