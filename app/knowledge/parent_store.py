"""父块存储与回溯。"""

from collections.abc import Callable

from langchain_core.documents import Document
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.db import ParentChunk


def build_parent_resolver(
    session_factory: sessionmaker[Session],
) -> Callable[[list[str]], dict[str, Document]]:
    def resolve(parent_ids: list[str]) -> dict[str, Document]:
        if not parent_ids:
            return {}
        with session_factory() as session:
            rows = session.scalars(
                select(ParentChunk).where(ParentChunk.id.in_(parent_ids))
            ).all()
            return {
                row.id: Document(
                    page_content=row.content,
                    metadata={
                        "source": row.source,
                        "sha256": row.sha256,
                        "parent_chunk_id": row.id,
                    },
                )
                for row in rows
            }

    return resolve
