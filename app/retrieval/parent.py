"""父子块回溯。"""

from collections.abc import Callable
from typing import Any

from langchain_core.documents import Document

ParentResolver = Callable[[list[str]], dict[str, Document]]


def _resolve_parent_documents(
    docs: list[Document],
    parent_resolver: ParentResolver | None,
) -> list[Document]:
    """命中子块后回溯父块,同一父块只保留一次完整上下文。"""
    if not parent_resolver:
        return docs

    parent_ids = list(
        dict.fromkeys(
            doc.metadata.get("parent_chunk_id")
            for doc in docs
            if doc.metadata.get("parent_chunk_id")
        )
    )
    resolved = parent_resolver(parent_ids)

    output: list[Document] = []
    seen: set[str] = set()
    for doc in docs:
        parent_id = doc.metadata.get("parent_chunk_id")
        parent = resolved.get(parent_id) if parent_id else None
        if parent is not None:
            key = f"parent:{parent_id}"
            candidate = parent
        else:
            key = (
                f"child:{doc.metadata.get('sha256', '')}|"
                f"{doc.metadata.get('source', '')}|"
                f"{doc.page_content[:120]}"
            )
            candidate = doc
        if key in seen:
            continue
        seen.add(key)
        output.append(candidate)
    return output


class ParentAwareRetriever:
    """给纯向量检索器包一层父子块回溯。"""

    def __init__(
        self,
        retriever: Any,
        parent_resolver: ParentResolver | None = None,
    ) -> None:
        self.retriever = retriever
        self.parent_resolver = parent_resolver

    def invoke(self, query: str) -> list[Document]:
        docs = self.retriever.invoke(query)
        return _resolve_parent_documents(docs, self.parent_resolver)
