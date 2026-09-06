"""向量 + BM25 混合检索。"""

from collections import defaultdict
from collections.abc import Callable

from langchain_chroma import Chroma
from langchain_core.documents import Document

from app.retrieval.bm25 import BM25Index
from app.retrieval.parent import ParentResolver, _resolve_parent_documents


class HybridRetriever:
    """向量检索 + BM25 关键词检索,通过 RRF 合并为一份结果。"""

    def __init__(
        self,
        vector_store: Chroma,
        vector_k: int = 3,
        bm25_k: int = 3,
        top_k: int | None = None,
        vector_weight: float = 0.6,
        bm25_weight: float = 0.4,
        reranker: Callable[[str, list[Document]], list[Document]] | None = None,
        parent_resolver: ParentResolver | None = None,
    ) -> None:
        self.vector_store = vector_store
        self.vector_k = vector_k
        self.bm25_k = bm25_k
        self.top_k = top_k or max(vector_k, bm25_k)
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight
        self.reranker = reranker
        self.parent_resolver = parent_resolver

        self._bm25: BM25Index | None = None
        self._bm25_docs: list[str] = []
        self._bm25_metas: list[dict] = []
        self._corpus_count: int | None = None

    def refresh(self) -> None:
        self._corpus_count = None

    def _refresh_bm25(self) -> None:
        count = self.vector_store._collection.count()
        if self._bm25 is not None and count == self._corpus_count:
            return

        data = self.vector_store._collection.get(
            include=["documents", "metadatas"]
        )
        self._bm25_docs = data.get("documents") or []
        self._bm25_metas = data.get("metadatas") or []
        self._bm25 = BM25Index(self._bm25_docs)
        self._corpus_count = count

    @staticmethod
    def _doc_key(doc: Document) -> str:
        return (
            f"{doc.metadata.get('sha256', '')}|"
            f"{doc.metadata.get('source', '')}|"
            f"{doc.page_content[:120]}"
        )

    def _bm25_key(self, idx: int) -> str:
        meta = self._bm25_metas[idx] if idx < len(self._bm25_metas) else {}
        meta = meta or {}
        return (
            f"{meta.get('sha256', '')}|"
            f"{meta.get('source', '')}|"
            f"{self._bm25_docs[idx][:120]}"
        )

    def _fuse(
        self,
        vector_results: list[tuple[Document, float]],
        bm25_results: list[tuple[int, float]],
    ) -> list[Document]:
        fused: dict[str, float] = defaultdict(float)
        docs: dict[str, Document] = {}

        for rank, (doc, _score) in enumerate(vector_results, start=1):
            key = self._doc_key(doc)
            fused[key] += self.vector_weight / (60 + rank)
            docs[key] = doc

        for rank, (idx, score) in enumerate(bm25_results, start=1):
            if score <= 0:
                continue
            key = self._bm25_key(idx)
            fused[key] += self.bm25_weight / (60 + rank)
            if key not in docs and idx < len(self._bm25_docs):
                meta = (
                    self._bm25_metas[idx]
                    if idx < len(self._bm25_metas)
                    else {}
                )
                meta = meta or {}
                docs[key] = Document(
                    page_content=self._bm25_docs[idx], metadata=dict(meta)
                )

        top_keys = sorted(fused, key=fused.get, reverse=True)[: self.top_k]
        return [docs[key] for key in top_keys]

    def invoke(
        self,
        query: str,
        semantic_query: str | None = None,
        keyword_query: str | None = None,
    ) -> list[Document]:
        semantic = semantic_query or query
        keyword = keyword_query or query
        self._refresh_bm25()
        vector_results = self.vector_store.similarity_search_with_score(
            semantic, k=self.vector_k
        )
        bm25_results = (
            self._bm25.search(keyword, k=self.bm25_k) if self._bm25 else []
        )
        candidates = self._fuse(vector_results, bm25_results)
        if self.reranker:
            candidates = self.reranker(semantic, candidates)
        return _resolve_parent_documents(candidates, self.parent_resolver)


def build_hybrid_retriever(
    vector_store: Chroma,
    vector_k: int,
    bm25_k: int | None = None,
    top_k: int | None = None,
    vector_weight: float = 0.6,
    bm25_weight: float = 0.4,
    reranker: Callable[[str, list[Document]], list[Document]] | None = None,
    parent_resolver: ParentResolver | None = None,
) -> HybridRetriever:
    return HybridRetriever(
        vector_store=vector_store,
        vector_k=vector_k,
        bm25_k=bm25_k or vector_k,
        top_k=top_k,
        vector_weight=vector_weight,
        bm25_weight=bm25_weight,
        reranker=reranker,
        parent_resolver=parent_resolver,
    )
