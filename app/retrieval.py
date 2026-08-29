"""混合检索:BM25 关键词检索 + Chroma 向量检索 的轻量融合。

设计原则:
- 单一职责:BM25 只管关键词打分,HybridRetriever 只管合并结果。
- 低耦合:HybridRetriever 只依赖 Chroma 集合,不依赖业务服务。
- 易读性:融合算法用经典的 Reciprocal Rank Fusion(RRF)。
"""
import math
import re
from collections import Counter, defaultdict

from langchain_chroma import Chroma
from langchain_core.documents import Document

_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_WORD_RE = re.compile(r"[a-zA-Z0-9_]+")


def _tokenize(text: str) -> list[str]:
    """把文本切成词;中文额外生成单字 + 二元组,提升关键词命中率。"""
    text = text.lower()
    tokens = _WORD_RE.findall(text)
    for segment in _CJK_RE.findall(text):
        tokens.append(segment)
        if len(segment) > 1:
            tokens.extend(segment[i : i + 2] for i in range(len(segment) - 1))
    return tokens


class BM25Index:
    """极简 BM25 打分器:无需第三方依赖,便于阅读与测试。"""

    def __init__(
        self,
        documents: list[str],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.corpus = documents
        self.doc_tokens = [_tokenize(doc) for doc in documents]
        self.doc_lengths = [len(tokens) for tokens in self.doc_tokens]
        self.avg_doc_length = (
            sum(self.doc_lengths) / len(documents) if documents else 0.0
        )
        self.k1 = k1
        self.b = b

        doc_freq: Counter[str] = Counter()
        for tokens in self.doc_tokens:
            doc_freq.update(set(tokens))
        self.doc_freq = doc_freq
        n_docs = max(len(documents), 1)
        self.idf = {
            token: math.log(1 + (n_docs - freq + 0.5) / (freq + 0.5))
            for token, freq in doc_freq.items()
        }

    def search(self, query: str, k: int = 3) -> list[tuple[int, float]]:
        """返回 [(文档下标, BM25 分数)]，按分数从高到低。"""
        query_tokens = _tokenize(query)
        query_freq = Counter(query_tokens)
        scores: list[tuple[int, float]] = []

        for idx, tokens in enumerate(self.doc_tokens):
            doc_len = self.doc_lengths[idx]
            score = 0.0
            for token, qf in query_freq.items():
                tf = tokens.count(token)
                if not tf or token not in self.idf:
                    continue
                if self.avg_doc_length > 0:
                    denominator = tf + self.k1 * (
                        1 - self.b + self.b * doc_len / self.avg_doc_length
                    )
                else:
                    denominator = tf + self.k1
                score += (
                    self.idf[token]
                    * qf
                    * tf
                    * (self.k1 + 1)
                    / denominator
                )
            if score > 0:
                scores.append((idx, score))

        scores.sort(key=lambda item: item[1], reverse=True)
        return scores[:k]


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
    ) -> None:
        self.vector_store = vector_store
        self.vector_k = vector_k
        self.bm25_k = bm25_k
        self.top_k = top_k or max(vector_k, bm25_k)
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight

        self._bm25: BM25Index | None = None
        self._bm25_docs: list[str] = []
        self._bm25_metas: list[dict] = []
        self._corpus_count: int | None = None

    def _refresh_bm25(self) -> None:
        """文档集合变化时重建 BM25 索引(懒加载,避免每次请求全量重建)。"""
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
            doc.metadata.get("sha256")
            or doc.metadata.get("source")
            or doc.page_content[:120]
        )

    def _bm25_key(self, idx: int) -> str:
        meta = self._bm25_metas[idx] if idx < len(self._bm25_metas) else {}
        meta = meta or {}
        return meta.get("sha256") or meta.get("source") or self._bm25_docs[idx][:120]

    def _fuse(
        self,
        vector_results: list[tuple[Document, float]],
        bm25_results: list[tuple[int, float]],
    ) -> list[Document]:
        """Reciprocal Rank Fusion:按排名权重融合两种检索结果。"""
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

    def invoke(self, query: str) -> list[Document]:
        """混合检索入口,与 LangChain retriever 的 invoke 接口保持一致。"""
        self._refresh_bm25()
        vector_results = self.vector_store.similarity_search_with_score(
            query, k=self.vector_k
        )
        bm25_results = (
            self._bm25.search(query, k=self.bm25_k) if self._bm25 else []
        )
        return self._fuse(vector_results, bm25_results)


def build_hybrid_retriever(
    vector_store: Chroma,
    vector_k: int,
    bm25_k: int | None = None,
    top_k: int | None = None,
) -> HybridRetriever:
    """创建混合检索器(向量 + BM25)。"""
    return HybridRetriever(
        vector_store=vector_store,
        vector_k=vector_k,
        bm25_k=bm25_k or vector_k,
        top_k=top_k,
    )
