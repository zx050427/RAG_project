"""混合检索:BM25 关键词检索 + Chroma 向量检索 的轻量融合。

设计原则:
- 单一职责:BM25 只管关键词打分,HybridRetriever 只管合并结果。
- 低耦合:HybridRetriever 只依赖 Chroma 集合,不依赖业务服务。
- 易读性:融合算法用经典的 Reciprocal Rank Fusion(RRF)。
"""
import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable

from langchain_chroma import Chroma
from langchain_core.documents import Document

_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_WORD_RE = re.compile(r"[a-zA-Z0-9_]+")
_STOPWORDS = frozenset(
    {
        "的", "了", "吗", "呢", "啊", "吧", "呀", "是", "在", "和",
        "与", "或", "我", "你", "他", "她", "它", "们", "这", "那",
        "什么", "怎么", "如何", "怎样", "请", "问", "一个", "这个", "那个",
    }
)


def _tokenize(text: str) -> list[str]:
    """把文本切成词;中文额外生成单字 + 二元组,提升关键词命中率。"""
    text = text.lower()
    tokens = [t for t in _WORD_RE.findall(text) if t not in _STOPWORDS]
    for segment in _CJK_RE.findall(text):
        tokens.append(segment)
        tokens.extend(ch for ch in segment if ch not in _STOPWORDS)  # 单字
        if len(segment) > 1:
            tokens.extend(
                bigram
                for i in range(len(segment) - 1)
                if (bigram := segment[i : i + 2]) not in _STOPWORDS
            )
    return tokens


class BM25Index:
    """极简 BM25 打分器:无需第三方依赖,便于阅读与测试。"""

    def __init__(
        self,
        documents: list[str],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        tokenized_docs = [_tokenize(doc) for doc in documents]
        self.doc_lengths = [len(tokens) for tokens in tokenized_docs]
        self.avg_doc_length = (
            sum(self.doc_lengths) / len(documents) if documents else 0.0
        )
        self.k1 = k1
        self.b = b

        doc_freq: Counter[str] = Counter()
        for tokens in tokenized_docs:
            doc_freq.update(set(tokens))
        self.doc_freq = doc_freq
        n_docs = max(len(documents), 1)
        self.idf = {
            token: math.log(1 + (n_docs - freq + 0.5) / (freq + 0.5))
            for token, freq in doc_freq.items()
        }
        # 倒排索引:token -> [(文档下标, 词频)]，避免每次查询扫描全部文档
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for idx, tokens in enumerate(tokenized_docs):
            for token, tf in Counter(tokens).items():
                self.postings[token].append((idx, tf))

    def search(self, query: str, k: int = 3) -> list[tuple[int, float]]:
        """返回 [(文档下标, BM25 分数)]，按分数从高到低。"""
        query_tokens = _tokenize(query)
        query_freq = Counter(query_tokens)
        doc_scores: dict[int, float] = defaultdict(float)

        for token, qf in query_freq.items():
            if token not in self.postings:
                continue
            idf = self.idf[token]
            for idx, tf in self.postings[token]:
                doc_len = self.doc_lengths[idx]
                if self.avg_doc_length > 0:
                    denominator = tf + self.k1 * (
                        1 - self.b + self.b * doc_len / self.avg_doc_length
                    )
                else:
                    denominator = tf + self.k1
                doc_scores[idx] += idf * qf * tf * (self.k1 + 1) / denominator

        scores = [(idx, score) for idx, score in doc_scores.items() if score > 0]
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
        reranker: Callable[[str, list[Document]], list[Document]] | None = None,
    ) -> None:
        self.vector_store = vector_store
        self.vector_k = vector_k
        self.bm25_k = bm25_k
        self.top_k = top_k or max(vector_k, bm25_k)
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight
        self.reranker = reranker

        self._bm25: BM25Index | None = None
        self._bm25_docs: list[str] = []
        self._bm25_metas: list[dict] = []
        self._corpus_count: int | None = None

    def refresh(self) -> None:
        """强制下一次查询重建 BM25 索引(知识库增删后调用)。"""
        self._corpus_count = None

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
        # 同一文档的多个分块 sha256 相同,必须叠加分块内容做区分,避免融合时丢分块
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
        candidates = self._fuse(vector_results, bm25_results)
        if self.reranker:
            return self.reranker(query, candidates)
        return candidates


def build_hybrid_retriever(
    vector_store: Chroma,
    vector_k: int,
    bm25_k: int | None = None,
    top_k: int | None = None,
    reranker: Callable[[str, list[Document]], list[Document]] | None = None,
) -> HybridRetriever:
    """创建混合检索器(向量 + BM25)。"""
    return HybridRetriever(
        vector_store=vector_store,
        vector_k=vector_k,
        bm25_k=bm25_k or vector_k,
        top_k=top_k,
        reranker=reranker,
    )
