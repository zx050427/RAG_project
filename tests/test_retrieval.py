"""混合检索测试:BM25 打分 + 向量/关键词融合(全离线)。"""
from app.retrieval import BM25Index, HybridRetriever


def test_bm25_ranks_matching_doc():
    index = BM25Index(["猫喜欢吃鱼", "狗喜欢跑步"])
    results = index.search("猫 鱼", k=1)
    assert results
    assert results[0][0] == 0  # 含"猫/鱼"的文档排在前面


def test_bm25_no_match_returns_empty():
    index = BM25Index(["猫喜欢吃鱼"])
    assert index.search("完全无关的查询词xyz", k=3) == []


def test_hybrid_retriever_finds_keyword_doc(vector_store):
    vector_store.add_texts(
        ["猫喜欢吃鱼", "狗喜欢跑步"],
        metadatas=[{"source": "a.txt"}, {"source": "b.txt"}],
        ids=["a", "b"],
    )
    retriever = HybridRetriever(
        vector_store, vector_k=1, bm25_k=2, top_k=2
    )
    docs = retriever.invoke("猫 鱼")
    assert any("猫" in doc.page_content for doc in docs)
