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


def test_stopwords_do_not_block_match():
    index = BM25Index(["猫喜欢吃鱼"])
    results = index.search("请问 猫", k=1)
    assert results
    assert results[0][0] == 0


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


def test_hybrid_retriever_keeps_multiple_chunks_from_same_doc(vector_store):
    vector_store.add_texts(
        ["猫吃鱼", "猫抓老鼠"],
        metadatas=[
            {"source": "a.txt", "sha256": "same-doc"},
            {"source": "a.txt", "sha256": "same-doc"},
        ],
        ids=["a-0", "a-1"],
    )
    retriever = HybridRetriever(
        vector_store, vector_k=2, bm25_k=2, top_k=2
    )
    docs = retriever.invoke("猫")
    # 同一文档的不同分块不能被 sha256 去重合并成一个
    assert len({doc.page_content for doc in docs}) == 2


def test_hybrid_retriever_refresh_rebuilds_index(vector_store):
    vector_store.add_texts(
        ["猫喜欢吃鱼"],
        metadatas=[{"source": "a.txt"}],
        ids=["a"],
    )
    retriever = HybridRetriever(vector_store, vector_k=1, bm25_k=1)
    assert retriever.invoke("猫")  # 触发首次建索引
    retriever.refresh()
    assert retriever.invoke("猫")
