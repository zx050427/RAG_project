"""Chroma HNSW 离线 benchmark:对比全量扫描与 HNSW 的召回率/延迟。

用法:
    python -m eval.benchmark_hnsw --top-k 3 --runs 10 --queries "如何保养衣物" "退换货政策"
"""

import argparse
import math
import time
from pathlib import Path

from app.config import get_settings
from app.llm import get_embeddings
from app.vector_store import build_vector_store


ROOT = Path(__file__).resolve().parents[1]


def _norm(vec: list[float]) -> float:
    return math.sqrt(sum(v * v for v in vec)) or 1.0


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (_norm(a) * _norm(b))


def _key(content: str, metadata: dict) -> str:
    return (
        f"{metadata.get('source', '')}|"
        f"{metadata.get('sha256', '')}|"
        f"{content[:120]}"
    )


def _benchmark_once(vector_store, query: str, embedding, top_k: int):
    collection = vector_store._collection
    data = collection.get(
        include=["ids", "documents", "metadatas", "embeddings"]
    )
    docs = data.get("documents") or []
    metas = data.get("metadatas") or []
    embeddings = data.get("embeddings") or []
    if not docs:
        raise RuntimeError("向量库为空,请先上传知识库文档")

    k = min(top_k, len(docs))
    query_vec = embedding.embed_query(query)

    start = time.perf_counter()
    scores = [_cosine(query_vec, vec) for vec in embeddings]
    full_scan_time = time.perf_counter() - start
    ranked = sorted(range(len(docs)), key=lambda idx: scores[idx], reverse=True)
    ground_truth_keys = [_key(docs[idx], metas[idx]) for idx in ranked[:k]]

    start = time.perf_counter()
    ann_docs = vector_store.similarity_search_with_score(query, k=k)
    ann_time = time.perf_counter() - start
    ann_keys = [
        _key(doc.page_content, doc.metadata or {}) for doc, _score in ann_docs
    ]

    recall = len(set(ground_truth_keys) & set(ann_keys)) / len(
        ground_truth_keys
    )
    return recall, full_scan_time, ann_time


def _main() -> None:
    parser = argparse.ArgumentParser(description="Chroma HNSW benchmark")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument(
        "--queries",
        nargs="+",
        default=["如何保养衣物", "退换货政策", "金卡会员折扣"],
    )
    args = parser.parse_args()

    settings = get_settings()
    embedding = get_embeddings()
    vector_store = build_vector_store(settings, embedding)

    recalls: list[float] = []
    full_scan_times: list[float] = []
    ann_times: list[float] = []
    for query in args.queries:
        for _ in range(args.runs):
            recall, full_scan_time, ann_time = _benchmark_once(
                vector_store, query, embedding, args.top_k
            )
            recalls.append(recall)
            full_scan_times.append(full_scan_time)
            ann_times.append(ann_time)

    avg_recall = sum(recalls) / len(recalls)
    avg_full = sum(full_scan_times) / len(full_scan_times)
    avg_ann = sum(ann_times) / len(ann_times)
    print(
        {
            "top_k": args.top_k,
            "avg_recall": round(avg_recall, 4),
            "full_scan_avg_ms": round(avg_full * 1000, 3),
            "hnsw_avg_ms": round(avg_ann * 1000, 3),
            "speedup": round(avg_full / avg_ann, 2) if avg_ann > 0 else 0,
        }
    )


if __name__ == "__main__":
    _main()
