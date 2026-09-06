"""离线评测 CLI:加载标准问答集,运行当前 RAG 系统并输出报告。

用法:
    python -m eval.run_eval --dataset eval/benchmark.jsonl --output eval/report.json
"""

import argparse
import asyncio
import json
from pathlib import Path

from app.config import get_settings
from app.db import build_session_factory, create_db_engine, init_db
from app.evaluation import (
    LLMJudge,
    aggregate_results,
    load_eval_items,
    run_evaluation,
    save_report,
)
from app.history import build_checkpointer
from app.knowledge import build_parent_resolver
from app.llm import get_chat_model, get_embeddings
from app.quality import QualityChecker
from app.query_rewrite import QueryRewriter
from app.rag import RagService
from app.retrieval import ParentAwareRetriever, build_hybrid_retriever
from app.tools import build_tools
from app.vector_store import build_vector_store, get_retriever


ROOT = Path(__file__).resolve().parents[1]


async def _build_rag_service(settings):
    engine = create_db_engine(settings.sqlite_path)
    init_db(engine)
    session_factory = build_session_factory(engine)
    checkpoint_conn, checkpointer = await build_checkpointer(
        settings.sqlite_path
    )
    vector_store = build_vector_store(settings, get_embeddings())
    parent_resolver = build_parent_resolver(session_factory)

    if settings.hybrid_search_enabled:
        retriever = build_hybrid_retriever(
            vector_store,
            vector_k=settings.similarity_top_k,
            bm25_k=settings.bm25_top_k,
            vector_weight=settings.rrf_vector_weight,
            bm25_weight=settings.rrf_bm25_weight,
            parent_resolver=parent_resolver,
        )
    else:
        retriever = ParentAwareRetriever(
            get_retriever(vector_store, settings.similarity_top_k),
            parent_resolver,
        )

    query_rewriter = QueryRewriter(
        get_chat_model(),
        enabled=settings.query_rewrite_enabled,
        timeout=settings.query_rewrite_timeout,
        failure_threshold=settings.query_rewrite_failure_threshold,
        cooldown=settings.query_rewrite_cooldown,
    )
    quality_checker = QualityChecker(
        get_chat_model(),
        enabled=settings.quality_check_enabled,
        timeout=settings.quality_check_timeout,
    )
    rag_service = RagService(
        get_chat_model(),
        retriever,
        checkpointer,
        monitoring=None,
        query_rewriter=query_rewriter,
        quality_checker=quality_checker,
        quality_max_retries=settings.quality_max_retries,
        fallback_answer=settings.fallback_answer,
        tools=build_tools(),
        tool_loop_max_iterations=settings.tool_loop_max_iterations,
        tool_fallback_answer=settings.tool_fallback_answer,
    )
    return rag_service, checkpoint_conn, engine


async def _main() -> None:
    parser = argparse.ArgumentParser(description="RAG 离线评测")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "eval" / "benchmark.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "eval" / "report.json",
    )
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    settings = get_settings()
    rag_service, checkpoint_conn, engine = await _build_rag_service(settings)
    try:
        items = load_eval_items(args.dataset)
        if args.limit > 0:
            items = items[: args.limit]
        judge = LLMJudge(get_chat_model(), timeout=settings.llm_timeout)
        results = await run_evaluation(
            items,
            rag_service,
            judge,
            cleanup_sessions=True,
        )
        save_report(args.output, results)
        summary = aggregate_results(results)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    finally:
        await checkpoint_conn.close()
        engine.dispose()


if __name__ == "__main__":
    asyncio.run(_main())
