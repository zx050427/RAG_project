"""把 assets/ 下的知识库文档导入 Chroma。

用法:
    python -m scripts.seed_assets
"""

import argparse
import asyncio
from pathlib import Path

from app.config import get_settings
from app.db import build_session_factory, create_db_engine, init_db
from app.knowledge import (
    KnowledgeService,
    build_parent_resolver,
    build_splitter,
)
from app.llm import get_embeddings
from app.retrieval import ParentAwareRetriever, build_hybrid_retriever
from app.vector_store import build_vector_store, get_retriever


ROOT = Path(__file__).resolve().parents[1]


async def _main() -> None:
    parser = argparse.ArgumentParser(description="导入 assets 知识库")
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=ROOT / "assets",
    )
    parser.add_argument(
        "--extensions",
        nargs="+",
        default=["txt", "md", "markdown", "pdf", "docx"],
    )
    args = parser.parse_args()

    settings = get_settings()
    engine = create_db_engine(settings.sqlite_path)
    init_db(engine)
    session_factory = build_session_factory(engine)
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

    knowledge_service = KnowledgeService(
        vector_store=vector_store,
        splitter=build_splitter(
            settings.child_chunk_size,
            settings.child_chunk_overlap,
            settings.separators,
        ),
        session_factory=session_factory,
        max_split_chars=settings.max_split_chars,
        retriever=retriever,
        parent_splitter=build_splitter(
            settings.parent_chunk_size,
            settings.parent_chunk_overlap,
            settings.separators,
        ),
    )

    files = sorted(
        file
        for file in args.assets_dir.iterdir()
        if file.is_file() and file.suffix.lower().lstrip(".") in args.extensions
    )
    for file in files:
        result = await knowledge_service.ingest(file.name, file.read_bytes())
        print(
            f"{file.name}: {result.status}, chunks={result.chunk_count}"
        )

    engine.dispose()


if __name__ == "__main__":
    asyncio.run(_main())
