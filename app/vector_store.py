"""向量库构建与检索:langchain-chroma(独立包,LangChain 1.x 现行 API)。"""
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStoreRetriever

from app.config import Settings


def build_vector_store(settings: Settings, embedding: Embeddings) -> Chroma:
    """构建 Chroma 向量库(本地持久化)。"""
    settings.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=settings.chroma_collection_name,
        embedding_function=embedding,
        persist_directory=str(settings.chroma_persist_dir),
    )


def get_retriever(vector_store: Chroma, k: int) -> VectorStoreRetriever:
    """返回检索器,供 LCEL 链使用。"""
    return vector_store.as_retriever(search_kwargs={"k": k})


def count_documents(vector_store: Chroma) -> int:
    """向量库文档块计数(供 /health 使用)。"""
    return vector_store._collection.count()
