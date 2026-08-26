"""RAG 图测试:检索 + 检查点历史自动持久化(全离线)。"""
import pytest_asyncio

from app.history import get_messages
from app.rag import RagService


@pytest_asyncio.fixture
async def rag_service(fake_model, vector_store, checkpointer):
    return RagService(
        chat_model=fake_model,
        retriever=vector_store.as_retriever(search_kwargs={"k": 1}),
        checkpointer=checkpointer,
    )


async def test_answer(rag_service):
    answer = await rag_service.aanswer("我之前问了什么", "user_001")
    assert answer == "测试回答"
    # 空向量库,引用来源为空列表
    sources = await rag_service.aget_sources("user_001")
    assert isinstance(sources, list)


async def test_history_persisted(rag_service, checkpointer):
    await rag_service.aanswer("我的身高180,尺码推荐", "user_001")

    messages = await get_messages(checkpointer, "user_001")
    assert [m.type for m in messages] == ["human", "ai"]


async def test_multi_turn_accumulates(rag_service, checkpointer):
    await rag_service.aanswer("第一问", "user_003")
    await rag_service.aanswer("第二问", "user_003")

    messages = await get_messages(checkpointer, "user_003")
    # 两轮共 4 条:human, ai, human, ai
    assert [m.type for m in messages] == ["human", "ai", "human", "ai"]


async def test_astream_answer(rag_service):
    chunks = [
        chunk
        async for chunk in rag_service.astream_answer(
            "我的身高180,尺码推荐", "user_002"
        )
    ]
    assert "".join(chunks) == "测试回答"
