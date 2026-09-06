"""RAG 图测试:检索 + 检查点历史自动持久化(全离线)。"""
import pytest_asyncio

from app.history import get_messages
from app.quality import QualityVerdict
from app.rag import RagService
from app.tools import calculator
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableLambda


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


class _FakeQualityChecker:
    def __init__(self, verdicts):
        self.verdicts = list(verdicts)

    async def acheck(self, question, context):
        if not self.verdicts:
            return QualityVerdict(sufficient=True, reason="默认充足")
        return self.verdicts.pop(0)


async def test_quality_sufficient_still_generates(fake_model, vector_store, checkpointer):
    service = RagService(
        chat_model=fake_model,
        retriever=vector_store.as_retriever(search_kwargs={"k": 1}),
        checkpointer=checkpointer,
        quality_checker=_FakeQualityChecker(
            [QualityVerdict(sufficient=True, reason="资料充足")]
        ),
    )

    answer = await service.aanswer("怎么洗", "quality_ok")

    assert answer == "测试回答"


async def test_quality_insufficient_falls_back(
    fake_model, vector_store, checkpointer
):
    service = RagService(
        chat_model=fake_model,
        retriever=vector_store.as_retriever(search_kwargs={"k": 1}),
        checkpointer=checkpointer,
        quality_checker=_FakeQualityChecker(
            [
                QualityVerdict(sufficient=False, reason="资料不足"),
                QualityVerdict(sufficient=False, reason="重试后仍不足"),
            ]
        ),
        quality_max_retries=2,
        fallback_answer="资料中没有相关内容，我不知道。",
    )

    answer = await service.aanswer("问一个库里没有的问题", "quality_fallback")

    assert answer == "资料中没有相关内容，我不知道。"
    assert await service.aget_sources("quality_fallback") == []


async def test_quality_fallback_streams_answer(
    fake_model, vector_store, checkpointer
):
    service = RagService(
        chat_model=fake_model,
        retriever=vector_store.as_retriever(search_kwargs={"k": 1}),
        checkpointer=checkpointer,
        quality_checker=_FakeQualityChecker(
            [
                QualityVerdict(sufficient=False, reason="资料不足"),
                QualityVerdict(sufficient=False, reason="重试后仍不足"),
            ]
        ),
        quality_max_retries=2,
        fallback_answer="我不知道。",
    )

    chunks = [
        chunk
        async for chunk in service.astream_answer(
            "库里没有的问题", "quality_stream_fallback"
        )
    ]

    assert "".join(chunks) == "我不知道。"


class _ToolCallingModel(RunnableLambda):
    def __init__(self):
        super().__init__(self._invoke)

    def bind_tools(self, tools):
        self.tools = tools
        return self

    def _invoke(self, prompt_value):
        messages = (
            prompt_value.to_messages()
            if hasattr(prompt_value, "to_messages")
            else prompt_value
        )
        if any(isinstance(m, ToolMessage) for m in messages):
            return AIMessage(content="工具执行完成")
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "calculator",
                    "args": {"expression": "2 + 3"},
                    "id": "call_1",
                    "type": "tool_call",
                }
            ],
        )


async def test_tool_loop_executes_tool_and_continues(
    vector_store, checkpointer
):
    service = RagService(
        chat_model=_ToolCallingModel(),
        retriever=vector_store.as_retriever(search_kwargs={"k": 1}),
        checkpointer=checkpointer,
        tools=[calculator],
        tool_loop_max_iterations=2,
    )

    answer = await service.aanswer("2加3等于多少", "tool_loop")

    assert answer == "工具执行完成"


async def test_astream_tool_events_emits_tool_status(
    vector_store, checkpointer
):
    service = RagService(
        chat_model=_ToolCallingModel(),
        retriever=vector_store.as_retriever(search_kwargs={"k": 1}),
        checkpointer=checkpointer,
        tools=[calculator],
        tool_loop_max_iterations=2,
    )

    events = [
        event
        async for event in service.astream_tool_events(
            "2加3等于多少", "tool_stream"
        )
    ]

    assert any(event["event"] == "tool_start" for event in events)
    assert any(event["event"] == "tool_result" for event in events)
    assert "".join(
        event.get("data", "") for event in events if event["event"] == "token"
    ) == "工具执行完成"
