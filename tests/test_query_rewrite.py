"""查询改写服务测试:解析、兜底与超时熔断(全离线)。"""

import asyncio

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage

from app.query_rewrite import QueryRewriter


async def test_rewrite_parses_semantic_and_keyword():
    model = FakeListChatModel(
        responses=[
            '{"semantic_query":"羽绒服如何保养","keyword_query":"羽绒服 保养"}'
        ]
    )
    rewriter = QueryRewriter(model)

    result = await rewriter.arewrite("这个怎么洗啊")

    assert result.semantic_query == "羽绒服如何保养"
    assert result.keyword_query == "羽绒服 保养"
    assert result.used_fallback is False


async def test_rewrite_falls_back_on_invalid_json():
    model = FakeListChatModel(responses=["不是 JSON"])
    rewriter = QueryRewriter(model)

    result = await rewriter.arewrite("怎么洗")

    assert result.semantic_query == "怎么洗"
    assert result.keyword_query == "怎么洗"
    assert result.used_fallback is True


async def test_rewrite_falls_back_on_timeout():
    class SlowModel:
        async def ainvoke(self, messages):
            await asyncio.sleep(0.05)
            return AIMessage(content="{}")

    rewriter = QueryRewriter(SlowModel(), timeout=0.01)

    result = await rewriter.arewrite("怎么洗")

    assert result.semantic_query == "怎么洗"
    assert result.keyword_query == "怎么洗"
    assert result.used_fallback is True
