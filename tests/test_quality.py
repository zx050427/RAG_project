"""检索质检服务测试:结论解析、启发式兜底与超时保护(全离线)。"""

import asyncio

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage

from app.quality import QualityChecker


async def test_quality_checker_parses_sufficient():
    model = FakeListChatModel(
        responses=['{"sufficient": true, "reason": "资料包含关键条款"}']
    )
    checker = QualityChecker(model)

    verdict = await checker.acheck("如何保养", "文档片段：保养步骤")

    assert verdict.sufficient is True
    assert verdict.used_fallback is False


async def test_quality_checker_parses_insufficient():
    model = FakeListChatModel(
        responses=['{"sufficient": false, "reason": "资料只提到清洗，未提到保养"}']
    )
    checker = QualityChecker(model)

    verdict = await checker.acheck("如何保养", "文档片段：清洗步骤")

    assert verdict.sufficient is False
    assert "保养" in verdict.reason


async def test_quality_checker_falls_back_on_timeout():
    class SlowModel:
        async def ainvoke(self, messages):
            await asyncio.sleep(0.05)
            return AIMessage(content="{}")

    checker = QualityChecker(SlowModel(), timeout=0.01)

    verdict = await checker.acheck("问题", "有资料")

    assert verdict.sufficient is True
    assert verdict.used_fallback is True


def test_quality_checker_heuristic_empty_context():
    verdict = QualityChecker.heuristic("无相关参考资料")

    assert verdict.sufficient is False
