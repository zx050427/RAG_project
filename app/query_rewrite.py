"""查询改写服务:口语化问题拆成向量查询与关键词查询。

设计目标:
- 语义路径:补全指代、去掉口语噪声,交给 Chroma 做向量检索。
- 关键词路径:抽取实体、属性、约束,交给 BM25 做关键词检索。
- 成本与可用性:统一复用 deepseek-v4-flash,加短超时 + 连续失败熔断;任何失败都退化为原问题检索。
"""

import asyncio
import json
import time
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from loguru import logger

from app.core.messages import message_text


REWRITE_SYSTEM_PROMPT = """你是检索查询改写器。请把用户口语化问题改写成两个检索查询:
1. semantic_query: 补全指代、去掉口头禅,写成语义完整、适合向量检索的完整问句;
2. keyword_query: 抽取核心实体、属性、约束,写成适合 BM25 的关键词短语,词之间用空格分隔。

只输出 JSON,不要输出解释,格式必须严格为:
{"semantic_query":"...","keyword_query":"..."}
如果问题已经很规范,也应把两条查询分别写完整。"""


@dataclass(slots=True)
class RewrittenQuery:
    """改写结果。fallback=True 表示本次未成功改写,应使用原问题。"""

    semantic_query: str
    keyword_query: str
    used_fallback: bool = False


class QueryRewriter:
    """轻量查询改写器,带超时与简单熔断。"""

    def __init__(
        self,
        model: BaseChatModel,
        *,
        enabled: bool = True,
        timeout: float = 3.0,
        failure_threshold: int = 3,
        cooldown: float = 30.0,
    ) -> None:
        self.model = model
        self.enabled = enabled
        self.timeout = timeout
        self.failure_threshold = failure_threshold
        self.cooldown = cooldown
        self._failure_count = 0
        self._opened_until = 0.0

    @staticmethod
    def fallback(question: str) -> RewrittenQuery:
        """兜底:两个检索路径都回到原始问题。"""
        return RewrittenQuery(
            semantic_query=question,
            keyword_query=question,
            used_fallback=True,
        )

    def _circuit_open(self) -> bool:
        return time.monotonic() < self._opened_until

    def _on_success(self) -> None:
        self._failure_count = 0
        self._opened_until = 0.0

    def _on_failure(self) -> None:
        self._failure_count += 1
        if self._failure_count >= self.failure_threshold:
            self._opened_until = time.monotonic() + self.cooldown
            self._failure_count = 0
            logger.warning(
                "查询改写连续失败,熔断 {:.0f} 秒", self.cooldown
            )

    def _build_messages(
        self,
        question: str,
        history: str,
        feedback: str = "",
    ) -> list[Any]:
        history_block = ""
        if history:
            history_block = f"\n\n最近的对话历史(用于补全指代):\n{history}"
        feedback_block = ""
        if feedback:
            feedback_block = (
                "\n\n上一次检索质检不通过,请在改写时避开以下问题:\n"
                f"{feedback}"
            )
        return [
            SystemMessage(content=REWRITE_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"当前问题:{question}{history_block}{feedback_block}"
                )
            ),
        ]

    def _parse(self, message: Any, question: str) -> RewrittenQuery:
        text = message_text(message).strip()
        # 容错:有些小模型会包 ```json 代码块
        if text.startswith("```"):
            text = text.strip("`")
            if text.startswith("json"):
                text = text[4:]
            text = text.strip()
        data = json.loads(text)
        semantic = str(data.get("semantic_query") or "").strip()
        keyword = str(data.get("keyword_query") or "").strip()
        if not semantic or not keyword:
            raise ValueError("改写结果缺少 semantic_query 或 keyword_query")
        return RewrittenQuery(
            semantic_query=semantic,
            keyword_query=keyword,
            used_fallback=False,
        )

    async def arewrite(
        self,
        question: str,
        history: str = "",
        feedback: str = "",
    ) -> RewrittenQuery:
        """异步改写;禁用、熔断、超时或解析失败时退化为原问题。"""
        if not self.enabled or self._circuit_open():
            return self.fallback(question)

        messages = self._build_messages(question, history, feedback)
        try:
            response = await asyncio.wait_for(
                self.model.ainvoke(messages),
                timeout=self.timeout,
            )
            result = self._parse(response, question)
        except Exception as exc:
            logger.warning(
                "查询改写失败,退化为原问题: {}", exc
            )
            self._on_failure()
            return self.fallback(question)

        self._on_success()
        return result
