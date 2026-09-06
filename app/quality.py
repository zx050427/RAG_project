"""检索质检服务:判断参考资料是否足以回答当前问题。

设计目标:
- 在 generate 前增加一道轻量自检,降低“资料不足仍强行生成”带来的幻觉风险。
- 统一使用 deepseek-v4-flash;质检失败时 fail-open,保证系统可用性。
- 输出结构化 verdict,由 LangGraph 决定是继续生成、重写重检索还是兜底。
"""

import asyncio
import json
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from loguru import logger

from app.core.messages import message_text


QUALITY_SYSTEM_PROMPT = """你是 RAG 系统的检索质检员。请判断当前检索到的参考资料是否足以回答用户问题。

判断标准:
- 如果资料包含回答问题所需的关键事实、条款或步骤,sufficient 为 true;
- 如果资料明显无关、过少、缺少关键约束或无法支撑回答,sufficient 为 false。

只输出 JSON,不要输出解释,格式必须严格为:
{"sufficient": true, "reason": "简短原因"}
"""


@dataclass(slots=True)
class QualityVerdict:
    """质检结论。used_fallback=True 表示质检器失败,按“可用”处理。"""

    sufficient: bool
    reason: str
    used_fallback: bool = False


class QualityChecker:
    """轻量检索质检器,带短超时。"""

    def __init__(
        self,
        model: BaseChatModel,
        *,
        enabled: bool = True,
        timeout: float = 3.0,
    ) -> None:
        self.model = model
        self.enabled = enabled
        self.timeout = timeout

    @staticmethod
    def heuristic(context: str) -> QualityVerdict:
        """质检器关闭或不可用时的本地规则兜底。"""
        stripped = context.strip()
        empty_markers = ("无相关参考资料", "文档片段：\n")
        sufficient = bool(stripped) and not stripped.startswith(empty_markers)
        return QualityVerdict(
            sufficient=sufficient,
            reason="使用本地规则判断" if sufficient else "没有检索到参考资料",
            used_fallback=True,
        )

    def _build_messages(self, question: str, context: str) -> list[Any]:
        return [
            SystemMessage(content=QUALITY_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"用户问题:{question}\n\n"
                    f"检索到的参考资料:\n{context}"
                )
            ),
        ]

    def _parse(self, message: Any) -> QualityVerdict:
        text = message_text(message).strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.startswith("json"):
                text = text[4:]
            text = text.strip()
        data = json.loads(text)
        if "sufficient" not in data:
            raise ValueError("质检结果缺少 sufficient 字段")
        raw_sufficient = data["sufficient"]
        if isinstance(raw_sufficient, str):
            sufficient = raw_sufficient.strip().lower() in ("true", "yes", "1")
        else:
            sufficient = bool(raw_sufficient)
        reason = str(data.get("reason") or "").strip()
        return QualityVerdict(
            sufficient=sufficient,
            reason=reason or ("资料充足" if sufficient else "资料不足"),
            used_fallback=False,
        )

    async def acheck(self, question: str, context: str) -> QualityVerdict:
        """异步质检;关闭或失败时返回保守结论,不阻塞主链路。"""
        if not self.enabled:
            return self.heuristic(context)

        messages = self._build_messages(question, context)
        try:
            response = await asyncio.wait_for(
                self.model.ainvoke(messages),
                timeout=self.timeout,
            )
            return self._parse(response)
        except Exception as exc:
            logger.warning("检索质检失败,按可用资料继续: {}", exc)
            return self.heuristic(context)
