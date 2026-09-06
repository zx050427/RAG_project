"""离线评测流水线:用大模型作为客观阅卷人评估 RAG 回答质量。

三个核心指标:
- context_relevance: 检索上下文与问题是否相关。
- faithfulness: 回答是否忠于检索上下文,没有编造。
- completeness: 回答是否完整覆盖参考答案中的关键信息。

该模块保持无状态、可注入模型,测试中可使用 FakeListChatModel 全离线运行。
"""

import asyncio
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from loguru import logger


EVAL_SYSTEM_PROMPT = """你是 RAG 系统的离线评测阅卷人。请根据用户问题、检索上下文、系统回答和参考答案，对系统表现进行客观评分。

三个评分维度(均为 1-10 分，可以保留一位小数):
1. context_relevance: 检索上下文是否与问题相关，是否有无关内容或明显缺漏。
2. faithfulness: 系统回答是否严格基于检索上下文，是否出现编造。
3. completeness: 系统回答是否完整覆盖参考答案中的关键事实、步骤或结论。

如果该题期望拒答(expected_refusal=true)，且系统明确表示不知道或资料不足，则 faithfulness 和 completeness 应给高分。

只输出 JSON，不要输出解释，格式必须严格为:
{
  "context_relevance": 8.5,
  "faithfulness": 9.0,
  "completeness": 8.0,
  "reasons": {
    "context_relevance": "简短原因",
    "faithfulness": "简短原因",
    "completeness": "简短原因"
  }
}
"""


@dataclass(slots=True)
class EvalItem:
    """标准问答集条目。"""

    id: str
    type: str
    question: str
    reference_answer: str
    expected_refusal: bool = False


@dataclass(slots=True)
class MetricScores:
    """三项离线指标。"""

    context_relevance: float
    faithfulness: float
    completeness: float
    reasons: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class EvalResult:
    """单条评测结果。"""

    item_id: str
    type: str
    question: str
    answer: str
    context: str
    sources: list[str]
    expected_refusal: bool
    scores: MetricScores


def _extract_text(message: Any) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, list):
        return "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict)
        )
    return str(content or "")


def _clamp_score(value: float) -> float:
    return max(1.0, min(10.0, float(value)))


def _is_refusal_answer(answer: str) -> bool:
    markers = (
        "不知道",
        "无法",
        "没有找到",
        "资料中没有",
        "不能回答",
        "暂时无法",
        "无法可靠回答",
    )
    return any(marker in str(answer) for marker in markers)


class LLMJudge:
    """大模型阅卷人;模型失败时降级为简单规则,保证离线流水线可完成。"""

    def __init__(
        self,
        model: BaseChatModel,
        *,
        timeout: float = 20.0,
    ) -> None:
        self.model = model
        self.timeout = timeout

    @staticmethod
    def heuristic(
        question: str,
        context: str,
        answer: str,
        reference_answer: str,
        expected_refusal: bool,
    ) -> MetricScores:
        """阅卷模型不可用时的简单兜底评分。"""
        answer_text = str(answer or "").strip()
        context_text = str(context or "").strip()
        refused = any(
            marker in answer_text
            for marker in ("不知道", "没有找到", "无法可靠回答", "资料中没有")
        )

        relevance = 3.0 if "无相关参考资料" in context_text else 7.0
        if expected_refusal and refused:
            faithfulness = 9.0
            completeness = 9.0
        elif expected_refusal and not refused:
            faithfulness = 3.0
            completeness = 3.0
        else:
            faithfulness = 8.0 if context_text and answer_text else 4.0
            completeness = (
                8.0
                if reference_answer
                and any(ch in answer_text for ch in reference_answer[:8])
                else 5.0
            )
        return MetricScores(
            context_relevance=relevance,
            faithfulness=faithfulness,
            completeness=completeness,
            reasons={
                "context_relevance": "规则兜底",
                "faithfulness": "规则兜底",
                "completeness": "规则兜底",
            },
        )

    def _build_messages(
        self,
        question: str,
        context: str,
        answer: str,
        reference_answer: str,
        expected_refusal: bool,
    ) -> list[Any]:
        return [
            SystemMessage(content=EVAL_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"用户问题:{question}\n"
                    f"期望拒答:{expected_refusal}\n\n"
                    f"检索上下文:\n{context}\n\n"
                    f"系统回答:\n{answer}\n\n"
                    f"参考答案:\n{reference_answer}"
                )
            ),
        ]

    def _parse(self, message: Any) -> MetricScores:
        text = _extract_text(message).strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.startswith("json"):
                text = text[4:]
            text = text.strip()
        data = json.loads(text)
        return MetricScores(
            context_relevance=_clamp_score(data["context_relevance"]),
            faithfulness=_clamp_score(data["faithfulness"]),
            completeness=_clamp_score(data["completeness"]),
            reasons=data.get("reasons") or {},
        )

    async def evaluate(
        self,
        question: str,
        context: str,
        answer: str,
        reference_answer: str,
        expected_refusal: bool = False,
    ) -> MetricScores:
        """异步评分;超时或解析失败时使用规则兜底。"""
        messages = self._build_messages(
            question,
            context,
            answer,
            reference_answer,
            expected_refusal,
        )
        try:
            response = await asyncio.wait_for(
                self.model.ainvoke(messages),
                timeout=self.timeout,
            )
            return self._parse(response)
        except Exception as exc:
            logger.warning("离线评测阅卷失败,使用规则兜底: {}", exc)
            return self.heuristic(
                question,
                context,
                answer,
                reference_answer,
                expected_refusal,
            )


def load_eval_items(path: Path | str) -> list[EvalItem]:
    """从 JSONL 文件读取标准问答集。"""
    with Path(path).open("r", encoding="utf-8") as fh:
        items: list[EvalItem] = []
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            data = json.loads(line)
            items.append(
                EvalItem(
                    id=str(data["id"]),
                    type=str(data["type"]),
                    question=str(data["question"]),
                    reference_answer=str(data["reference_answer"]),
                    expected_refusal=bool(data.get("expected_refusal", False)),
                )
            )
    return items


async def run_evaluation(
    items: list[EvalItem],
    rag_service: Any,
    judge: LLMJudge,
    *,
    session_prefix: str = "eval",
    cleanup_sessions: bool = False,
) -> list[EvalResult]:
    """跑完整数据集,并逐条生成评测结果。"""
    results: list[EvalResult] = []
    for item in items:
        session_id = f"{session_prefix}_{item.id}"
        try:
            answer = await rag_service.aanswer(item.question, session_id)
            context = await rag_service.aget_context(session_id)
            sources = await rag_service.aget_sources(session_id)
            scores = await judge.evaluate(
                question=item.question,
                context=context,
                answer=str(answer),
                reference_answer=item.reference_answer,
                expected_refusal=item.expected_refusal,
            )
        finally:
            if cleanup_sessions:
                await rag_service.adelete_session(session_id)
        if item.expected_refusal and _is_refusal_answer(answer):
            # 正确拒答时，检索上下文"无关"是符合预期的，不应扣 context_relevance。
            scores = MetricScores(
                context_relevance=max(scores.context_relevance, 9.0),
                faithfulness=scores.faithfulness,
                completeness=scores.completeness,
                reasons={
                    **scores.reasons,
                    "context_relevance": "正确拒答：检索上下文无关符合预期",
                },
            )
        results.append(
            EvalResult(
                item_id=item.id,
                type=item.type,
                question=item.question,
                answer=str(answer),
                context=context,
                sources=sources,
                expected_refusal=item.expected_refusal,
                scores=scores,
            )
        )
    return results


def aggregate_results(results: list[EvalResult]) -> dict[str, Any]:
    """汇总整体均分与分类型均分。"""
    if not results:
        return {"count": 0}

    def avg(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    overall = {
        "context_relevance": avg([r.scores.context_relevance for r in results]),
        "faithfulness": avg([r.scores.faithfulness for r in results]),
        "completeness": avg([r.scores.completeness for r in results]),
    }
    by_type: dict[str, dict[str, float]] = {}
    for item_type in sorted({r.type for r in results}):
        subset = [r for r in results if r.type == item_type]
        by_type[item_type] = {
            "count": len(subset),
            "context_relevance": avg(
                [r.scores.context_relevance for r in subset]
            ),
            "faithfulness": avg([r.scores.faithfulness for r in subset]),
            "completeness": avg([r.scores.completeness for r in subset]),
        }
    return {
        "count": len(results),
        "overall": overall,
        "by_type": by_type,
    }


def save_report(path: Path | str, results: list[EvalResult]) -> None:
    """把评测结果落盘为 JSON,方便后续对比。"""
    payload = {
        "aggregate": aggregate_results(results),
        "items": [asdict(result) for result in results],
    }
    Path(path).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
