"""离线评测模块测试:数据集解析、阅卷人评分与报告聚合(全离线)。"""

import json

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.evaluation import (
    EvalItem,
    LLMJudge,
    aggregate_results,
    load_eval_items,
    run_evaluation,
)


def test_load_eval_items(tmp_path):
    path = tmp_path / "benchmark.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "f1",
                        "type": "factual",
                        "question": "包邮门槛？",
                        "reference_answer": "满199包邮",
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "id": "r1",
                        "type": "refusal",
                        "question": "能贷款吗？",
                        "reference_answer": "不能",
                        "expected_refusal": True,
                    },
                    ensure_ascii=False,
                ),
            ]
        ),
        encoding="utf-8",
    )

    items = load_eval_items(path)

    assert len(items) == 2
    assert items[0].type == "factual"
    assert items[1].expected_refusal is True


async def test_llm_judge_parses_scores():
    model = FakeListChatModel(
        responses=[
            json.dumps(
                {
                    "context_relevance": 8.5,
                    "faithfulness": 9.0,
                    "completeness": 8.0,
                    "reasons": {"faithfulness": "无编造"},
                },
                ensure_ascii=False,
            )
        ]
    )
    judge = LLMJudge(model)

    scores = await judge.evaluate("问题", "上下文", "回答", "参考答案")

    assert scores.context_relevance == 8.5
    assert scores.faithfulness == 9.0
    assert scores.completeness == 8.0
    assert scores.reasons["faithfulness"] == "无编造"


def test_llm_judge_heuristic_refusal():
    scores = LLMJudge.heuristic(
        question="能贷款吗",
        context="无相关参考资料",
        answer="资料中没有相关内容，我不知道。",
        reference_answer="不能",
        expected_refusal=True,
    )

    assert scores.faithfulness == 9.0
    assert scores.completeness == 9.0


class _FakeRagService:
    async def aanswer(self, question, session_id):
        return "满199元包邮。"

    async def aget_context(self, session_id):
        return "单笔实付满199元包邮。"

    async def aget_sources(self, session_id):
        return ["物流与时效.txt"]


async def test_run_evaluation_and_aggregate():
    items = [
        EvalItem(
            id="f1",
            type="factual",
            question="包邮门槛？",
            reference_answer="满199包邮",
        ),
        EvalItem(
            id="f2",
            type="factual",
            question="客服时间？",
            reference_answer="9点到22点",
        ),
    ]
    rag_service = _FakeRagService()
    judge = LLMJudge(
        FakeListChatModel(
            responses=[
                json.dumps(
                    {
                        "context_relevance": 9,
                        "faithfulness": 10,
                        "completeness": 9,
                        "reasons": {},
                    }
                ),
                json.dumps(
                    {
                        "context_relevance": 8,
                        "faithfulness": 8,
                        "completeness": 8,
                        "reasons": {},
                    }
                ),
            ]
        )
    )

    results = await run_evaluation(items, rag_service, judge)
    summary = aggregate_results(results)

    assert summary["count"] == 2
    assert summary["overall"]["faithfulness"] == 9.0
    assert summary["by_type"]["factual"]["count"] == 2
