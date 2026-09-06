# 离线评测流水线

## 运行

```bash
python -m eval.run_eval --dataset eval/benchmark.jsonl --output eval/report.json
```

运行前请先确保 `.env` 中的模型配置可用。评测会调用 `deepseek-v4-flash` 作为客观阅卷人。

评测过程中产生的 `eval_*` 会话会在每条结束后自动删除，不会污染历史会话列表。

快速验证可以只跑前几条：

```bash
python -m eval.run_eval --limit 3
```

## 指标

- `context_relevance`: 检索上下文与问题的相关程度。
- `faithfulness`: 回答是否忠于上下文，是否出现编造。
- `completeness`: 回答是否完整覆盖参考答案中的关键信息。

## 标准问答集

`eval/benchmark.jsonl` 覆盖三类问题：

- `factual`: 事实型，要求精确检索。
- `reasoning`: 推理型，要求综合多条知识。
- `refusal`: 拒答型，要求系统明确说明不知道，而不是编造。

## 报告

`eval/report.json` 包含整体均分、分类型均分和每条回答的原文、上下文、来源及评分原因，方便对比每一次系统改动。

## HNSW Benchmark

```bash
python -m eval.benchmark_hnsw --top-k 3 --runs 10 --queries "如何保养衣物" "退换货政策"
```

脚本会对当前 Chroma 集合执行全量扫描与 HNSW 检索，对比 top-k 召回率、平均耗时和加速比。调参入口位于 `.env`：

```env
CHROMA_HNSW_M=16
CHROMA_HNSW_CONSTRUCTION_EF=200
CHROMA_HNSW_SEARCH_EF=100
```
