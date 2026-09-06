"""性能监控模块:提供RAG系统的关键指标监控。

监控亮点:
- 实现了完整的性能监控体系
- 支持实时指标采集和导出
- 可与Prometheus/Grafana集成
"""
import asyncio
import json
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from functools import wraps
from pathlib import Path
from typing import Callable

from loguru import logger

MAX_RESPONSE_TIMES = 1000  # 内存中最多保留最近 1000 条响应时间
PERSIST_INTERVAL = 5.0  # 指标落盘节流间隔(秒)


@dataclass
class Metrics:
    """性能指标数据类。"""

    # 请求计数
    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0

    # 响应时间统计
    response_times: list[float] = field(default_factory=list)
    avg_response_time: float = 0.0
    p50_response_time: float = 0.0
    p95_response_time: float = 0.0
    p99_response_time: float = 0.0

    # 向量库统计
    vector_search_count: int = 0
    avg_vector_search_time: float = 0.0

    # LLM调用统计
    llm_call_count: int = 0
    avg_llm_call_time: float = 0.0
    total_tokens: int = 0

    # 流式接口统计
    stream_count: int = 0
    stream_failed: int = 0

    # 检索质检 / 自检循环统计
    quality_check_count: int = 0
    quality_insufficient_count: int = 0
    quality_retry_count: int = 0
    quality_fallback_count: int = 0

    # 工具调用统计
    tool_call_count: int = 0
    avg_tool_call_time: float = 0.0

    # 知识库统计
    document_count: int = 0
    chunk_count: int = 0

    def calculate_percentiles(self) -> None:
        """计算响应时间的百分位数。"""
        if self.response_times:
            sorted_times = sorted(self.response_times)
            n = len(sorted_times)
            self.avg_response_time = sum(sorted_times) / n
            self.p50_response_time = sorted_times[int(n * 0.5)]
            self.p95_response_time = sorted_times[int(n * 0.95)]
            self.p99_response_time = sorted_times[int(n * 0.99)]


class MonitoringService:
    """监控服务:采集和存储系统指标。"""

    def __init__(self) -> None:
        self._metrics = Metrics()
        self._operation_times: defaultdict[str, list[float]] = defaultdict(list)
        self._storage_path: Path | None = None
        self._lock = threading.RLock()
        self._last_persist_time = 0.0

    def reset(self) -> None:
        """清空全部指标(测试或重新计费周期使用)。"""
        with self._lock:
            self._metrics = Metrics()
            self._operation_times.clear()
            self._storage_path = None
            self._last_persist_time = 0.0

    def load(self, path: Path) -> None:
        """从磁盘加载历史指标,实现"重启不清零"。"""
        with self._lock:
            self._storage_path = path
            if not path.exists():
                return
            data = json.loads(path.read_text(encoding="utf-8"))
            metrics = data.get("metrics")
            if metrics:
                known_fields = set(Metrics.__dataclass_fields__)
                self._metrics = Metrics(
                    **{k: v for k, v in metrics.items() if k in known_fields}
                )
                self._metrics.calculate_percentiles()
            self._operation_times = defaultdict(
                list,
                {
                    name: list(times)
                    for name, times in data.get("operation_times", {}).items()
                },
            )

    def persist(self, force: bool = False) -> None:
        """把当前指标快照写入磁盘(应用关闭时调用)。"""
        with self._lock:
            if self._storage_path is None:
                return
            now = time.time()
            if not force and now - self._last_persist_time < PERSIST_INTERVAL:
                return
            self._storage_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self._storage_path.with_suffix(self._storage_path.suffix + ".tmp")
            tmp_path.write_text(
                json.dumps(self._snapshot(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp_path.replace(self._storage_path)
            self._last_persist_time = now

    def _snapshot(self) -> dict:
        return {
            "metrics": asdict(self._metrics),
            "operation_times": dict(self._operation_times),
        }

    @contextmanager
    def track_operation(self, operation_name: str):
        """追踪操作耗时上下文管理器。"""
        start_time = time.time()
        try:
            yield
        finally:
            elapsed = time.time() - start_time
            with self._lock:
                self._append_capped(self._operation_times[operation_name], elapsed)
            logger.debug(f"{operation_name} 耗时: {elapsed:.3f}s")

    def record_request(self, success: bool = True, response_time: float = 0.0) -> None:
        """记录请求指标。"""
        with self._lock:
            self._metrics.total_requests += 1
            if success:
                self._metrics.successful_requests += 1
            else:
                self._metrics.failed_requests += 1

            if response_time > 0:
                self._append_capped(self._metrics.response_times, response_time)
                self._metrics.calculate_percentiles()

    def record_vector_search(self, search_time: float) -> None:
        """记录向量检索耗时。"""
        with self._lock:
            self._metrics.vector_search_count += 1
            times = self._operation_times["vector_search"]
            self._append_capped(times, search_time)
            self._metrics.avg_vector_search_time = sum(times) / len(times)

    def record_llm_call(self, call_time: float, tokens: int = 0) -> None:
        """记录大模型调用耗时和token数。"""
        with self._lock:
            self._metrics.llm_call_count += 1
            times = self._operation_times["llm_call"]
            self._append_capped(times, call_time)
            self._metrics.avg_llm_call_time = sum(times) / len(times)
            self._metrics.total_tokens += tokens

    def record_stream(self, stream_time: float, success: bool = True) -> None:
        """记录流式接口的完整传输耗时与成功率。"""
        with self._lock:
            self._metrics.stream_count += 1
            if not success:
                self._metrics.stream_failed += 1
            times = self._operation_times["chat_stream_total"]
            self._append_capped(times, stream_time)

    def record_quality_check(self, sufficient: bool) -> None:
        """记录一次检索质检。"""
        with self._lock:
            self._metrics.quality_check_count += 1
            if not sufficient:
                self._metrics.quality_insufficient_count += 1

    def record_quality_retry(self) -> None:
        """记录一次因资料不足触发的重写-重检索循环。"""
        with self._lock:
            self._metrics.quality_retry_count += 1

    def record_quality_fallback(self) -> None:
        """记录一次最终兜底回答。"""
        with self._lock:
            self._metrics.quality_fallback_count += 1

    def record_tool_call(self, call_time: float) -> None:
        """记录一次工具调用及其耗时。"""
        with self._lock:
            self._metrics.tool_call_count += 1
            times = self._operation_times["tool_call"]
            self._append_capped(times, call_time)
            self._metrics.avg_tool_call_time = sum(times) / len(times)

    def update_knowledge_stats(self, doc_count: int, chunk_count: int) -> None:
        """更新知识库统计。"""
        with self._lock:
            self._metrics.document_count = doc_count
            self._metrics.chunk_count = chunk_count

    @staticmethod
    def _append_capped(times: list[float], value: float) -> None:
        """向耗时列表追加数据,超出上限时只保留最近 MAX 条。"""
        times.append(value)
        if len(times) > MAX_RESPONSE_TIMES:
            del times[: len(times) - MAX_RESPONSE_TIMES]

    def get_metrics(self) -> Metrics:
        """获取当前指标快照。"""
        with self._lock:
            return Metrics(
                **{
                    name: list(getattr(self._metrics, name))
                    if name == "response_times"
                    else getattr(self._metrics, name)
                    for name in Metrics.__dataclass_fields__
                }
            )

    def get_metrics_dict(self) -> dict:
        """获取指标字典格式，用于API导出。"""
        with self._lock:
            m = self._metrics
            return {
                "requests": {
                    "total": m.total_requests,
                    "successful": m.successful_requests,
                    "failed": m.failed_requests,
                    "success_rate": (
                        m.successful_requests / m.total_requests
                        if m.total_requests > 0
                        else 0
                    ),
                },
                "response_times": {
                    "avg": m.avg_response_time,
                    "p50": m.p50_response_time,
                    "p95": m.p95_response_time,
                    "p99": m.p99_response_time,
                },
                "vector_search": {
                    "count": m.vector_search_count,
                    "avg_time": m.avg_vector_search_time,
                },
                "llm_calls": {
                    "count": m.llm_call_count,
                    "avg_time": m.avg_llm_call_time,
                    "total_tokens": m.total_tokens,
                },
                "streams": {
                    "count": m.stream_count,
                    "failed": m.stream_failed,
                },
                "quality": {
                    "checks": m.quality_check_count,
                    "insufficient": m.quality_insufficient_count,
                    "retries": m.quality_retry_count,
                    "fallbacks": m.quality_fallback_count,
                    "retry_rate": (
                        m.quality_retry_count / m.quality_check_count
                        if m.quality_check_count > 0
                        else 0
                    ),
                    "fallback_rate": (
                        m.quality_fallback_count / m.quality_check_count
                        if m.quality_check_count > 0
                        else 0
                    ),
                },
                "tools": {
                    "count": m.tool_call_count,
                    "avg_time": m.avg_tool_call_time,
                },
                "knowledge_base": {
                    "documents": m.document_count,
                    "chunks": m.chunk_count,
                },
                "operations": {
                    name: {
                        "count": len(times),
                        "avg_time": sum(times) / len(times) if times else 0.0,
                    }
                    for name, times in self._operation_times.items()
                },
            }

    def to_prometheus(self) -> str:
        """导出 Prometheus 文本格式，便于被 Prometheus 抓取。"""
        with self._lock:
            m = self._metrics
            lines = [
                "# HELP rag_requests_total 总请求数",
                "# TYPE rag_requests_total counter",
                f"rag_requests_total {m.total_requests}",
                f"rag_requests_successful {m.successful_requests}",
                f"rag_requests_failed {m.failed_requests}",
                f"rag_request_success_rate {m.successful_requests / m.total_requests if m.total_requests else 0}",
                "# HELP rag_response_time_avg_seconds 平均响应时间",
                f"rag_response_time_avg_seconds {m.avg_response_time:.6f}",
                f"rag_response_time_p50_seconds {m.p50_response_time:.6f}",
                f"rag_response_time_p95_seconds {m.p95_response_time:.6f}",
                f"rag_response_time_p99_seconds {m.p99_response_time:.6f}",
                f"rag_vector_search_count {m.vector_search_count}",
                f"rag_vector_search_avg_seconds {m.avg_vector_search_time:.6f}",
                f"rag_llm_call_count {m.llm_call_count}",
                f"rag_llm_avg_seconds {m.avg_llm_call_time:.6f}",
                f"rag_llm_total_tokens {m.total_tokens}",
                f"rag_stream_count {m.stream_count}",
                f"rag_stream_failed {m.stream_failed}",
                f"rag_quality_check_count {m.quality_check_count}",
                f"rag_quality_insufficient_count {m.quality_insufficient_count}",
                f"rag_quality_retry_count {m.quality_retry_count}",
                f"rag_quality_fallback_count {m.quality_fallback_count}",
                f"rag_tool_call_count {m.tool_call_count}",
                f"rag_tool_call_avg_seconds {m.avg_tool_call_time:.6f}",
                f"rag_document_count {m.document_count}",
                f"rag_chunk_count {m.chunk_count}",
            ]
            return "\n".join(lines) + "\n"


# 全局监控服务实例
monitoring_service = MonitoringService()


def monitor_performance(
    operation_name: str = "operation",
    count_request: bool = True,
):
    """性能监控装饰器。

    :param operation_name: 操作名称,用于归集耗时
    :param count_request: 是否计入请求量(监控端点自身可传 False 防自污染)
    """

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            with monitoring_service.track_operation(operation_name):
                start_time = time.time()
                try:
                    result = await func(*args, **kwargs)
                    if count_request:
                        monitoring_service.record_request(
                            success=True, response_time=time.time() - start_time
                        )
                    monitoring_service.persist()
                    return result
                except Exception as e:
                    if count_request:
                        monitoring_service.record_request(
                            success=False, response_time=time.time() - start_time
                        )
                    monitoring_service.persist()
                    raise e

        @wraps(func)
        def sync_wrapper(*args, **kwargs):
            with monitoring_service.track_operation(operation_name):
                start_time = time.time()
                try:
                    result = func(*args, **kwargs)
                    if count_request:
                        monitoring_service.record_request(
                            success=True, response_time=time.time() - start_time
                        )
                    monitoring_service.persist()
                    return result
                except Exception as e:
                    if count_request:
                        monitoring_service.record_request(
                            success=False, response_time=time.time() - start_time
                        )
                    monitoring_service.persist()
                    raise e

        # 检测函数是否为协程函数
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        else:
            return sync_wrapper

    return decorator
