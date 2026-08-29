"""性能监控模块:提供RAG系统的关键指标监控。

简历亮点:
- 实现了完整的性能监控体系
- 支持实时指标采集和导出
- 可与Prometheus/Grafana集成
"""
import asyncio
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import wraps
from typing import Callable

from loguru import logger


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

    def reset(self) -> None:
        """清空全部指标(测试或重新计费周期使用)。"""
        self._metrics = Metrics()
        self._operation_times.clear()

    @contextmanager
    def track_operation(self, operation_name: str):
        """追踪操作耗时上下文管理器。"""
        start_time = time.time()
        try:
            yield
        finally:
            elapsed = time.time() - start_time
            self._operation_times[operation_name].append(elapsed)
            logger.debug(f"{operation_name} 耗时: {elapsed:.3f}s")

    def record_request(self, success: bool = True, response_time: float = 0.0) -> None:
        """记录请求指标。"""
        self._metrics.total_requests += 1
        if success:
            self._metrics.successful_requests += 1
        else:
            self._metrics.failed_requests += 1

        if response_time > 0:
            self._metrics.response_times.append(response_time)
            self._metrics.calculate_percentiles()

    def record_vector_search(self, search_time: float) -> None:
        """记录向量检索耗时。"""
        self._metrics.vector_search_count += 1
        times = self._operation_times["vector_search"]
        times.append(search_time)
        self._metrics.avg_vector_search_time = sum(times) / len(times)

    def record_llm_call(self, call_time: float, tokens: int = 0) -> None:
        """记录大模型调用耗时和token数。"""
        self._metrics.llm_call_count += 1
        times = self._operation_times["llm_call"]
        times.append(call_time)
        self._metrics.avg_llm_call_time = sum(times) / len(times)
        self._metrics.total_tokens += tokens

    def update_knowledge_stats(self, doc_count: int, chunk_count: int) -> None:
        """更新知识库统计。"""
        self._metrics.document_count = doc_count
        self._metrics.chunk_count = chunk_count

    def get_metrics(self) -> Metrics:
        """获取当前指标快照。"""
        return self._metrics

    def get_metrics_dict(self) -> dict:
        """获取指标字典格式，用于API导出。"""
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
            f"rag_document_count {m.document_count}",
            f"rag_chunk_count {m.chunk_count}",
        ]
        return "\n".join(lines) + "\n"


# 全局监控服务实例
monitoring_service = MonitoringService()


def monitor_performance(operation_name: str = "operation"):
    """性能监控装饰器。"""

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            with monitoring_service.track_operation(operation_name):
                start_time = time.time()
                try:
                    result = await func(*args, **kwargs)
                    monitoring_service.record_request(
                        success=True, response_time=time.time() - start_time
                    )
                    return result
                except Exception as e:
                    monitoring_service.record_request(
                        success=False, response_time=time.time() - start_time
                    )
                    raise e

        @wraps(func)
        def sync_wrapper(*args, **kwargs):
            with monitoring_service.track_operation(operation_name):
                start_time = time.time()
                try:
                    result = func(*args, **kwargs)
                    monitoring_service.record_request(
                        success=True, response_time=time.time() - start_time
                    )
                    return result
                except Exception as e:
                    monitoring_service.record_request(
                        success=False, response_time=time.time() - start_time
                    )
                    raise e

        # 检测函数是否为协程函数
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        else:
            return sync_wrapper

    return decorator
