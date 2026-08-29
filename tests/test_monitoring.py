"""监控服务测试:指标记录、导出、重置(全离线)。"""
import json

from app.monitoring import MonitoringService


def test_metrics_record_and_prometheus():
    svc = MonitoringService()
    svc.record_request(success=True, response_time=0.1)
    svc.record_vector_search(search_time=0.02)
    svc.record_llm_call(call_time=0.5, tokens=120)
    svc.update_knowledge_stats(doc_count=2, chunk_count=30)

    data = svc.get_metrics_dict()
    assert data["requests"]["total"] == 1
    assert data["requests"]["success_rate"] == 1.0
    assert data["vector_search"]["count"] == 1
    assert data["llm_calls"]["total_tokens"] == 120
    assert data["streams"] == {"count": 0, "failed": 0}
    assert data["knowledge_base"] == {"documents": 2, "chunks": 30}

    text = svc.to_prometheus()
    assert "rag_llm_total_tokens 120" in text
    assert "rag_document_count 2" in text


def test_reset_clears_metrics():
    svc = MonitoringService()
    svc.record_request(success=True, response_time=0.1)
    svc.reset()
    assert svc.get_metrics_dict()["requests"]["total"] == 0


def test_metrics_persist_across_restart(tmp_path):
    path = tmp_path / "metrics.json"

    first = MonitoringService()
    first.load(path)
    first.record_request(success=True, response_time=0.1)
    first.record_llm_call(call_time=0.2, tokens=10)
    first.persist()

    restored = MonitoringService()
    restored.load(path)
    data = restored.get_metrics_dict()
    assert data["requests"]["total"] == 1
    assert data["llm_calls"]["total_tokens"] == 10


def test_stream_metrics_recorded():
    svc = MonitoringService()
    svc.record_stream(stream_time=2.5, success=True)
    svc.record_stream(stream_time=1.0, success=False)
    data = svc.get_metrics_dict()
    assert data["streams"] == {"count": 2, "failed": 1}
    assert data["operations"]["chat_stream_total"]["count"] == 2
    assert "rag_stream_failed 1" in svc.to_prometheus()


def test_response_times_are_capped():
    svc = MonitoringService()
    for _ in range(1010):
        svc.record_request(success=True, response_time=0.01)
    assert len(svc.get_metrics().response_times) == 1000


def test_load_old_format_without_stream_fields(tmp_path):
    path = tmp_path / "metrics.json"
    path.write_text(
        json.dumps({"metrics": {"total_requests": 3, "successful_requests": 3}}),
        encoding="utf-8",
    )
    svc = MonitoringService()
    svc.load(path)
    data = svc.get_metrics_dict()
    assert data["requests"]["total"] == 3
    assert data["streams"] == {"count": 0, "failed": 0}
