"""监控服务测试:指标记录、导出、重置(全离线)。"""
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
    assert data["knowledge_base"] == {"documents": 2, "chunks": 30}

    text = svc.to_prometheus()
    assert "rag_llm_total_tokens 120" in text
    assert "rag_document_count 2" in text


def test_reset_clears_metrics():
    svc = MonitoringService()
    svc.record_request(success=True, response_time=0.1)
    svc.reset()
    assert svc.get_metrics_dict()["requests"]["total"] == 0
