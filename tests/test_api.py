"""FastAPI 接口测试:注入 fake 服务,全离线。

用 httpx.ASGITransport 让应用运行在测试自身的事件循环中,
避免 aiosqlite 检查点连接跨事件循环(TestClient 门户线程)的问题。
"""
import json

import httpx
import pytest
import pytest_asyncio

import app.main as main_mod
from app.history import build_checkpointer
from app.knowledge import KnowledgeService, build_splitter
from app.monitoring import monitoring_service
from app.rag import RagService

STATE_ATTRS = (
    "engine",
    "session_factory",
    "checkpoint_conn",
    "checkpointer",
    "vector_store",
    "rag_service",
    "knowledge_service",
    "monitoring_service",
)


@pytest_asyncio.fixture
async def api_client(
    monkeypatch, tmp_settings, session_factory, vector_store, fake_model
):
    """fake 服务注入 app.state,应用跑在测试自身的事件循环里。"""
    monkeypatch.setattr(main_mod, "get_settings", lambda: tmp_settings)
    monitoring_service.reset()

    conn, checkpointer = await build_checkpointer(tmp_settings.sqlite_path)

    state = main_mod.app.state
    state.engine = session_factory.kw["bind"]
    state.session_factory = session_factory
    state.checkpoint_conn = conn
    state.checkpointer = checkpointer
    state.vector_store = vector_store
    state.rag_service = RagService(
        fake_model,
        vector_store.as_retriever(search_kwargs={"k": 1}),
        checkpointer,
    )
    state.knowledge_service = KnowledgeService(
        vector_store,
        build_splitter(
            tmp_settings.chunk_size,
            tmp_settings.chunk_overlap,
            tmp_settings.separators,
        ),
        session_factory,
        tmp_settings.max_split_chars,
    )

    transport = httpx.ASGITransport(app=main_mod.app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        yield client

    await conn.close()
    for attr in STATE_ATTRS:
        if hasattr(state, attr):
            delattr(state, attr)
    monitoring_service.reset()


async def test_health(api_client):
    resp = await api_client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["version"] == "1.0.0"
    assert isinstance(body["chroma_documents"], int)


async def test_chat(api_client):
    resp = await api_client.post(
        "/api/v1/chat",
        json={"question": "我的身高180,尺码推荐", "session_id": "user_001"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "测试回答"
    assert body["session_id"] == "user_001"
    assert isinstance(body["sources"], list)


async def test_chat_stream_sse(api_client):
    tokens, events, done_sources = [], [], None
    async with api_client.stream(
        "POST",
        "/api/v1/chat/stream",
        json={"question": "如何保养衣物?", "session_id": "user_001"},
    ) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            payload = json.loads(line[6:])
            events.append(payload["event"])
            if payload["event"] == "token":
                tokens.append(payload["data"])
            elif payload["event"] == "done":
                done_sources = payload.get("sources", [])

    assert "done" in events
    assert "".join(tokens) == "测试回答"
    assert isinstance(done_sources, list)


async def test_upload_created_then_duplicate(api_client):
    files = {"file": ("测试.txt", "知识库文档内容".encode("utf-8"), "text/plain")}
    first = await api_client.post("/api/v1/documents", files=files)
    assert first.status_code == 200
    assert first.json()["status"] == "created"

    second = await api_client.post("/api/v1/documents", files=files)
    assert second.status_code == 200
    assert second.json()["status"] == "duplicate"


async def test_upload_unsupported_type(api_client):
    files = {"file": ("数据.xyz", b"whatever", "application/octet-stream")}
    resp = await api_client.post("/api/v1/documents", files=files)
    assert resp.status_code == 400


async def test_history_flow(api_client):
    # 先产生一轮对话
    await api_client.post(
        "/api/v1/chat",
        json={"question": "我之前问了什么", "session_id": "user_001"},
    )

    resp = await api_client.get(
        "/api/v1/history", params={"session_id": "user_001"}
    )
    assert resp.status_code == 200
    messages = resp.json()["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant"]

    sessions = (await api_client.get("/api/v1/history/sessions")).json()[
        "session_ids"
    ]
    assert "user_001" in sessions

    deleted = await api_client.delete("/api/v1/history/user_001")
    assert deleted.json()["status"] == "deleted"

    after = await api_client.get(
        "/api/v1/history", params={"session_id": "user_001"}
    )
    assert after.json()["messages"] == []


async def test_api_key_middleware(api_client, tmp_settings, monkeypatch):
    # 开启 API-Key 校验
    locked = tmp_settings.model_copy(update={"api_key": "secret-key"})
    monkeypatch.setattr(main_mod, "get_settings", lambda: locked)

    assert (await api_client.get("/health")).status_code == 200  # 健康检查免校验
    resp = await api_client.post(
        "/api/v1/chat",
        json={"question": "你好", "session_id": "s"},
    )
    assert resp.status_code == 401

    ok = await api_client.post(
        "/api/v1/chat",
        json={"question": "你好", "session_id": "s"},
        headers={"X-API-Key": "secret-key"},
    )
    assert ok.status_code == 200


async def test_documents_list_and_delete(api_client):
    # 入库
    files = {"file": ("测试.txt", "知识库文档内容".encode("utf-8"), "text/plain")}
    resp = await api_client.post("/api/v1/documents", files=files)
    sha = resp.json()["sha256"]

    # 清单
    docs = (await api_client.get("/api/v1/documents")).json()
    assert docs["total"] == 1
    assert docs["documents"][0]["filename"] == "测试.txt"

    # 删除
    deleted = await api_client.delete(f"/api/v1/documents/{sha}")
    assert deleted.json()["status"] == "deleted"

    # 删除后清单为空
    after = (await api_client.get("/api/v1/documents")).json()
    assert after["total"] == 0

    # 重复删除返回 404
    assert (await api_client.delete(f"/api/v1/documents/{sha}")).status_code == 404


async def test_validation_422_chinese(api_client):
    resp = await api_client.post(
        "/api/v1/chat",
        json={"question": "", "session_id": "user_001"},
    )
    assert resp.status_code == 422
    body = resp.json()
    assert "校验失败" in body["detail"] or body["errors"]
    assert any("长度" in e["错误"] for e in body.get("errors", []))


async def test_metrics_endpoints(api_client):
    json_resp = await api_client.get("/api/v1/monitoring/metrics")
    assert json_resp.status_code == 200
    body = json_resp.json()
    assert "requests" in body
    assert "vector_search" in body
    assert "llm_calls" in body
    assert "streams" in body
    assert "knowledge_base" in body

    # 监控接口自身不应污染请求统计
    first_total = body["requests"]["total"]
    second = await api_client.get("/api/v1/monitoring/metrics")
    assert second.json()["requests"]["total"] == first_total

    prom_resp = await api_client.get("/metrics")
    assert prom_resp.status_code == 200
    assert "rag_requests_total" in prom_resp.text


def test_lifespan_smoke(monkeypatch, tmp_settings, tmp_path):
    """用 TestClient 验证 lifespan 真实装配路径(只构造,不发起模型网络调用)。"""
    from fastapi.testclient import TestClient

    monkeypatch.setattr(main_mod, "get_settings", lambda: tmp_settings)
    with TestClient(main_mod.app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

        # 历史接口走真实装配的检查点(空库)
        history = client.get(
            "/api/v1/history", params={"session_id": "nonexist"}
        )
        assert history.json()["messages"] == []
