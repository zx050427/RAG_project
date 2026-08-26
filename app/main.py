"""FastAPI 应用:企业级 RAG 智能客服 REST API。

启动装配(lifespan):日志 → SQLite(去重表 + LangGraph 检查点)→ Chroma
→ 模型单例 → RagService / KnowledgeService 挂 app.state。
端点一律通过 request.app.state 取依赖,便于测试注入 fake。

运行:uvicorn app.main:app --reload --port 8000
文档:http://127.0.0.1:8000/docs
"""
import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from loguru import logger

from app import __version__
from app.config import get_settings
from app.db import build_session_factory, create_db_engine, init_db
from app.history import (
    build_checkpointer,
    delete_thread,
    get_messages,
    list_thread_ids,
    message_content_to_str,
)
from app.knowledge import (
    KnowledgeService,
    UnsupportedFileTypeError,
    build_splitter,
)
from app.llm import get_chat_model, get_embeddings
from app.logging_setup import setup_logging
from app.rag import RagService
from app.schemas import (
    ChatRequest,
    ChatResponse,
    DeleteResponse,
    DocumentUploadResponse,
    HealthResponse,
    HistoryMessage,
    HistoryResponse,
    SessionListResponse,
)
from app.vector_store import (
    build_vector_store,
    count_documents,
    get_retriever,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动装配。hasattr 守卫:测试先注入 fake 服务后,lifespan 不覆盖。"""
    s = get_settings()
    setup_logging(s.log_dir, s.log_level)
    logger.info(
        "应用启动 data_dir={} sqlite={} chroma={}",
        s.data_dir,
        s.sqlite_path,
        s.chroma_persist_dir,
    )
    if not getattr(app.state, "checkpoint_conn", None):
        app.state.engine = create_db_engine(s.sqlite_path)
        init_db(app.state.engine)
        app.state.session_factory = build_session_factory(app.state.engine)
        app.state.checkpoint_conn, app.state.checkpointer = (
            await build_checkpointer(s.sqlite_path)
        )
        app.state.vector_store = build_vector_store(s, get_embeddings())
        app.state.rag_service = RagService(
            get_chat_model(),
            get_retriever(app.state.vector_store, s.similarity_top_k),
            app.state.checkpointer,
        )
        app.state.knowledge_service = KnowledgeService(
            app.state.vector_store,
            build_splitter(s.chunk_size, s.chunk_overlap, s.separators),
            app.state.session_factory,
            s.max_split_chars,
        )
    yield
    logger.info("应用关闭")
    if getattr(app.state, "checkpoint_conn", None):
        await app.state.checkpoint_conn.close()
    if getattr(app.state, "engine", None):
        app.state.engine.dispose()


app = FastAPI(title="企业级 RAG 智能客服", version=__version__, lifespan=lifespan)


# ---------- 可选 API-Key 中间件 ----------
class ApiKeyMiddleware:
    """纯 ASGI 中间件(避开 BaseHTTPMiddleware 与 SSE 流的兼容坑)。

    settings.api_key 为空时直接放行;非空时校验 X-API-Key 头(/health 免校验)。
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            settings = get_settings()
            if settings.api_key and scope["path"] != "/health":
                headers = dict(scope.get("headers", []))
                provided = headers.get(b"x-api-key", b"").decode("utf-8")
                if provided != settings.api_key:
                    body = json.dumps(
                        {"detail": "无效的 API Key"}, ensure_ascii=False
                    ).encode("utf-8")
                    await send(
                        {
                            "type": "http.response.start",
                            "status": 401,
                            "headers": [
                                (b"content-type", b"application/json; charset=utf-8"),
                                (b"content-length", str(len(body)).encode()),
                            ],
                        }
                    )
                    await send({"type": "http.response.body", "body": body})
                    return
        await self.app(scope, receive, send)


app.add_middleware(ApiKeyMiddleware)


# ---------- 路由 ----------
@app.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    doc_count = None
    try:
        doc_count = count_documents(request.app.state.vector_store)
    except Exception as e:  # 向量库异常不阻塞健康检查
        logger.warning("向量库计数失败: {}", e)
    return HealthResponse(
        status="ok", version=__version__, chroma_documents=doc_count
    )


@app.post("/api/v1/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, request: Request) -> ChatResponse:
    try:
        answer = await request.app.state.rag_service.aanswer(
            req.question, req.session_id
        )
    except Exception as e:
        logger.exception("模型调用失败 session_id={}", req.session_id)
        raise HTTPException(status_code=502, detail=f"模型调用失败: {e}")
    return ChatResponse(answer=answer, session_id=req.session_id)


def _sse(data: dict) -> str:
    """一条 SSE 消息。ensure_ascii=False 保证中文直出。"""
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/api/v1/chat/stream")
async def chat_stream(req: ChatRequest, request: Request) -> StreamingResponse:
    """SSE 流式问答。事件:token / done / error。"""

    async def event_stream():
        try:
            async for chunk in request.app.state.rag_service.astream_answer(
                req.question, req.session_id
            ):
                yield _sse({"event": "token", "data": chunk})
            yield _sse({"event": "done", "session_id": req.session_id})
        except Exception as e:
            logger.exception("流式调用失败 session_id={}", req.session_id)
            yield _sse({"event": "error", "data": f"模型调用失败: {e}"})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/v1/documents", response_model=DocumentUploadResponse)
async def upload_document(
    request: Request, file: UploadFile = File(...)
) -> DocumentUploadResponse:
    content = await file.read()
    if len(content) > get_settings().max_upload_bytes:
        raise HTTPException(status_code=413, detail="文件超过 10MB 大小限制")

    filename = Path(file.filename or "unnamed").name  # 去掉可能的路径前缀
    try:
        result = await request.app.state.knowledge_service.ingest(
            filename, content
        )
    except UnsupportedFileTypeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except UnicodeDecodeError:
        raise HTTPException(
            status_code=400,
            detail="文件编码不是 UTF-8,请将文件另存为 UTF-8 编码后重试",
        )
    except Exception as e:
        logger.exception("文档入库失败 filename={}", filename)
        raise HTTPException(status_code=500, detail=f"文档入库失败: {e}")

    logger.info(
        "文档入库 {} filename={} chunks={}",
        result.status,
        filename,
        result.chunk_count,
    )
    return DocumentUploadResponse(
        filename=filename,
        sha256=result.sha256,
        status=result.status,
        chunk_count=result.chunk_count,
        message=result.message,
    )


@app.get("/api/v1/history", response_model=HistoryResponse)
async def get_history(
    request: Request, session_id: str = "default"
) -> HistoryResponse:
    messages = await get_messages(
        request.app.state.checkpointer, session_id
    )
    return HistoryResponse(
        session_id=session_id,
        messages=[
            HistoryMessage(role=m.type, content=message_content_to_str(m))
            for m in messages
        ],
    )


@app.get("/api/v1/history/sessions", response_model=SessionListResponse)
async def list_sessions(request: Request) -> SessionListResponse:
    return SessionListResponse(
        session_ids=await list_thread_ids(request.app.state.checkpointer)
    )


@app.delete("/api/v1/history/{session_id}", response_model=DeleteResponse)
async def clear_history(session_id: str, request: Request) -> DeleteResponse:
    await delete_thread(request.app.state.checkpointer, session_id)
    return DeleteResponse(status="deleted", session_id=session_id)
