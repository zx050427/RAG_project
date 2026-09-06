"""FastAPI 应用:SupportBrain · Agentic RAG 知识服务 REST API。

启动装配(lifespan):日志 → SQLite(去重表 + LangGraph 检查点)→ Chroma
→ 模型单例 → RagService / KnowledgeService 挂 app.state。
端点一律通过 request.app.state 取依赖,便于测试注入 fake。

运行:uvicorn app.main:app --reload --port 8000
文档:http://127.0.0.1:8000/docs
"""

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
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
    normalize_role,
)
from app.knowledge import (
    KnowledgeService,
    UnsupportedFileTypeError,
    build_parent_resolver,
    build_splitter,
)
from app.llm import get_chat_model, get_embeddings
from app.logging_setup import setup_logging
from app.monitoring import monitoring_service, monitor_performance
from app.quality import QualityChecker
from app.query_rewrite import QueryRewriter
from app.rag import RagService
from app.retrieval import ParentAwareRetriever, build_hybrid_retriever
from app.tools import build_tools
from app.schemas import (
    ChatRequest,
    ChatResponse,
    DeleteResponse,
    DocumentDeleteResponse,
    DocumentInfo,
    DocumentListResponse,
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
        app.state.checkpoint_conn, app.state.checkpointer = await build_checkpointer(
            s.sqlite_path
        )
        app.state.vector_store = build_vector_store(s, get_embeddings())
        app.state.monitoring_service = monitoring_service
        monitoring_service.load(s.data_dir / "metrics.json")
        parent_resolver = build_parent_resolver(app.state.session_factory)
        retriever = (
            build_hybrid_retriever(
                app.state.vector_store,
                vector_k=s.similarity_top_k,
                bm25_k=s.bm25_top_k,
                vector_weight=s.rrf_vector_weight,
                bm25_weight=s.rrf_bm25_weight,
                parent_resolver=parent_resolver,
            )
            if s.hybrid_search_enabled
            else ParentAwareRetriever(
                get_retriever(app.state.vector_store, s.similarity_top_k),
                parent_resolver,
            )
        )
        query_rewriter = QueryRewriter(
            get_chat_model(),
            enabled=s.query_rewrite_enabled,
            timeout=s.query_rewrite_timeout,
            failure_threshold=s.query_rewrite_failure_threshold,
            cooldown=s.query_rewrite_cooldown,
        )
        quality_checker = QualityChecker(
            get_chat_model(),
            enabled=s.quality_check_enabled,
            timeout=s.quality_check_timeout,
        )
        app.state.rag_service = RagService(
            get_chat_model(),
            retriever,
            app.state.checkpointer,
            monitoring_service,
            query_rewriter,
            quality_checker,
            s.quality_max_retries,
            s.fallback_answer,
            build_tools(),
            s.tool_loop_max_iterations,
            s.tool_fallback_answer,
        )
        app.state.knowledge_service = KnowledgeService(
            app.state.vector_store,
            build_splitter(
                s.child_chunk_size,
                s.child_chunk_overlap,
                s.separators,
            ),
            app.state.session_factory,
            s.max_split_chars,
            monitoring=monitoring_service,
            retriever=retriever if s.hybrid_search_enabled else None,
            parent_splitter=build_splitter(
                s.parent_chunk_size,
                s.parent_chunk_overlap,
                s.separators,
            ),
        )
        app.state.knowledge_service.refresh_monitoring_stats()
    yield
    logger.info("应用关闭")
    monitoring_service.persist(force=True)
    if getattr(app.state, "checkpoint_conn", None):
        await app.state.checkpoint_conn.close()
    if getattr(app.state, "engine", None):
        app.state.engine.dispose()


# 接口分组说明(显示在 /docs 顶部分组区域)
_TAGS = [
    {
        "name": "智能问答",
        "description": "基于知识库检索与多轮对话历史生成回答,支持普通与 SSE 流式两种模式。",
    },
    {
        "name": "知识库管理",
        "description": "上传文档入库(TXT/Markdown/PDF/Word),字节级 SHA-256 去重。",
    },
    {
        "name": "会话历史",
        "description": "查询、列举、清空由 LangGraph 检查点持久化的多轮对话历史。",
    },
    {
        "name": "系统",
        "description": "服务健康检查与性能监控(健康检查无需 API-Key)。",
    },
]

CUSTOM_SWAGGER_CSS = """
:root {
  --brand: #5b6cff;
  --brand-2: #9a6bff;
  --dark: #141a33;
  --card-bg: #ffffff;
  --border: #e5e9f5;
  --text: #1f2430;
  --muted: #69708c;
}
body {
  font-family: "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
  background: #f4f6fc;
}
.swagger-ui .topbar {
  background: linear-gradient(135deg, #141a33 0%, #3b4adf 55%, #9a6bff 100%);
  padding: 14px 0;
  box-shadow: 0 4px 20px rgba(20, 26, 51, .25);
}
.swagger-ui .topbar .topbar-wrapper {
  max-width: 1460px;
  margin: 0 auto;
}
.swagger-ui .topbar .topbar-wrapper a { max-width: none; }
.swagger-ui .topbar .topbar-wrapper .link {
  font-size: 22px;
  font-weight: 800;
  color: #fff;
}
.swagger-ui .topbar .download-url-wrapper { display: none; }
.swagger-ui .info {
  background: var(--card-bg);
  border: 1px solid var(--border);
  border-radius: 18px;
  padding: 24px 28px;
  margin: 24px 0;
  box-shadow: 0 12px 32px rgba(31, 36, 48, .06);
}
.swagger-ui .info .title { color: var(--text); font-weight: 800; }
.swagger-ui .info .title small {
  background: linear-gradient(135deg, var(--brand), var(--brand-2));
}
.swagger-ui .info .description { color: #4a5068; line-height: 1.8; }
.swagger-ui .scheme-container {
  background: transparent;
  box-shadow: none;
  margin: 0;
  padding: 12px 0;
}
.swagger-ui .opblock-tag {
  background: var(--card-bg);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 14px 18px !important;
  margin: 12px 0;
  box-shadow: 0 6px 18px rgba(31, 36, 48, .04);
  font-size: 18px;
}
.swagger-ui .opblock-tag:hover { border-color: #b9c2ff; }
.swagger-ui .opblock {
  border-radius: 12px;
  box-shadow: 0 6px 18px rgba(31, 36, 48, .05);
  border: 1px solid transparent;
  margin: 10px 0;
  overflow: hidden;
  transition: transform .12s ease, box-shadow .12s ease;
}
.swagger-ui .opblock:hover {
  transform: translateY(-1px);
  box-shadow: 0 10px 24px rgba(31, 36, 48, .10);
}
.swagger-ui .opblock.opblock-get {
  border-color: var(--brand);
  background: linear-gradient(180deg, #f8f9ff, #fff);
}
.swagger-ui .opblock.opblock-post {
  border-color: #0ca678;
  background: linear-gradient(180deg, #f4fcf9, #fff);
}
.swagger-ui .opblock.opblock-delete {
  border-color: #e05561;
  background: linear-gradient(180deg, #fff5f6, #fff);
}
.swagger-ui .opblock .opblock-summary-method { border-radius: 8px; font-weight: 700; }
.swagger-ui .opblock-summary { padding: 12px 14px; }
.swagger-ui .opblock-summary-operation-id { color: var(--muted); }
.swagger-ui .btn { border-radius: 10px; font-weight: 600; }
.swagger-ui .btn.execute {
  background: linear-gradient(135deg, var(--brand), var(--brand-2));
  border-color: transparent;
  box-shadow: 0 6px 14px rgba(91, 108, 255, .25);
}
.swagger-ui .btn.execute:disabled { background: #b9bfe8; box-shadow: none; }
.swagger-ui .btn.cancel,
.swagger-ui .btn.authorize { border-color: #c7cdf0; color: #3b4adf; }
.swagger-ui table.model tbody tr td,
.swagger-ui .model-box,
.swagger-ui .model { background: #f8f9ff; }
.swagger-ui .model-box { border-radius: 10px; }
.swagger-ui code,
.swagger-ui .model { font-family: "Cascadia Code", Consolas, monospace; }
.swagger-ui .highlight-code,
.swagger-ui .microlight {
  background: var(--dark) !important;
  color: #e6e8f5;
  border-radius: 10px;
}
.swagger-ui .response-col_description .markdown,
.swagger-ui .parameter__name { font-size: 13px; }
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-thumb { background: #b9c2ff; border-radius: 8px; }
::-webkit-scrollbar-track { background: transparent; }
@media (max-width: 900px) {
  .swagger-ui .info { padding: 18px; }
}
"""

app = FastAPI(
    title="SupportBrain API",
    description=(
        "基于 **LangChain 1.x + LangGraph** 的 Agentic RAG 知识服务中台。\n\n"
        "- 大模型:`deepseek-v4-flash`(DeepSeek OpenAI 兼容端点)\n"
        "- 向量库:Chroma + `text-embedding-v4`\n"
        "- 检索:向量检索 + BM25 关键词混合检索\n"
        "- 监控:请求耗时/成功率 + 检索耗时 + LLM Token + 知识库统计\n"
        "- 对话记忆:LangGraph 检查点(SQLite),多轮自动恢复\n"
        "\n"
        "若在 `.env` 中配置了 `API_KEY`,除 `/health` 外的接口均需携带 "
        "`X-API-Key` 请求头。"
    ),
    version=__version__,
    lifespan=lifespan,
    openapi_tags=_TAGS,
    swagger_ui_parameters={
        "docExpansion": "list",  # 接口默认展开成列表
        "defaultModelsExpandDepth": -1,  # 收起底部英文 Schemas 区,模型说明随接口展示
        "tryItOutEnabled": True,  # 默认进入"试运行"模式
        "persistAuthorization": True,  # 记住已填的授权信息
        "displayRequestDuration": True,  # 显示请求耗时
        "filter": True,  # 顶部接口搜索框
        "deepLinking": True,  # 支持 URL 直达某个接口
        "customCss": CUSTOM_SWAGGER_CSS,
    },
)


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
            if settings.api_key and scope["path"] not in ("/health", "/metrics"):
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


# ---------- 中文 422 校验错误处理器 ----------
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """把 FastAPI 默认的英文校验错误转为中文,方便前端展示。"""
    errors = []
    for err in exc.errors():
        loc = " → ".join(str(p) for p in err["loc"] if p not in ("body", "query"))
        msg = _validation_msg(err)
        errors.append({"字段": loc or "请求体", "错误": msg})
    return JSONResponse(
        status_code=422,
        content={"detail": "请求参数校验失败", "errors": errors},
    )


_VALIDATION_MSG_MAP: dict[str, str] = {
    "missing": "缺少必填参数",
    "string_too_short": "字符串长度不足",
    "string_too_long": "字符串过长",
    "string_pattern_mismatch": "格式不合法",
    "type_error.integer": "应为整数",
    "type_error.str": "应为字符串",
    "type_error.float": "应为数字",
    "type_error.list": "应为列表",
    "value_error": "取值不合法",
    "too_short": "长度不足",
    "too_long": "长度过长",
    "json_invalid": "JSON 格式错误",
}


def _validation_msg(err: dict) -> str:
    """把 pydantic 校验错误映射为中文。"""
    etype = err.get("type", "")
    ctx = err.get("ctx", {})
    if etype in _VALIDATION_MSG_MAP:
        base = _VALIDATION_MSG_MAP[etype]
    elif etype.startswith("type_error"):
        base = "参数类型错误"
    else:
        base = err.get("msg", "校验失败")
    # 附加上下文信息(如 min/max 值)
    if "min_length" in ctx:
        base += f",最小长度 {ctx['min_length']}"
    if "max_length" in ctx:
        base += f",最大长度 {ctx['max_length']}"
    if "pattern" in ctx:
        base += f",需匹配 {ctx['pattern']}"
    return base


# ---------- 路由 ----------
@app.get(
    "/health",
    tags=["系统"],
    summary="健康检查",
    description="返回服务运行状态、版本号与向量库当前文档块数。此接口无需 API-Key。",
    responses={200: {"description": "服务运行正常"}},
)
@monitor_performance("health")
async def health(request: Request) -> HealthResponse:
    doc_count = None
    try:
        doc_count = count_documents(request.app.state.vector_store)
    except Exception as e:  # 向量库异常不阻塞健康检查
        logger.warning("向量库计数失败: {}", e)
    return HealthResponse(status="ok", version=__version__, chroma_documents=doc_count)


@app.post(
    "/api/v1/chat",
    tags=["智能问答"],
    summary="非流式问答",
    description="提交问题,等待完整回答返回。对话历史按 `session_id` 自动读取并持久化。",
    responses={
        200: {"description": "回答成功"},
        422: {"description": "请求参数校验失败(如 question 为空、session_id 格式非法)"},
        502: {"description": "大模型调用失败"},
    },
)
@monitor_performance("chat")
async def chat(req: ChatRequest, request: Request) -> ChatResponse:
    try:
        answer = await request.app.state.rag_service.aanswer(
            req.question, req.session_id
        )
        sources = await request.app.state.rag_service.aget_sources(req.session_id)
    except Exception as e:
        logger.exception("模型调用失败 session_id={}", req.session_id)
        raise HTTPException(status_code=502, detail=f"模型调用失败: {e}")
    return ChatResponse(answer=answer, session_id=req.session_id, sources=sources)


def _sse(data: dict) -> str:
    """一条 SSE 消息。ensure_ascii=False 保证中文直出。"""
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post(
    "/api/v1/chat/stream",
    tags=["智能问答"],
    summary="流式问答(SSE)",
    description=(
        "以 Server-Sent Events 流式返回回答,逐 token 推送,适合前端打字机效果。\n\n"
        '事件格式:`data: {"event": "token" | "done" | "error", ...}`'
    ),
    responses={
        200: {
            "description": "SSE 事件流(token=回答片段,done=结束,error=调用失败)",
            "content": {"text/event-stream": {}},
        },
        422: {"description": "请求参数校验失败"},
    },
)
@monitor_performance("chat_stream")
async def chat_stream(req: ChatRequest, request: Request) -> StreamingResponse:
    async def event_stream():
        # 记录真实流式传输总时长(区别于路由装饰器只记录响应建立耗时)
        start_time = time.perf_counter()
        success = True
        try:
            async for event in request.app.state.rag_service.astream_tool_events(
                req.question, req.session_id
            ):
                yield _sse(event)
            sources = await request.app.state.rag_service.aget_sources(
                req.session_id
            )
            yield _sse(
                {
                    "event": "done",
                    "session_id": req.session_id,
                    "sources": sources,
                }
            )
        except Exception as e:
            success = False
            logger.exception("流式调用失败 session_id={}", req.session_id)
            yield _sse({"event": "error", "data": f"模型调用失败: {e}"})
        finally:
            monitoring_service.record_stream(
                stream_time=time.perf_counter() - start_time,
                success=success,
            )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post(
    "/api/v1/documents",
    tags=["知识库管理"],
    summary="上传文档入库",
    description=(
        "上传知识库文档,自动解析、切分、向量化后写入 Chroma。\n\n"
        "- 支持格式:TXT、Markdown、PDF、Word(docx)\n"
        "- 去重:按文件内容的 SHA-256 指纹,重复上传直接跳过\n"
        "- 大小上限:10MB;文本须为 UTF-8 编码"
    ),
    responses={
        200: {"description": "入库成功(created)或内容已存在被跳过(duplicate)"},
        400: {"description": "不支持的文件类型,或文件不是 UTF-8 编码"},
        413: {"description": "文件超过 10MB 大小限制"},
        500: {"description": "解析或向量化失败"},
    },
)
@monitor_performance("upload_document")
async def upload_document(
    request: Request, file: UploadFile = File(...)
) -> DocumentUploadResponse:
    content = await file.read()
    if len(content) > get_settings().max_upload_bytes:
        raise HTTPException(status_code=413, detail="文件超过 10MB 大小限制")

    filename = Path(file.filename or "unnamed").name  # 去掉可能的路径前缀
    try:
        result = await request.app.state.knowledge_service.ingest(filename, content)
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


@app.get(
    "/api/v1/documents",
    tags=["知识库管理"],
    summary="文档清单",
    description="返回已入库文档的列表(含文件名、SHA-256 指纹、分块数、入库时间)。",
    responses={200: {"description": "查询成功"}},
)
@monitor_performance("list_documents")
async def list_documents(request: Request) -> DocumentListResponse:
    docs = request.app.state.knowledge_service.list_documents()
    return DocumentListResponse(total=len(docs), documents=docs)


@app.delete(
    "/api/v1/documents/{sha256}",
    tags=["知识库管理"],
    summary="删除文档",
    description="按 SHA-256 指纹删除文档:先删向量库分块,再删去重记录。",
    responses={
        200: {"description": "删除成功"},
        404: {"description": "该 SHA-256 对应的文档不存在"},
    },
)
@monitor_performance("delete_document")
async def delete_document(sha256: str, request: Request) -> DocumentDeleteResponse:
    deleted = request.app.state.knowledge_service.delete_document(sha256)
    if not deleted:
        raise HTTPException(status_code=404, detail="文档不存在")
    return DocumentDeleteResponse(status="deleted", sha256=sha256)


@app.get(
    "/api/v1/history",
    tags=["会话历史"],
    summary="查询会话历史",
    description="返回指定会话的完整消息流(按时间顺序,含用户提问与助手回答)。",
    responses={
        200: {"description": "查询成功;会话不存在时 messages 为空数组"},
    },
)
@monitor_performance("get_history")
async def get_history(
    request: Request,
    session_id: str = Query(
        "default",
        description="会话ID,不传默认查询 default 会话",
        examples=["user_001"],
    ),
) -> HistoryResponse:
    messages = await get_messages(request.app.state.checkpointer, session_id)
    history_messages = [
        HistoryMessage(role=normalize_role(m.type), content=message_content_to_str(m))
        for m in messages
    ]
    # LangGraph 若在 generate 节点失败,会把用户消息写入检查点但不会写入 AI 消息。
    # 为避免前端出现“只有用户消息”的历史,这里补一条明确的失败提示。
    if history_messages and (
        history_messages[-1].role == "user" or not history_messages[-1].content.strip()
    ):
        history_messages.append(
            HistoryMessage(
                role="assistant",
                content="⚠️ AI 回复失败或未生成，请重新提问",
            )
        )
    return HistoryResponse(
        session_id=session_id,
        messages=history_messages,
    )


@app.get(
    "/api/v1/history/sessions",
    tags=["会话历史"],
    summary="会话列表",
    description="返回所有存在对话记录的会话ID,最近活跃的在前。",
    responses={200: {"description": "查询成功"}},
)
@monitor_performance("list_sessions")
async def list_sessions(request: Request) -> SessionListResponse:
    return SessionListResponse(
        session_ids=await list_thread_ids(request.app.state.checkpointer)
    )


@app.delete(
    "/api/v1/history/{session_id}",
    tags=["会话历史"],
    summary="清空会话历史",
    description="删除指定会话的全部对话记录(检查点)。",
    responses={
        200: {"description": "清空成功"},
        422: {"description": "会话ID格式非法"},
    },
)
@monitor_performance("clear_history")
async def clear_history(session_id: str, request: Request) -> DeleteResponse:
    await delete_thread(request.app.state.checkpointer, session_id)
    return DeleteResponse(status="deleted", session_id=session_id)


@app.get(
    "/api/v1/monitoring/metrics",
    tags=["系统"],
    summary="性能监控指标(JSON)",
    description="返回请求量、响应时间、向量检索耗时、LLM 耗时与 Token、知识库文档/分块统计。",
    responses={200: {"description": "监控指标 JSON"}},
)
@monitor_performance("metrics_json", count_request=False)
async def get_metrics() -> dict:
    return monitoring_service.get_metrics_dict()


@app.get(
    "/metrics",
    tags=["系统"],
    summary="Prometheus 指标",
    description="以 Prometheus 文本格式导出指标，供 Prometheus 抓取。此接口无需 API-Key。",
    responses={200: {"description": "Prometheus 文本格式指标"}},
)
@monitor_performance("metrics_prometheus", count_request=False)
async def get_prometheus_metrics() -> PlainTextResponse:
    return PlainTextResponse(
        monitoring_service.to_prometheus(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )
