# 企业级 RAG 智能客服

基于 **LangChain 1.x**(langchain-core 1.6 / langchain-openai 1.6 / langchain-chroma 1.1)
与 **LangGraph 1.2**(官方推荐的持久化方案)构建的企业级 RAG(检索增强生成)应用。

- **LLM**: 通义千问 `qwen3-plus`,经阿里云百炼 **OpenAI 兼容端点** 接入(已替换停维护的
  `langchain-community` 的 `ChatTongyi` / `DashScopeEmbeddings`)
- **多轮对话**: LangGraph StateGraph + SQLite 检查点(checkpointer)持久化,
  替代已废弃的 `RunnableWithMessageHistory`
- **向量库**: Chroma(本地持久化),嵌入模型 `text-embedding-v4`
- **后端**: FastAPI(全异步 REST API + SSE 流式)
- **前端**: Streamlit(前后端分离,通过 HTTP 调用 API)
- **数据**: SQLite 存 LangGraph 检查点(对话历史)与文档去重记录(SHA-256)

## 架构

```
┌─────────────┐  HTTP/SSE   ┌───────────────────────────────────┐
│  ui/app.py  │ ──────────► │  app/main.py (FastAPI)            │
│  (Streamlit)│             │  ├─ /api/v1/chat(流式)             │
└─────────────┘             │  ├─ /api/v1/documents(上传)        │
                            │  ├─ /api/v1/history(历史)          │
                            │  └─ /health                       │
                            │      │                            │
                            │  app/rag.py  LangGraph 状态图      │
                            │  START → retrieve → generate → END│
                            │  ├─ retriever ← Chroma            │
                            │  ├─ checkpointer ← SQLite(历史)   │
                            │  └─ qwen3-plus ← DashScope         │
                            └───────────────────────────────────┘
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置密钥

复制 `.env.example` 为 `.env`,填入你的百炼 API Key
(创建地址: https://bailian.console.aliyun.com/ ):

```
DASHSCOPE_API_KEY=sk-你的密钥
```

可选:`API_KEY=xxx` 启用 API 访问控制(所有请求需带 `X-API-Key` 头)。

### 3. 启动后端

```bash
python -m uvicorn app.main:app --reload --port 8000
```

- 接口文档(Swagger): http://127.0.0.1:8000/docs
- 健康检查: `curl http://127.0.0.1:8000/health`

### 4. 启动前端

```bash
cd ui
streamlit run app.py
```

## API 一览

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 健康检查(含向量库文档计数) |
| POST | `/api/v1/chat` | 非流式问答 |
| POST | `/api/v1/chat/stream` | SSE 流式问答(`token`/`done`/`error` 事件,`done` 含引用来源) |
| POST | `/api/v1/documents` | 上传文档入库(txt/md/pdf/docx,SHA-256 去重) |
| GET | `/api/v1/documents` | 文档清单(文件名、SHA-256、分块数、入库时间) |
| DELETE | `/api/v1/documents/{sha256}` | 删除文档(向量 + 去重记录) |
| GET | `/api/v1/history?session_id=` | 查询会话历史 |
| GET | `/api/v1/history/sessions` | 会话列表(最近活跃优先) |
| DELETE | `/api/v1/history/{session_id}` | 清空会话历史 |

curl 示例:

```bash
# 上传知识库文档
curl -X POST http://127.0.0.1:8000/api/v1/documents -F "file=@assets/洗涤养护.txt"

# 问答
curl -X POST http://127.0.0.1:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"question":"如何保养衣物?","session_id":"user_001"}'

# 流式问答
curl -N -X POST http://127.0.0.1:8000/api/v1/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"question":"如何保养衣物?","session_id":"user_001"}'
```

## 企业级特性

- **配置管理**: pydantic-settings + `.env`,密钥不入库,路径锚定项目根(不随 cwd 漂移)
- **日志**: loguru 结构化日志,控制台彩色 + `logs/` 按天滚动(10MB/保留7天),统一接管
  uvicorn/chromadb/httpx 日志
- **重试**: 模型调用走 openai SDK 内置指数退避;向量库写入 tenacity 重试(3 次)
- **去重**: 文档字节级 SHA-256 存 `document_hashes` 表,确定性 ID 保证幂等
- **历史**: LangGraph 检查点(SQLite)全链路持久化,多轮对话自动恢复;
  无旧版"整文件重写"的损坏风险,断点续聊开箱即用
- **多格式**: TXT / Markdown / PDF(pypdf)/ Word(python-docx),注册表式扩展
- **异步**: 全链路 async(ChatOpenAI 真异步 + AsyncSqliteSaver),SSE 多路并发不阻塞
- **安全**: 可选 X-API-Key 中间件(纯 ASGI,兼容流式),上传 10MB 上限
- **测试**: pytest 全离线(FakeEmbeddings / FakeListChatModel),33 项测试不烧 API 额度

## 学习指南

想完全看懂整个项目?按顺序读 [docs/学习指南.md](docs/学习指南.md):
心智模型 → 8 步阅读顺序 → 核心概念速查 → 8 个动手实验 → 踩坑复盘 → 自测题。

## 运行测试

```bash
python -m pytest -v
```

## 目录结构

```
app/            # 后端:config/db/schemas/llm/vector_store/history/knowledge/rag/main
ui/app.py       # Streamlit 前端
tests/          # pytest(全离线)
legacy/         # 旧版代码存档(依赖已停维护的 langchain-community,仅作对照)
assets/         # 样例知识库文档
data/           # 运行时生成:chroma_db/ + chat_history.db(gitignore)
logs/           # 运行时日志(gitignore)
```

## 扩展方向

- 向量库换 Milvus / PGVector(langchain-milvus / langchain-postgres 均可平替)
- 多用户并发:检查点换 `langgraph-checkpoint-postgres`,开启 WAL
- 部署到 Nginx 时 SSE 加心跳(定时 `yield ": ping\n\n"`)或换 sse-starlette
- 旧版历史文件(`./chat_history/*.json`)如需迁移,可写一次性脚本导入检查点库
