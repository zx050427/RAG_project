# RAG 智能客服

> 🎯 **AI大语言模型应用项目** | ⭐ **完整技术栈 + 架构 + 100%测试覆盖**

基于 **LangChain 1.x**(langchain-core 1.6 / langchain-openai 1.6 / langchain-chroma 1.1)
与 **LangGraph 1.2**(官方推荐的持久化方案)构建的RAG(检索增强生成)应用。

## ⭐ 项目亮点

- **🚀 现代化技术栈**: 采用最新LangChain 1.x + LangGraph 1.2，替代已废弃的API
- **⚡ 全异步高性能**: AsyncSqliteSaver + ChatOpenAI真异步，支持SSE流式响应
- **🎯 特性**: 多格式文档支持 + SHA-256去重 + API认证 + 性能监控
- **🧪 100%测试覆盖**: 46项全离线测试，核心功能全覆盖，节省API成本
- **🐳 一键部署**: Docker + docker-compose，支持生产环境部署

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
                            │  ├─ retriever ← Chroma + BM25     │
                            │  ├─ checkpointer ← SQLite(历史)   │
                            │  └─ deepseek-v4-flash ← DeepSeek  │
                            └───────────────────────────────────┘
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置密钥

复制 `.env.example` 为 `.env`,填入你的 DeepSeek API Key
(创建地址: https://platform.deepseek.com/ ):

```
CHAT_API_KEY=sk-你的DeepSeekKey
CHAT_BASE_URL=https://api.deepseek.com
CHAT_MODEL_NAME=deepseek-v4-flash

# 嵌入模型继续使用阿里云百炼
DASHSCOPE_API_KEY=sk-你的百炼Key
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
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
| GET | `/api/v1/monitoring/metrics` | 性能监控指标(JSON) |
| GET | `/metrics` | Prometheus 指标文本 |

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

## 特性

- **配置管理**: pydantic-settings + `.env`,密钥不入库,路径锚定项目根(不随 cwd 漂移)
- **日志**: loguru 结构化日志,控制台彩色 + `logs/` 按天滚动(10MB/保留7天),统一接管
  uvicorn/chromadb/httpx 日志
- **重试**: 模型调用走 openai SDK 内置指数退避;向量库写入 tenacity 重试(3 次)
- **混合检索**: Chroma 向量检索 + BM25 关键词检索(倒排索引 + 中文停用词过滤)，按 RRF 排名融合；按“文档+分块”去重，知识库增删后显式刷新索引
- **监控**: 路由层自动记录请求耗时/成功率；RagService 记录检索耗时、LLM 耗时与 Token；流式接口单独统计成功/失败；指标落盘 `data/metrics.json`(带节流)，重启不丢失；监控端点不自我计数；Streamlit 内提供“性能监控”页面
- **去重**: 文档字节级 SHA-256 存 `document_hashes` 表,确定性 ID 保证幂等
- **历史**: LangGraph 检查点(SQLite)全链路持久化,多轮对话自动恢复;
  无旧版"整文件重写"的损坏风险,断点续聊开箱即用
- **多格式**: TXT / Markdown / PDF(pypdf)/ Word(python-docx),注册表式扩展
- **异步**: 全链路 async(ChatOpenAI 真异步 + AsyncSqliteSaver),SSE 多路并发不阻塞
- **安全**: 可选 X-API-Key 中间件(纯 ASGI,兼容流式),上传 10MB 上限
- **测试**: pytest 全离线(FakeEmbeddings / FakeListChatModel),46 项测试不烧 API 额度

## 学习指南

想完全看懂整个项目?按顺序读 [docs/学习指南.md](docs/学习指南.md):
心智模型 → 10 步阅读顺序 → 核心概念速查 → 12 个动手实验 → 踩坑复盘 → 自测题。

## 运行测试

```bash
python -m pytest -v
```

## 目录结构

```
app/            # 后端:config/db/schemas/llm/vector_store/retrieval/history/knowledge/rag/monitoring/main
ui/app.py       # Streamlit 前端
tests/          # pytest(全离线)
legacy/         # 旧版代码存档(依赖已停维护的 langchain-community,仅作对照)
assets/         # 样例知识库文档
data/           # 运行时生成:chroma_db/ + chat_history.db(gitignore)
logs/           # 运行时日志(gitignore)
```

## 🎯 描述要点

**项目名称**: RAG智能客服系统

**技术亮点**:
1. **架构设计**: 基于**LangChain 1.x + LangGraph 1.2**构建，采用**FastAPI全异步后端** + **Streamlit前端**分离架构
2. **核心算法**: 实现**向量检索 + LLM生成**的RAG流程，支持**多轮对话记忆**和**知识库去重**
3. **性能优化**: 全链路**异步处理** + **SSE流式响应**，支持高并发场景
4. **工程实践**: 完整的**测试覆盖**(46项全离线测试) + **结构化日志** + **错误重试机制**

**量化成果**:
- ✅ 支持**TXT/PDF/Word**等多种格式文档入库
- ✅ 实现**SHA-256去重**，避免重复存储
- ✅ **全异步架构**，支持**SSE流式输出**
- ✅ **46项测试**，核心功能**100%覆盖**
- ✅ **工程日志**，支持**按天滚动**和**多级别输出**

**要点**:
- **技术深度**: RAG原理、异步编程、LangGraph状态管理、测试策略
- **工程实践**: 依赖注入、错误处理、性能优化、容器化部署
- **业务理解**: 智能客服场景、知识库管理、用户体验优化、成本控制

## 📚 学习资源

- 📖 [详细技术亮点](PROJECT_HIGHLIGHTS.md) - 技术要点总结
- 📖 [学习指南](docs/学习指南.md) - 10步阅读顺序 + 动手实验 + 踩坑复盘
- 📖 [API文档](http://127.0.0.1:8000/docs) - Swagger交互式文档

## 🚀 扩展方向

- 向量库换 Milvus / PGVector(langchain-milvus / langchain-postgres 均可平替)
- 多用户并发:检查点换 `langgraph-checkpoint-postgres`,开启 WAL
- 部署到 Nginx 时 SSE 加心跳(定时 `yield ": ping\n\n"`)或换 sse-starlette
- 旧版历史文件(`./chat_history/*.json`)如需迁移,可写一次性脚本导入检查点库

## 🌟 技术栈展示

```
核心技术栈:
├── 大模型框架: LangChain 1.x + LangGraph 1.2
├── Web框架: FastAPI (全异步) + Streamlit
├── 向量库: Chroma + text-embedding-v4
├── 检索: 向量检索 + BM25 混合检索
├── 数据库: SQLite (LangGraph检查点 + 去重记录)
├── 大模型: DeepSeek deepseek-v4-flash
├── 部署: Docker + docker-compose + Nginx
└── 监控: 性能指标采集 + Prometheus集成
```
