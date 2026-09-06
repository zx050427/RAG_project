"""Streamlit 前端:通过 HTTP 调用 FastAPI 后端(前后端分离)。

运行:streamlit run ui/app.py(需先启动后端:uvicorn app.main:app --port 8000)
"""

import sys
from pathlib import Path

# 关键:把项目根目录插到 sys.path 首位。
# Streamlit 会把脚本所在目录(ui/)放在 sys.path 最前,而本文件恰叫 app.py,
# 若不处理,`import app` 会命中本文件本身(模块而非包),报 "app is not a package"。
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
from datetime import datetime

import httpx
import streamlit as st

from app.config import get_settings

settings = get_settings()
API_BASE = settings.api_base_url
HEADERS = {}
if settings.api_key:  # 后端启用 X-API-Key 校验时自动携带
    HEADERS["X-API-Key"] = settings.api_key

# httpx 流式超时:read=None 表示响应体可无限等待,否则默认 5s 会掐断 SSE
# 注意 httpx 0.28 要求:要么给默认值,要么四个参数(connect/read/write/pool)齐全
STREAM_TIMEOUT = httpx.Timeout(10.0, read=None)

st.set_page_config(
    page_title="SupportBrain · Agentic RAG 知识助手",
    page_icon="🤖",
    layout="wide",
)


# ================= 自定义样式 =================
st.markdown(
    """
<style>
    /* 先强制所有主要内容文字可见，避免字体与背景同色 */
    html,
    body,
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMarkdownContainer"] {
        color: #1f2430;
    }

    /* 隐藏 Streamlit 默认菜单与页脚 */
    #MainMenu,
    footer {
        visibility: hidden;
        height: 0;
    }
    .stApp {
        background: linear-gradient(180deg, #f8f9ff 0%, #eef1ff 100%);
        color: #1f2430;
    }
    .block-container {
        max-width: 1180px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    /* 输入表单去掉外框,恢复朴素样式 */
    [data-testid="stForm"] {
        border: none !important;
        background: transparent !important;
        box-shadow: none !important;
        padding: 0 !important;
    }

    /* 侧边栏背景 */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #171a33 0%, #1b2045 55%, #2a2350 100%);
        border-right: 1px solid rgba(255,255,255,.08);
    }
    [data-testid="stSidebar"] * {
        color: #f1f2fb !important;
    }
    [data-testid="stSidebar"] button {
        background: linear-gradient(135deg, #5b6cff 0%, #9a6bff 100%) !important;
        border: none !important;
        border-radius: 8px !important;
        color: #fff !important;
    }
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] {
        color: #f1f2fb !important;
    }
    [data-testid="stSidebar"] input {
        background: #ffffff !important;
        color: #1f2430 !important;
        border-color: #dfe4f2 !important;
    }
    [data-testid="stSidebar"] input::placeholder {
        color: #8b90a8 !important;
    }

    /* 聊天消息气泡 */
    [data-testid="stChatMessage"] {
        border-radius: 16px !important;
        padding: 12px 16px !important;
        margin-bottom: .35rem;
    }
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li,
    [data-testid="stChatMessage"] span {
        color: #1f2430 !important;
    }
    [data-testid="stChatMessage"] [data-testid="stChatMessageAvatarUser"] {
        background: linear-gradient(135deg, #5b6cff 0%, #8b5cf6 100%);
    }
    [data-testid="stChatMessage"] [data-testid="stChatMessageAvatarAssistant"] {
        background: linear-gradient(135deg, #12b886 0%, #0ca678 100%);
    }

    /* 统计卡片 */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #9a6bff 100%);
        border-radius: 16px;
        padding: 18px 18px 16px;
        color: #fff;
        text-align: center;
        box-shadow: 0 12px 28px rgba(102, 126, 234, .22);
    }
    .metric-card .label { font-size: 0.85rem; opacity: 0.85; }
    .metric-card .value { font-size: 2rem; font-weight: 800; line-height: 1.15; }

    /* 引用来源标签 */
    .source-tag {
        display: inline-block;
        background: #e8f0fe;
        color: #1a73e8;
        border-radius: 999px;
        padding: 3px 10px;
        margin: 3px 4px 3px 0;
        font-size: 0.8rem;
    }

    /* 空会话提示 */
    .empty-chat {
        border: 1px dashed #c9cff5;
        background: rgba(255,255,255,.65);
        color: #7b82a6;
        border-radius: 16px;
        padding: 42px 20px;
        text-align: center;
        margin: 1rem 0;
    }

    /* 文档行卡片 */
    [data-testid="stHorizontalBlock"] {
        align-items: center;
    }

    /* 底部输入区：强制浅色背景 + 深色文字，避免跟随系统深色模式 */
    [data-testid="stBottom"],
    [data-testid="stBottomBlockContainer"] {
        background: #f8f9ff !important;
    }
    [data-testid="stChatInput"] {
        background: #ffffff !important;
        border: 1px solid #dfe4f2 !important;
    }
    [data-testid="stChatInput"] textarea,
    [data-testid="stChatInputTextArea"] {
        color: #1f2430 !important;
        background: #ffffff !important;
    }
    [data-testid="stChatInput"] textarea::placeholder,
    [data-testid="stChatInputTextArea"]::placeholder {
        color: #8b90a8 !important;
    }
    [data-testid="stChatInput"] button,
    [data-testid="stChatInputSubmitButton"] {
        color: #5b6cff !important;
    }
</style>
""",
    unsafe_allow_html=True,
)


def api_headers() -> dict:
    return dict(HEADERS)


def _normalize_role(role: str) -> str:
    """兼容后端历史数据中的 LangChain 角色命名。"""
    return {"human": "user", "ai": "assistant"}.get(role, role)


# ================= 工具函数 =================
def _parse_sse(
    resp,
    sources_out: list | None = None,
    tool_events_out: list | None = None,
):
    """解析 SSE 响应流,逐块产出 token 文本;error 事件直接抛出。

    :param sources_out: 若传入列表,遇到 done 事件时会把 sources 写入其中
    """
    for line in resp.iter_lines():
        if not line.startswith("data:"):
            continue
        payload = json.loads(line[5:].strip())
        event = payload.get("event")
        if event == "token":
            yield payload.get("data", "")
        elif event in ("tool_start", "tool_result"):
            if tool_events_out is not None:
                tool_events_out.append(payload)
            yield ""
        elif event == "done":
            if sources_out is not None:
                sources_out.extend(payload.get("sources", []))
        elif event == "error":
            raise RuntimeError(payload.get("data", "模型调用失败有关"))


@st.cache_data(ttl=20)
def _api_health() -> tuple[bool, int]:
    """后端在线状态(缓存 20 秒,避免每次交互都 ping)。"""
    try:
        r = httpx.get(f"{API_BASE}/health", headers=api_headers(), timeout=5)
        if r.status_code == 200:
            return True, r.json().get("chroma_documents", 0)
    except Exception:
        pass
    return False, 0


# ================= 侧边栏 =================
with st.sidebar:
    st.markdown("## 🤖 SupportBrain")
    page = st.radio(
        "功能导航",
        ["知识助手", "知识库管理", "性能监控"],
        label_visibility="collapsed",
    )

    # 后端在线状态
    online, doc_count = _api_health()
    if online:
        st.success(f"🟢 后端在线 · 向量库块数: {doc_count}")
    else:
        st.error("🔴 后端离线 — 请先启动 API")

    st.divider()

    # 会话管理
    st.caption("会话管理")
    col1, col2 = st.columns([3, 1])
    with col1:
        if "sessions_cache" not in st.session_state:
            st.session_state["sessions_cache"] = []
    if col2.button("🔄", help="刷新会话列表", use_container_width=True):
        st.session_state["sessions_cache"] = []
        st.rerun()

    try:
        if not st.session_state["sessions_cache"]:
            resp = httpx.get(
                f"{API_BASE}/api/v1/history/sessions",
                headers=api_headers(),
                timeout=10,
            )
            st.session_state["sessions_cache"] = (
                resp.json().get("session_ids", []) if resp.status_code == 200 else []
            )
        sessions = st.session_state["sessions_cache"]
    except Exception:
        sessions = []

    # 会话选择下拉框
    if sessions:
        options = ["新建会话…"] + sessions
        previous_picker = st.session_state.get("last_session_picker")
        # 用 key 跟踪上一次选中的值,以便检测变化
        idx = st.selectbox(
            "历史会话",
            options=options,
            key="session_picker",
        )
        if idx == "新建会话…":
            if previous_picker is not None and previous_picker != idx:
                st.session_state["sid_input"] = ""
                st.session_state["loaded_session"] = None
                st.session_state["message"] = []
            default_session = ""
        else:
            default_session = idx
        st.session_state["last_session_picker"] = idx
    else:
        default_session = ""
        st.session_state["last_session_picker"] = None

    # 强制同步文本输入框的值(Streamlit 的 value= 在 key 存在时会被忽略)
    if default_session:
        st.session_state["sid_input"] = default_session

    # 保留用户手动输入的能力
    session_id = st.text_input(
        "会话ID",
        placeholder="如 user_001",
        key="sid_input",
    )

    # ---- 加载选中会话的历史消息 ----
    if session_id and session_id != st.session_state.get("loaded_session"):
        try:
            resp = httpx.get(
                f"{API_BASE}/api/v1/history",
                params={"session_id": session_id},
                headers=api_headers(),
                timeout=10,
            )
            if resp.status_code == 200:
                msgs = resp.json().get("messages", [])
                if msgs:
                    st.session_state["message"] = [
                        {
                            "role": _normalize_role(m.get("role", "user")),
                            "content": m.get("content", ""),
                        }
                        for m in msgs
                    ]
                    st.session_state["loaded_session"] = session_id
                    st.session_state["active_session"] = session_id
                    st.rerun()
                else:
                    # 会话存在但无消息(刚清空的),从空白开始
                    st.session_state["message"] = []
                    st.session_state["loaded_session"] = session_id
                    st.session_state["active_session"] = session_id
        except Exception:
            pass  # 后端不在线时静默跳过

    # 会话消息计数
    if session_id:
        msg_count = len(st.session_state.get("message", []))
        if msg_count > 0:
            st.caption(f"当前会话共 {msg_count} 条消息")

    if st.button("清空当前会话", use_container_width=True):
        if session_id:
            try:
                httpx.delete(
                    f"{API_BASE}/api/v1/history/{session_id}",
                    headers=api_headers(),
                    timeout=10,
                )
                st.session_state["message"] = []
                st.rerun()
            except Exception as e:
                st.error(f"清空失败: {e}")
        else:
            st.warning("请先输入会话ID")

    st.divider()
    st.caption(f"后端服务: {API_BASE}")


# ================= 知识助手页 =================
if page == "知识助手":
    st.title("知识助手")
    st.caption("基于本地知识库的 RAG 智能问答助手")

    if "message" not in st.session_state:
        st.session_state["message"] = [
            {"role": "assistant", "content": "你好,有什么可以帮助你的吗?"}
        ]

    if not st.session_state["message"]:
        st.markdown(
            '<div class="empty-chat">当前会话暂无消息，输入问题开始对话吧</div>',
            unsafe_allow_html=True,
        )
    for message in st.session_state["message"]:
        display_role = _normalize_role(message.get("role", "user"))
        avatar = "🤖" if display_role == "assistant" else "👤"
        with st.chat_message(display_role, avatar=avatar):
            st.markdown(message.get("content", ""))

    prompt = st.chat_input("请输入你的问题…")
    if prompt and session_id:
        st.session_state["message"].append({"role": "user", "content": prompt})
        st.chat_message("user", avatar="👤").write(prompt)

        ai_res_list = []
        sources_list = []
        tool_events_list = []
        stream_error_text = None

        def capture(generator):
            for chunk in generator:
                if tool_events_list:
                    tool_status_placeholder.markdown(
                        f"🛠️ {tool_events_list[-1].get('message', '')}"
                    )
                ai_res_list.append(chunk)
                yield chunk

        with st.spinner("AI 思考中…"):
            try:
                with httpx.stream(
                    "POST",
                    f"{API_BASE}/api/v1/chat/stream",
                    json={"question": prompt, "session_id": session_id},
                    headers=api_headers(),
                    timeout=STREAM_TIMEOUT,
                ) as resp:
                    if resp.status_code != 200:
                        stream_error_text = (
                            f"后端返回错误 {resp.status_code}: {resp.text}"
                        )
                        st.error(stream_error_text)
                    else:
                        with st.chat_message("assistant", avatar="🤖"):
                            tool_status_placeholder = st.empty()
                            st.write_stream(
                                capture(
                                    _parse_sse(
                                        resp,
                                        sources_out=sources_list,
                                        tool_events_out=tool_events_list,
                                    )
                                )
                            )
            except Exception as e:
                stream_error_text = f"连接后端失败,请确认 API 已启动: {e}"
                st.error(stream_error_text)

        answer_text = "".join(ai_res_list)
        if answer_text:
            st.session_state["message"].append(
                {"role": "assistant", "content": answer_text}
            )
        elif stream_error_text:
            st.session_state["message"].append(
                {"role": "assistant", "content": f"⚠️ {stream_error_text}"}
            )

        if sources_list:
            tags = "".join(
                f'<span class="source-tag">📎 {s}</span>'
                for s in sources_list
            )
            st.markdown(tags, unsafe_allow_html=True)
    elif prompt:
        st.error("请先在左侧输入会话ID")


# ================= 知识库管理页 =================
if page == "知识库管理":
    st.title("知识库管理")
    st.caption("上传文档，构建并维护本地知识底座")

    # 统计卡片
    try:
        docs_resp = httpx.get(
            f"{API_BASE}/api/v1/documents", headers=api_headers(), timeout=10
        )
        docs = docs_resp.json() if docs_resp.status_code == 200 else {"documents": []}
    except Exception:
        docs = {"documents": []}

    documents = docs.get("documents", [])
    chunks_total = sum(d.get("chunk_count", 0) for d in documents)
    cols = st.columns(3)
    cols[0].metric("📄 文档数", docs.get("total", len(documents)))
    cols[1].metric("🧩 分块数", chunks_total)
    cols[2].metric("💬 会话数", len(sessions))

    st.divider()

    # 上传区域
    uploader_files = st.file_uploader(
        "请上传文档(支持 TXT / Markdown / PDF / Word)",
        type=["txt", "md", "markdown", "pdf", "docx"],
        accept_multiple_files=True,
    )
    if uploader_files:
        for uploader_file in uploader_files:
            with st.spinner(f"载入 {uploader_file.name} 中…"):
                try:
                    resp = httpx.post(
                        f"{API_BASE}/api/v1/documents",
                        files={
                            "file": (
                                uploader_file.name,
                                uploader_file.getvalue(),
                                uploader_file.type or "text/plain",
                            )
                        },
                        headers=api_headers(),
                        timeout=120,
                    )
                    result = resp.json()
                    if resp.status_code == 200:
                        if result["status"] == "created":
                            st.success(
                                f"✅ {result['message']} 分块数: {result['chunk_count']}"
                            )
                        else:
                            st.info(f"ℹ️ {result['message']}")
                    else:
                        st.error(f"上传失败: {result.get('detail', resp.text)}")
                except Exception as e:
                    st.error(f"连接后端失败: {e}")
        st.rerun()

    st.divider()

    # 文档表格 + 删除
    if documents:
        st.subheader("已入库文档")
        for d in documents:
            c1, c2, c3 = st.columns([4, 2, 1])
            c1.write(f"📄 **{d['filename']}**")
            c2.caption(
                f"分块: {d['chunk_count']} · "
                f"{d['created_at'][:19].replace('T', ' ')}"
            )
            if c3.button("🗑️", key=d["sha256"], help="删除此文档"):
                # 确认弹窗
                with st.popover("确认删除"):
                    st.warning(f"确定要删除 **{d['filename']}** 吗?")
                    if st.button("确认", key=f"del_{d['sha256']}", type="primary"):
                        try:
                            del_resp = httpx.delete(
                                f"{API_BASE}/api/v1/documents/{d['sha256']}",
                                headers=api_headers(),
                                timeout=10,
                            )
                            if del_resp.status_code == 200:
                                st.toast("✅ 已删除", icon="🗑️")
                                st.rerun()
                            else:
                                st.error("删除失败")
                        except Exception as e:
                            st.error(f"连接失败: {e}")
    else:
        st.info("暂无文档,请上传")


# ================= 性能监控页 =================
if page == "性能监控":
    st.title("性能监控")
    st.caption("数据来自后端 /api/v1/monitoring/metrics 与 /metrics")

    if st.button("🔄 刷新指标", use_container_width=True):
        st.rerun()

    try:
        resp = httpx.get(
            f"{API_BASE}/api/v1/monitoring/metrics",
            headers=api_headers(),
            timeout=10,
        )
        if resp.status_code != 200:
            st.error(f"获取监控指标失败: {resp.text}")
            st.stop()

        data = resp.json()
        requests = data.get("requests", {})
        times = data.get("response_times", {})
        vector_search = data.get("vector_search", {})
        llm_calls = data.get("llm_calls", {})
        streams = data.get("streams", {})
        tools = data.get("tools", {})
        knowledge_base = data.get("knowledge_base", {})

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("总请求", requests.get("total", 0))
        col2.metric("成功率", f"{requests.get('success_rate', 0):.1%}")
        col3.metric("P95 响应", f"{times.get('p95', 0) * 1000:.0f} ms")
        col4.metric("总 Token", llm_calls.get("total_tokens", 0))

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("检索次数", vector_search.get("count", 0))
        col2.metric("平均检索", f"{vector_search.get('avg_time', 0) * 1000:.1f} ms")
        col3.metric("LLM 调用", llm_calls.get("count", 0))
        col4.metric("平均 LLM", f"{llm_calls.get('avg_time', 0) * 1000:.1f} ms")

        col1, col2 = st.columns(2)
        col1.metric("流式调用", streams.get("count", 0))
        col2.metric("流式失败", streams.get("failed", 0))

        col1, col2 = st.columns(2)
        col1.metric("工具调用", tools.get("count", 0))
        col2.metric(
            "平均工具耗时",
            f"{tools.get('avg_time', 0) * 1000:.1f} ms",
        )

        col1, col2 = st.columns(2)
        col1.metric("文档数", knowledge_base.get("documents", 0))
        col2.metric("分块数", knowledge_base.get("chunks", 0))

        st.divider()
        st.subheader("接口耗时明细")
        operations = data.get("operations", {})
        if operations:
            rows = [
                {
                    "接口": name,
                    "次数": stats.get("count", 0),
                    "平均耗时(ms)": round(stats.get("avg_time", 0) * 1000, 1),
                }
                for name, stats in operations.items()
            ]
            st.dataframe(rows, use_container_width=True)
        else:
            st.info("暂无接口调用记录")

        st.divider()
        with st.expander("查看 Prometheus 原始指标"):
            prom_resp = httpx.get(
                f"{API_BASE}/metrics",
                headers=api_headers(),
                timeout=10,
            )
            st.code(prom_resp.text, language="text")
    except Exception as e:
        st.error(f"连接后端失败，请确认 API 已启动: {e}")
