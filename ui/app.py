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

st.set_page_config(page_title="企业级 RAG 智能客服", page_icon="🤖")


def api_headers() -> dict:
    return dict(HEADERS)


# ================= 侧边栏 =================
with st.sidebar:
    st.title("🤖 RAG 智能客服")
    page = st.radio("功能导航", ["智能客服", "知识库管理"], label_visibility="collapsed")

    st.divider()

    # 会话列表(最近活跃优先)
    st.caption("会话管理")
    try:
        resp = httpx.get(
            f"{API_BASE}/api/v1/history/sessions",
            headers=api_headers(),
            timeout=10,
        )
        sessions = resp.json().get("session_ids", []) if resp.status_code == 200 else []
    except Exception:
        sessions = []

    if sessions:
        selected = st.selectbox("历史会话", options=["新建会话…"] + sessions)
        default_session = "" if selected == "新建会话…" else selected
    else:
        default_session = ""
    session_id = st.text_input(
        "会话ID", value=default_session, placeholder="如 user_001", key="sid_input"
    )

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


# ================= 工具函数 =================
def _parse_sse(resp):
    """解析 SSE 响应流,逐块产出 token 文本;error 事件直接抛出。"""
    for line in resp.iter_lines():
        if not line.startswith("data:"):
            continue
        payload = json.loads(line[5:].strip())
        event = payload.get("event")
        if event == "token":
            yield payload.get("data", "")
        elif event == "error":
            raise RuntimeError(payload.get("data", "模型调用失败"))


# ================= 智能客服页 =================
if page == "智能客服":
    st.title("智能客服")

    if "message" not in st.session_state:
        st.session_state["message"] = [
            {"role": "assistant", "content": "你好,有什么可以帮助你?"}
        ]

    # 输出历史消息
    for message in st.session_state["message"]:
        st.chat_message(message["role"]).write(message["content"])

    prompt = st.chat_input("请输入你的问题…")

    if prompt:
        if not session_id:
            st.error("请先在左侧输入会话ID")
            st.stop()

        st.session_state["message"].append({"role": "user", "content": prompt})
        st.chat_message("user").write(prompt)

        ai_res_list = []

        def capture(generator):
            """收集流式 token 供消息记录,同时原样转发给页面渲染。"""
            for chunk in generator:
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
                        st.error(f"后端返回错误 {resp.status_code}: {resp.text}")
                    else:
                        with st.chat_message("assistant"):
                            st.write_stream(capture(_parse_sse(resp)))
            except Exception as e:
                st.error(f"连接后端失败,请确认 API 已启动: {e}")

        st.session_state["message"].append(
            {"role": "assistant", "content": "".join(ai_res_list)}
        )


# ================= 知识库管理页 =================
if page == "知识库管理":
    st.title("知识库管理")

    uploader_files = st.file_uploader(
        "请上传文档(支持 TXT / Markdown / PDF / Word)",
        type=["txt", "md", "markdown", "pdf", "docx"],
        accept_multiple_files=True,
    )

    if uploader_files:
        for uploader_file in uploader_files:
            st.subheader(f"📄 {uploader_file.name}")
            st.write(
                f"格式: {uploader_file.type or '未知'} | "
                f"大小: {uploader_file.size / 1024:.2f} KB"
            )

            with st.spinner("载入知识库中…"):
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
                                f"{result['message']} 分块数: {result['chunk_count']}"
                            )
                        else:
                            st.info(result["message"])
                    else:
                        st.error(f"上传失败: {result.get('detail', resp.text)}")
                except Exception as e:
                    st.error(f"连接后端失败: {e}")
