"""对话历史:基于 LangGraph 检查点(AsyncSqliteSaver,异步 SQLite 持久化)。

LangGraph 的 checkpointer 是全链路唯一历史来源:
- 每次图运行后,消息流自动写入 checkpoints 表
- thread_id 即会话ID,多轮对话自动恢复
- 本模块只做 REST 接口所需的读/列/删封装(全异步)
"""
import aiosqlite
from pathlib import Path

from langchain_core.messages import BaseMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver


async def build_checkpointer(
        sqlite_path: Path,
) -> tuple[aiosqlite.Connection, AsyncSqliteSaver]:
    """创建 aiosqlite 连接与异步检查点保存器。

    返回两者:应用关闭时需 await conn.close()。
    """
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    conn = await aiosqlite.connect(str(sqlite_path))
    return conn, AsyncSqliteSaver(conn)


async def get_messages(
        saver: AsyncSqliteSaver, thread_id: str
) -> list[BaseMessage]:
    """读取会话的完整消息流;会话不存在返回空列表。"""
    checkpoint = await saver.aget_tuple(
        {"configurable": {"thread_id": thread_id}}
    )
    if checkpoint is None:
        return []
    return list(checkpoint.checkpoint["channel_values"].get("messages", []))


async def list_thread_ids(saver: AsyncSqliteSaver) -> list[str]:
    """所有会话ID,最近活跃优先(遍历去重,保持返回顺序)。"""
    seen: list[str] = []
    async for item in saver.alist(None):
        tid = item.config["configurable"]["thread_id"]
        if tid not in seen:
            seen.append(tid)
    return seen


async def delete_thread(saver: AsyncSqliteSaver, thread_id: str) -> None:
    """清空会话(删除线程的全部检查点)。"""
    await saver.adelete_thread(thread_id)


def message_content_to_str(message: BaseMessage) -> str:
    """把消息 content(str 或分块列表)归一为纯文本。"""
    c = message.content
    if isinstance(c, str):
        return c
    return "".join(
        b.get("text", "")
        for b in c
        if isinstance(b, dict) and b.get("type") == "text"
    )


def normalize_role(role: str) -> str:
    """把 LangChain 消息角色映射为 Streamlit / 前端习惯的 user / assistant。"""
    if role == "human":
        return "user"
    if role == "ai":
        return "assistant"
    return role
