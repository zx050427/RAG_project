"""LangChain 消息工具:统一处理 str / list[dict] 形式的消息内容。"""

from typing import Any


def message_text(message: Any) -> str:
    """把 LangChain 消息内容统一转成字符串。"""
    content = getattr(message, "content", "")
    if isinstance(content, list):
        return "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict)
        )
    return str(content or "")


def history_text(messages: list[Any], limit: int = 6) -> str:
    """取最近若干条 human/ai 消息,格式化成对话历史。"""
    lines: list[str] = []
    for message in messages[-limit:]:
        role = getattr(message, "type", "")
        if role not in ("human", "ai"):
            continue
        text = message_text(message).strip()
        if not text:
            continue
        speaker = "用户" if role == "human" else "助手"
        lines.append(f"{speaker}: {text}")
    return "\n".join(lines)
