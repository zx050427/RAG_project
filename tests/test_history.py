"""对话历史测试:检查点(AsyncSqliteSaver)读/列/删。"""
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph

from app.history import delete_thread, get_messages, list_thread_ids


def _build_graph(checkpointer):
    """一个最小图:收到消息后固定追加一条 AI 消息。"""

    def node(state):
        return {"messages": [AIMessage(content="回答")]}

    graph = StateGraph(MessagesState)
    graph.add_node("node", node)
    graph.add_edge(START, "node")
    graph.add_edge("node", END)
    return graph.compile(checkpointer=checkpointer)


async def test_get_messages_roundtrip(checkpointer):
    graph = _build_graph(checkpointer)
    await graph.ainvoke(
        {"messages": [HumanMessage(content="你好")]},
        {"configurable": {"thread_id": "t1"}},
    )

    messages = await get_messages(checkpointer, "t1")
    assert len(messages) == 2
    assert messages[0].type == "human"
    assert messages[0].content == "你好"
    assert messages[1].type == "ai"
    assert messages[1].content == "回答"


async def test_get_messages_missing_thread(checkpointer):
    assert await get_messages(checkpointer, "不存在") == []


async def test_list_thread_ids(checkpointer):
    graph = _build_graph(checkpointer)
    for tid in ("t1", "t2"):
        await graph.ainvoke(
            {"messages": [HumanMessage(content="你好")]},
            {"configurable": {"thread_id": tid}},
        )

    ids = await list_thread_ids(checkpointer)
    assert set(ids) == {"t1", "t2"}


async def test_delete_thread(checkpointer):
    graph = _build_graph(checkpointer)
    await graph.ainvoke(
        {"messages": [HumanMessage(content="你好")]},
        {"configurable": {"thread_id": "t1"}},
    )

    await delete_thread(checkpointer, "t1")
    assert await get_messages(checkpointer, "t1") == []
