"""RAG 服务:LangGraph 状态图 + 检查点持久化(LangChain 1.x 官方推荐)。

LangGraph 1.x 内置持久化(checkpointer)替代已废弃的
RunnableWithMessageHistory:
- 对话历史存在 SQLite 检查点(thread_id 即 session_id),多轮自动恢复
- 每轮流程:取最新问题 → 检索知识库 → 拼上下文 → 大模型生成 → 追加进消息流
- 流式:astream(stream_mode="messages") 逐 token 产出

图结构:

    START → retrieve(检索) → generate(生成) → END
"""
from collections.abc import AsyncIterator

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessageChunk, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.vectorstores import VectorStoreRetriever
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, MessagesState, StateGraph

SYSTEM_PROMPT = (
    "以我提供的已知参考资料为主，简洁和专业的回答用户问题。"
    "参考资料:{context}。"
    "如果参考资料中没有相关信息,请明确说明'资料中没有相关内容',不要编造。"
)


class RagState(MessagesState):
    """图状态:继承 messages(带 add_messages 归约器),额外保存检索上下文与引用来源。"""

    context: str
    sources: list[str]


class RagService:
    """RAG 服务。模型/检索器/检查点全部注入,便于测试替换。

    :param chat_model: 对话模型(deepseek-v4-flash)
    :param retriever: 向量库检索器
    :param checkpointer: LangGraph 检查点(会话历史持久化)
    """

    def __init__(
        self,
        chat_model: BaseChatModel,
        retriever: VectorStoreRetriever,
        checkpointer: BaseCheckpointSaver,
    ) -> None:
        self.chat_model = chat_model
        self.retriever = retriever
        self.checkpointer = checkpointer
        self.graph = self._build_graph()

    @staticmethod
    def _format_docs(docs: list[Document]) -> str:
        if not docs:
            return "无相关参考资料"
        return "\n\n".join(
            f"文档片段：{d.page_content}\n文档元数据:{d.metadata}" for d in docs
        )

    def _build_graph(self):
        def retrieve(state: RagState) -> dict:
            """用最新一条用户消息检索知识库。"""
            question = state["messages"][-1].content
            docs = self.retriever.invoke(question)
            return {
                "context": self._format_docs(docs),
                "sources": list(
                    dict.fromkeys(
                        d.metadata.get("source", "未知") for d in docs
                    )
                ),
            }

        def generate(state: RagState) -> dict:
            """拼提示词并生成回答,追加进消息流。"""
            prompt = ChatPromptTemplate.from_messages(
                [
                    ("system", SYSTEM_PROMPT),
                    MessagesPlaceholder("messages"),
                ]
            )
            chain = prompt | self.chat_model
            response = chain.invoke(
                {"context": state["context"], "messages": state["messages"]}
            )
            return {"messages": [response]}

        graph = StateGraph(RagState)
        graph.add_node("retrieve", retrieve)
        graph.add_node("generate", generate)
        graph.add_edge(START, "retrieve")
        graph.add_edge("retrieve", "generate")
        graph.add_edge("generate", END)
        return graph.compile(checkpointer=self.checkpointer)

    @staticmethod
    def _config(session_id: str) -> dict:
        # thread_id 即会话ID,检查点按线程持久化
        return {"configurable": {"thread_id": session_id}}

    async def aanswer(self, question: str, session_id: str) -> str:
        result = await self.graph.ainvoke(
            {"messages": [HumanMessage(content=question)]},
            self._config(session_id),
        )
        return result["messages"][-1].content

    async def aget_sources(self, session_id: str) -> list[str]:
        """读取当前会话最新一次检索的引用来源。"""
        state = await self.graph.aget_state(self._config(session_id))
        return list(state.values.get("sources", [])) if state.values else []

    async def astream_answer(
        self, question: str, session_id: str
    ) -> AsyncIterator[str]:
        """流式回答(SSE 数据源):只产出生成节点的模型 token。"""
        async for chunk, metadata in self.graph.astream(
            {"messages": [HumanMessage(content=question)]},
            self._config(session_id),
            stream_mode="messages",
        ):
            if (
                isinstance(chunk, AIMessageChunk)
                and metadata.get("langgraph_node") == "generate"
            ):
                yield chunk.content
