"""RAG 服务:LangGraph 状态图 + 检查点持久化(LangChain 1.x 官方推荐)。

LangGraph 1.x 内置持久化(checkpointer)替代已废弃的
RunnableWithMessageHistory:
- 对话历史存在 SQLite 检查点(thread_id 即 session_id),多轮自动恢复
- 每轮流程:取最新问题 → 混合检索(向量 + BM25)→ 拼上下文 → 大模型生成 → 追加进消息流
- 流式:astream(stream_mode="messages") 逐 token 产出
- 监控:检索耗时、LLM 耗时与 token 数实时写入 MonitoringService

图结构:

    START → rewrite(查询改写) → retrieve(混合检索) → quality(质检)
        ├─ 充足 → generate(生成/工具决策)
        │          ├─ 无工具调用 → END
        │          ├─ 有工具调用 → tools → generate,最多 N 次
        │          └─ 工具循环超限 → tool_fallback → END
        ├─ 不足且未达上限 → 回 rewrite,最多重试 N 次
        └─ 不足且达上限 → fallback(明确告知不知道) → END
"""
import time
from collections.abc import AsyncIterator
from functools import lru_cache
from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    ToolMessage,
)
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from app.core.messages import history_text, message_text
from app.history import delete_thread
from app.monitoring import MonitoringService
from app.quality import QualityChecker, QualityVerdict
from app.query_rewrite import QueryRewriter
from app.retrieval import HybridRetriever

SYSTEM_PROMPT = (
    "以我提供的已知参考资料为主，简洁和专业的回答用户问题。"
    "参考资料:{context}。"
    "如果参考资料中没有相关信息,请明确说明'资料中没有相关内容',不要编造。"
)

DEFAULT_FALLBACK_ANSWER = (
    "抱歉，我暂时没有找到足够的相关资料，无法可靠回答这个问题。"
)
DEFAULT_TOOL_FALLBACK_ANSWER = (
    "抱歉，我暂时无法完成外部工具调用，请稍后再试。"
)


class RagState(MessagesState):
    """图状态:继承 messages(带 add_messages 归约器),额外保存检索上下文与引用来源。"""

    context: str
    sources: list[str]
    semantic_query: str
    keyword_query: str
    rewrite_used_fallback: bool
    retrieval_attempts: int
    quality_sufficient: bool
    quality_reason: str
    rewrite_feedback: str
    fallback_used: bool
    tool_loop_count: int
    tool_fallback_used: bool


class RagService:
    """RAG 服务。模型/检索器/检查点全部注入,便于测试替换。

    :param chat_model: 对话模型(deepseek-v4-flash)
    :param retriever: 向量库检索器
    :param checkpointer: LangGraph 检查点(会话历史持久化)
    :param query_rewriter: 查询改写器;为空时直接用原问题检索
    """

    def __init__(
        self,
        chat_model: BaseChatModel,
        retriever: Any,
        checkpointer: BaseCheckpointSaver,
        monitoring: MonitoringService | None = None,
        query_rewriter: QueryRewriter | None = None,
        quality_checker: QualityChecker | None = None,
        quality_max_retries: int = 2,
        fallback_answer: str = DEFAULT_FALLBACK_ANSWER,
        tools: list[Any] | None = None,
        tool_loop_max_iterations: int = 2,
        tool_fallback_answer: str = DEFAULT_TOOL_FALLBACK_ANSWER,
    ) -> None:
        self.chat_model = chat_model
        self.retriever = retriever
        self.checkpointer = checkpointer
        self.monitoring = monitoring
        self.query_rewriter = query_rewriter
        self.quality_checker = quality_checker
        self.quality_max_retries = quality_max_retries
        self.fallback_answer = fallback_answer
        self.tools = tools or []
        self.tool_loop_max_iterations = tool_loop_max_iterations
        self.tool_fallback_answer = tool_fallback_answer
        if self.tools and hasattr(chat_model, "bind_tools"):
            self.chat_model_with_tools = chat_model.bind_tools(self.tools)
        else:
            self.chat_model_with_tools = chat_model
        self.tool_node = ToolNode(self.tools) if self.tools else None
        self.graph = self._build_graph()

    @staticmethod
    def _format_docs(docs: list[Document]) -> str:
        if not docs:
            return "无相关参考资料"
        return "\n\n".join(
            f"文档片段：{d.page_content}\n文档元数据:{d.metadata}" for d in docs
        )

    @staticmethod
    def _count_tokens(message: Any) -> int:
        """从 AIMessage 的 usage_metadata 中提取 token 数(兼容无元数据的假模型)。"""
        usage = getattr(message, "usage_metadata", None) or {}
        total = usage.get("total_tokens")
        if total:
            return int(total)
        counted = int(usage.get("input_tokens", 0) or 0) + int(
            usage.get("output_tokens", 0) or 0
        )
        if counted:
            return counted
        # 兜底估算:用 tiktoken 按文本长度估算,保证指标里 token 数不为 0
        content = message.content
        if isinstance(content, list):
            content = "".join(
                b.get("text", "") for b in content if isinstance(b, dict)
            )
        try:
            return len(RagService._get_encoder().encode(str(content)))
        except Exception:
            return 0

    @staticmethod
    @lru_cache(maxsize=1)
    def _get_encoder():
        """tiktoken 编码器单例,避免每次估算都重新加载。"""
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")

    def _build_graph(self):
        async def rewrite(state: RagState) -> dict:
            """用大模型把口语化问题改写成语义查询和关键词查询。"""
            question = message_text(state["messages"][-1])
            feedback = state.get("rewrite_feedback", "")
            if self.query_rewriter is None:
                result = QueryRewriter.fallback(question)
            else:
                history = history_text(state["messages"][:-1])
                result = await self.query_rewriter.arewrite(
                    question, history, feedback
                )
            return {
                "semantic_query": result.semantic_query,
                "keyword_query": result.keyword_query,
                "rewrite_used_fallback": result.used_fallback,
            }

        def retrieve(state: RagState) -> dict:
            """用最新一条用户消息检索知识库。"""
            question = message_text(state["messages"][-1])
            semantic = state.get("semantic_query") or question
            keyword = state.get("keyword_query") or question
            start_time = time.perf_counter()
            if isinstance(self.retriever, HybridRetriever):
                docs = self.retriever.invoke(
                    question,
                    semantic_query=semantic,
                    keyword_query=keyword,
                )
            else:
                # 未启用混合检索时,只有语义路径,仍使用改写后的语义查询
                docs = self.retriever.invoke(semantic)
            search_time = time.perf_counter() - start_time
            if self.monitoring:
                self.monitoring.record_vector_search(search_time)
            return {
                "context": self._format_docs(docs),
                "sources": list(
                    dict.fromkeys(
                        d.metadata.get("source", "未知") for d in docs
                    )
                ),
                "retrieval_attempts": state.get("retrieval_attempts", 0) + 1,
            }

        async def quality(state: RagState) -> dict:
            """对检索资料做充足度质检。"""
            question = message_text(state["messages"][-1])
            if self.quality_checker is None:
                verdict = QualityVerdict(
                    sufficient=True,
                    reason="质检未启用",
                )
            else:
                verdict = await self.quality_checker.acheck(
                    question, state.get("context", "")
                )
            if self.monitoring and self.quality_checker is not None:
                self.monitoring.record_quality_check(verdict.sufficient)
            return {
                "quality_sufficient": verdict.sufficient,
                "quality_reason": verdict.reason,
                "rewrite_feedback": verdict.reason,
            }

        def fallback(state: RagState) -> dict:
            """兜底:资料不足时明确告知不知道,不进入生成模型。"""
            if self.monitoring:
                self.monitoring.record_quality_fallback()
            return {
                "messages": [AIMessage(content=self.fallback_answer)],
                "sources": [],
                "fallback_used": True,
            }

        def generate(state: RagState) -> dict:
            """拼提示词并生成回答,追加进消息流。"""
            prompt = ChatPromptTemplate.from_messages(
                [
                    ("system", SYSTEM_PROMPT),
                    MessagesPlaceholder("messages"),
                ]
            )
            chain = prompt | self.chat_model_with_tools
            start_time = time.perf_counter()
            tokens = 0
            try:
                response = chain.invoke(
                    {"context": state["context"], "messages": state["messages"]}
                )
                tokens = self._count_tokens(response)
            finally:
                llm_time = time.perf_counter() - start_time
                if self.monitoring:
                    self.monitoring.record_llm_call(llm_time, tokens)
            return {"messages": [response]}

        def tool_fallback(state: RagState) -> dict:
            """工具循环达到上限或工具不可用时,优雅降级。"""
            return {
                "messages": [AIMessage(content=self.tool_fallback_answer)],
                "tool_fallback_used": True,
            }

        def tools(state: RagState) -> dict:
            """执行 ToolNode,并累加工具循环次数。"""
            if self.tool_node is None:
                return {"tool_fallback_used": True}
            writer = get_stream_writer()
            last_message = state["messages"][-1]
            tool_names = [
                call.get("name", "unknown")
                for call in getattr(last_message, "tool_calls", [])
            ]
            for tool_name in tool_names:
                writer(
                    {
                        "event": "tool_start",
                        "tool": tool_name,
                        "message": f"正在调用 {tool_name}...",
                    }
                )
            start_time = time.perf_counter()
            result = self.tool_node.invoke(state)
            elapsed = time.perf_counter() - start_time
            if self.monitoring:
                self.monitoring.record_tool_call(elapsed)
            tool_messages = [
                msg
                for msg in result.get("messages", [])
                if isinstance(msg, ToolMessage)
            ]
            for idx, tool_name in enumerate(tool_names):
                summary = (
                    str(tool_messages[idx].content)[:200]
                    if idx < len(tool_messages)
                    else f"{tool_name} 已执行完成"
                )
                writer(
                    {
                        "event": "tool_result",
                        "tool": tool_name,
                        "message": f"{tool_name} 返回结果：{summary}",
                    }
                )
            result["tool_loop_count"] = state.get("tool_loop_count", 0) + 1
            return result

        def route_after_quality(state: RagState) -> str:
            """质检结论路由:充足则生成,不足则重试或兜底。"""
            if state.get("quality_sufficient"):
                return "generate"
            attempts = state.get("retrieval_attempts", 0)
            if attempts >= self.quality_max_retries:
                return "fallback"
            if self.monitoring:
                self.monitoring.record_quality_retry()
            return "rewrite"

        def route_after_generate(state: RagState) -> str:
            """生成节点返回工具调用时,进入工具执行或工具兜底。"""
            last_message = state["messages"][-1]
            if not getattr(last_message, "tool_calls", None) or not self.tools:
                return END
            if state.get("tool_loop_count", 0) >= self.tool_loop_max_iterations:
                return "tool_fallback"
            return "tools"

        graph = StateGraph(RagState)
        graph.add_node("rewrite", rewrite)
        graph.add_node("retrieve", retrieve)
        graph.add_node("quality", quality)
        graph.add_node("fallback", fallback)
        graph.add_node("generate", generate)
        graph.add_node("tool_fallback", tool_fallback)
        if self.tool_node is not None:
            graph.add_node("tools", tools)
        graph.add_edge(START, "rewrite")
        graph.add_edge("rewrite", "retrieve")
        graph.add_edge("retrieve", "quality")
        graph.add_conditional_edges(
            "quality",
            route_after_quality,
            {
                "generate": "generate",
                "rewrite": "rewrite",
                "fallback": "fallback",
            },
        )
        if self.tool_node is not None:
            graph.add_conditional_edges(
                "generate",
                route_after_generate,
                {
                    "tools": "tools",
                    "tool_fallback": "tool_fallback",
                    END: END,
                },
            )
            graph.add_edge("tools", "generate")
        else:
            graph.add_edge("generate", END)
        graph.add_edge("fallback", END)
        graph.add_edge("tool_fallback", END)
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

    async def aget_context(self, session_id: str) -> str:
        """读取当前会话最新一次检索出的上下文,供离线评测使用。"""
        state = await self.graph.aget_state(self._config(session_id))
        if not state.values:
            return ""
        return str(state.values.get("context", ""))

    async def adelete_session(self, session_id: str) -> None:
        """删除会话检查点,供离线评测等临时流程使用。"""
        if self.checkpointer is not None:
            await delete_thread(self.checkpointer, session_id)

    async def astream_answer(
        self, question: str, session_id: str
    ) -> AsyncIterator[str]:
        """兼容旧调用:只产出文本 token。"""
        async for event in self.astream_tool_events(question, session_id):
            if event.get("event") == "token":
                yield str(event.get("data", ""))

    async def astream_tool_events(
        self, question: str, session_id: str
    ) -> AsyncIterator[dict]:
        """流式回答(SSE 数据源):产出 token/tool_start/tool_result 事件。"""
        streamed = False
        async for stream_mode, payload in self.graph.astream(
            {"messages": [HumanMessage(content=question)]},
            self._config(session_id),
            stream_mode=["messages", "custom"],
        ):
            if stream_mode == "custom":
                yield payload
                continue

            if stream_mode == "messages":
                chunk, metadata = payload
                if (
                    isinstance(chunk, AIMessageChunk)
                    and metadata.get("langgraph_node")
                    in ("generate", "fallback", "tool_fallback")
                ):
                    streamed = True
                    yield {"event": "token", "data": chunk.content}

        # fallback / tool_fallback 节点不经过 LLM 流式输出,但流式接口仍要把兜底答案返回前端。
        if not streamed:
            state = await self.graph.aget_state(self._config(session_id))
            if state.values:
                if state.values.get("tool_fallback_used"):
                    yield {
                        "event": "token",
                        "data": self.tool_fallback_answer,
                    }
                elif state.values.get("fallback_used"):
                    yield {"event": "token", "data": self.fallback_answer}
                else:
                    for message in reversed(
                        state.values.get("messages", [])
                    ):
                        if isinstance(message, AIMessage) and message.content:
                            yield {
                                "event": "token",
                                "data": message_text(message),
                            }
                            break
