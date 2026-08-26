from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableWithMessageHistory,
    RunnableLambda,
)
from file_history_store import get_history
from vector_stores import VectorStoreService
from langchain_community.embeddings import DashScopeEmbeddings
import config_data as config
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.chat_models.tongyi import ChatTongyi

"""
用户提问(input)进来。

RunnablePassthrough 把问题原样保留，同时 RunnableLambda 把问题喂给 retriever(来自 VectorStoreService)。

retriever 内部使用 DashScopeEmbeddings 把问题转为向量，去 Chroma 里搜出相关的 Document 列表。

自定义的 format_document 把这些 Document 拼成 context 字符串。

format_for_prompt_template 把 input、context 和 history(来自 get_history)打包,送入 ChatPromptTemplate 和 MessagesPlaceholder 组装成完整提示词。

提示词发给 ChatTongyi 大模型。

返回的结果经过 StrOutputParser 变成纯文本。

整个过程被 RunnableWithMessageHistory 包裹，自动记录这次的问答到历史中。

这就是“拆解成零件，再组装成机器”的工程化思维。
"""


def print_prompt(prompt):
    print("==" * 20)
    print(prompt.to_string())
    print("==" * 20)
    return prompt


class RagService(object):
    def __init__(self):

        self.vector_service = VectorStoreService(
            embedding=DashScopeEmbeddings(model=config.embedding_model_name)
        )

        self.prompt_template = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "以我提供的已知参考资料为主，"
                    "简洁和专业的回答用户问题。参考资料:{context}。",
                ),
                ("system", "并且我提供用户的对话历史记录，如下："),
                MessagesPlaceholder("history"),
                ("user", "请回答用户提问：{input}"),
            ]
        )

        self.chat_model = ChatTongyi(model=config.chat_model_name)

        self.chain = self.__get_chain()

    def __get_chain(self):
        """获取最终的执行链"""

        retriever = self.vector_service.get_retriever()

        def format_document(docs: list[Document]):
            if not docs:
                return "无相关参考资料"

            formatted_str = ""
            for doc in docs:
                formatted_str += (
                    f"文档片段：{doc.page_content}\n文档元数据:{doc.metadata}\n\n"
                )

            return formatted_str

        def format_for_retriever(value: dict) -> str:

            return value["input"]

        def format_for_prompt_template(value):
            # {input, context, history}
            new_value = {}
            new_value["input"] = value["input"]["input"]
            new_value["context"] = value["context"]
            new_value["history"] = value["input"]["history"]
            return new_value

        chain = (
            {
                "input": RunnablePassthrough(),
                "context": RunnableLambda(format_for_retriever)
                | retriever
                | format_document,
            }
            | RunnableLambda(format_for_prompt_template)
            | self.prompt_template
            | print_prompt
            | self.chat_model
            | StrOutputParser()
        )

        conversation_chain = RunnableWithMessageHistory(  # 增强的链
            chain,
            get_history,
            input_messages_key="input",
            history_messages_key="history",
        )

        return conversation_chain


if __name__ == "__main__":
    # session id 配置
    session_config = {
        "configurable": {
            "session_id": "user_001",
        }
    }
    res = RagService().chain.invoke({"input": "我之前问了什么"}, session_config)
    print(res)
