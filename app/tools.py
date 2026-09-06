"""RAG 工具层:把搜索、计算和业务查询封装为 LangChain tools。

设计原则:
- 工具失败返回可读的降级文案,不把异常抛回给模型。
- 外部搜索/业务 API 未配置时明确说明“工具未配置”,保证离线与测试环境可运行。
"""

import ast
import math
import operator
from typing import Any

import httpx
from langchain_core.tools import tool

from app.config import get_settings


_BINARY_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_ALLOWED_FUNCTIONS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "sqrt": math.sqrt,
    "pow": pow,
}


def _safe_eval(node: ast.AST) -> float | int:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        return _BINARY_OPS[type(node.op)](
            _safe_eval(node.left), _safe_eval(node.right)
        )
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_safe_eval(node.operand))
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("不支持的函数调用")
        fn = _ALLOWED_FUNCTIONS.get(node.func.id)
        if fn is None or node.keywords:
            raise ValueError("不支持的函数")
        args = [_safe_eval(arg) for arg in node.args]
        return fn(*args)
    raise ValueError("表达式包含不支持的语法")


@tool
def calculator(expression: str) -> str:
    """安全计算数学表达式,支持 +、-、*、/、//、%、** 和 sqrt/round/abs。"""
    try:
        node = ast.parse(expression, mode="eval")
        result = _safe_eval(node.body)
        return str(result)
    except Exception:
        return "计算失败:表达式不合法或包含不支持的语法。"


@tool
def web_search(query: str) -> str:
    """当知识库内容不足时,调用外部搜索补充公开信息。"""
    settings = get_settings()
    tavily_key = settings.tavily_api_key.get_secret_value()
    if tavily_key:
        try:
            response = httpx.post(
                settings.tavily_search_url,
                json={
                    "api_key": tavily_key,
                    "query": query,
                    "search_depth": settings.tavily_search_depth,
                    "max_results": settings.tavily_max_results,
                    "include_answer": True,
                },
                timeout=settings.tool_timeout,
            )
            response.raise_for_status()
            payload = response.json()
            results = payload.get("results") or []
            blocks = [
                f"标题:{item.get('title', '')}\n链接:{item.get('url', '')}\n内容:{item.get('content', '')}"
                for item in results
            ]
            text = "\n\n".join(blocks).strip()
            if not text:
                return "Tavily 搜索无结果。"
            return text[: settings.tool_max_chars]
        except Exception as exc:
            return f"Tavily 搜索失败:{exc}"

    if not settings.web_search_url:
        return "外部搜索未配置,无法获取实时搜索结果。"
    try:
        response = httpx.get(
            settings.web_search_url,
            params={"q": query},
            timeout=settings.tool_timeout,
        )
        response.raise_for_status()
        text = response.text.strip()
        return text[: settings.tool_max_chars] if text else "搜索无结果。"
    except Exception as exc:
        return f"搜索失败:{exc}"


@tool
def business_api_lookup(endpoint: str, params: str) -> str:
    """调用业务 API 查询订单、库存、会员等结构化信息。params 使用 JSON 字符串。"""
    settings = get_settings()
    if not settings.business_api_url:
        return "业务查询工具未配置,无法调用外部业务系统。"
    try:
        response = httpx.get(
            f"{settings.business_api_url.rstrip('/')}/{endpoint.lstrip('/')}",
            params={"params": params},
            timeout=settings.tool_timeout,
        )
        response.raise_for_status()
        text = response.text.strip()
        return text[: settings.tool_max_chars] if text else "业务接口无返回内容。"
    except Exception as exc:
        return f"业务接口调用失败:{exc}"


def build_tools() -> list:
    """返回当前系统启用的工具集合。"""
    return [calculator, web_search, business_api_lookup]
