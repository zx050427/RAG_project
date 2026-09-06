"""Streamlit 前端脚本的静态与逻辑回归测试。

背景:曾因 `_parse_sse` 定义在使用位置之后,导致每次用户提交问题时
抛 NameError('_parse_sse' is not defined)。这两个测试守护该 bug 不再回归。
"""
import ast
import json
from pathlib import Path

import pytest

UI_FILE = Path(__file__).resolve().parent.parent / "ui" / "app.py"


def _load_sse_parser():
    """从 ui/app.py 源码中提取 _parse_sse 函数并执行定义(隔离 streamlit 依赖)。"""
    tree = ast.parse(UI_FILE.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_parse_sse":
            module = ast.Module(body=[node], type_ignores=[])
            ast.fix_missing_locations(module)
            namespace = {"json": json}  # _parse_sse 依赖 json.loads
            exec(compile(module, UI_FILE, "exec"), namespace)
            return namespace["_parse_sse"]
    raise AssertionError("未找到 _parse_sse 函数定义")


def test_parse_sse_defined_before_usage():
    """定义必须出现在所有使用位置之前(Streamlit 每次交互从头执行脚本)。"""
    tree = ast.parse(UI_FILE.read_text(encoding="utf-8"))

    def_line = None
    usage_lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_parse_sse":
            def_line = node.lineno
        elif (
            isinstance(node, ast.Name)
            and node.id == "_parse_sse"
            and isinstance(node.ctx, ast.Load)
        ):
            usage_lines.append(node.lineno)

    assert def_line is not None, "找不到 _parse_sse 定义"
    assert usage_lines, "找不到 _parse_sse 的调用点"
    for line in usage_lines:
        assert def_line < line, (
            f"_parse_sse 在第 {def_line} 行定义,却在第 {line} 行使用——"
            "Streamlit 交互时该函数尚未定义,会抛 NameError"
        )


class _FakeResponse:
    """模拟 httpx 流式响应:按行产出 SSE 文本。"""

    def __init__(self, lines):
        self._lines = lines

    def iter_lines(self):
        return iter(self._lines)


def test_parse_sse_tokens_and_done():
    parse = _load_sse_parser()
    lines = [
        'data: {"event": "token", "data": "你"}',
        'data: {"event": "token", "data": "好"}',
        'data: {"event": "done", "session_id": "user_001"}',
    ]
    assert list(parse(_FakeResponse(lines))) == ["你", "好"]


def test_parse_sse_error_raises():
    parse = _load_sse_parser()
    lines = ['data: {"event": "error", "data": "模型调用失败: 超时"}']
    with pytest.raises(RuntimeError, match="模型调用失败"):
        list(parse(_FakeResponse(lines)))


def test_parse_sse_sources_out():
    """done 事件应把 sources 写入传入的 sources_out 列表。"""
    parse = _load_sse_parser()
    lines = [
        'data: {"event": "token", "data": "答"}',
        'data: {"event": "done", "session_id": "u1", "sources": ["洗涤养护.txt", "颜色推荐.txt"]}',
    ]
    srcs = []
    tokens = list(parse(_FakeResponse(lines), sources_out=srcs))
    assert tokens == ["答"]
    assert srcs == ["洗涤养护.txt", "颜色推荐.txt"]


def test_parse_sse_tool_events():
    parse = _load_sse_parser()
    lines = [
        'data: {"event": "tool_start", "tool": "calculator", "message": "正在调用 calculator..."}',
        'data: {"event": "tool_result", "tool": "calculator", "message": "calculator 返回结果：5"}',
        'data: {"event": "token", "data": "答案"}',
        'data: {"event": "done", "sources": []}',
    ]
    tool_events = []
    tokens = list(parse(_FakeResponse(lines), tool_events_out=tool_events))

    assert tokens == ["", "", "答案"]
    assert [event["event"] for event in tool_events] == [
        "tool_start",
        "tool_result",
    ]
