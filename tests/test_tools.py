"""工具层测试:计算器、外部工具优雅降级(全离线)。"""

from app.config import Settings
from app.tools import business_api_lookup, build_tools, calculator, web_search


def test_calculator_basic_expression():
    assert calculator.invoke({"expression": "2 + 3 * 4"}) == "14"


def test_calculator_rejects_unsafe_code():
    result = calculator.invoke({"expression": "__import__('os').getcwd()"})
    assert result.startswith("计算失败")


def test_external_tools_degrade_when_unconfigured(monkeypatch):
    monkeypatch.setattr(
        "app.tools.get_settings",
        lambda: Settings(_env_file=None),
    )

    assert web_search.invoke({"query": "天气"}) == (
        "外部搜索未配置,无法获取实时搜索结果。"
    )
    assert business_api_lookup.invoke(
        {"endpoint": "orders", "params": "{}"}
    ) == "业务查询工具未配置,无法调用外部业务系统。"


def test_web_search_uses_tavily_when_key_configured(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "results": [
                    {
                        "title": "Tavily 测试结果",
                        "url": "https://example.com",
                        "content": "这是搜索到的内容。",
                    }
                ]
            }

    monkeypatch.setattr(
        "app.tools.get_settings",
        lambda: Settings(_env_file=None, tavily_api_key="test-key"),
    )
    monkeypatch.setattr(
        "app.tools.httpx.post",
        lambda *args, **kwargs: FakeResponse(),
    )

    result = web_search.invoke({"query": "天气"})

    assert "Tavily 测试结果" in result
    assert "https://example.com" in result
    assert "这是搜索到的内容。" in result


def test_build_tools_returns_expected_tools():
    tools = build_tools()
    assert len(tools) == 3
    assert {tool.name for tool in tools} == {
        "calculator",
        "web_search",
        "business_api_lookup",
    }
