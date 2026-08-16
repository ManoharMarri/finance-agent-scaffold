"""Tests for tool authentication and execution."""

import pytest

from finance_agents.tools.auth import AuthContext, AuthMethod, authenticator


@pytest.mark.asyncio
async def test_auth_failure():
    """Test that unauthorized tool access is blocked."""
    context = AuthContext(
        method=AuthMethod.API_KEY,
        credentials={"service": "unknown", "key": "wrong"},
    )

    result = await authenticator.authorize("get_stock_price", context)
    assert result is False


def test_tool_registry():
    """Test tool registration."""
    from finance_agents.tools.registry import ToolRegistry
    from finance_agents.tools.finance_tools import get_stock_price

    registry = ToolRegistry()
    registry.register(get_stock_price, name="test_price")

    assert "test_price" in registry.list_tools()
