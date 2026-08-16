"""Tests for graph construction and routing."""

import pytest


@pytest.mark.asyncio
async def test_graph_compilation():
    """Test that the graph compiles without errors."""
    from finance_agents.config.settings import Settings
    from finance_agents.core.graph import FinanceAgentGraph

    settings = Settings(
        OPENAI_API_KEY="sk-test",
        DATABASE_URL="postgresql://test:test@localhost/test",
        REDIS_URL="redis://localhost:6379/0",
        MCP_SERVER_URL="http://localhost:3000",
    )

    graph = FinanceAgentGraph(settings)
    assert graph.supervisor is not None
    assert len(graph.supervisor.MEMBERS) == 4


def test_supervisor_routing():
    """Test supervisor routing logic."""
    from finance_agents.core.supervisor import Supervisor

    sup = Supervisor()
    assert "research" in sup.MEMBERS
    assert "trading" in sup.MEMBERS
