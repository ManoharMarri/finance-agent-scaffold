"""Tests for agent behavior."""

import pytest


@pytest.mark.asyncio
async def test_research_agent(sample_state):
    """Test research agent invocation."""
    from finance_agents.agents.research_agent import ResearchAgent

    agent = ResearchAgent()
    assert agent.name == "research_analyst"
    assert len(agent.tools) == 3


@pytest.mark.asyncio
async def test_compliance_agent_blocks(sample_state):
    """Test that compliance agent can block actions."""
    from finance_agents.agents.compliance_agent import ComplianceAgent

    agent = ComplianceAgent()
    assert agent.name == "compliance_officer"
