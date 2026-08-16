"""Pytest configuration and fixtures."""

import pytest
from langchain_core.messages import HumanMessage

from finance_agents.core.state import AgentState


@pytest.fixture
def sample_state() -> AgentState:
    """Create a sample agent state for testing."""
    return {
        "messages": [HumanMessage(content="Test query")],
        "next": "supervisor",
        "current_agent": "supervisor",
        "memory_context": {},
        "tool_results": [],
        "metadata": {},
        "user_id": "test-user",
        "session_id": "test-session",
        "handoff_reason": None,
        "requires_human": False,
    }
