"""Shared graph state definition."""

from typing import Annotated, Any, Literal, Sequence, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """Global state shared across all agents in the graph."""

    # Conversation history
    messages: Annotated[Sequence[BaseMessage], add_messages]

    # Routing
    next: Literal["research", "trading", "risk", "compliance", "FINISH"]
    current_agent: str

    # Memory context injected into prompts
    memory_context: dict[str, Any]

    # Tool execution results
    tool_results: list[dict[str, Any]]

    # Session metadata
    metadata: dict[str, Any]
    user_id: str
    session_id: str

    # Handoff state
    handoff_reason: str | None
    requires_human: bool
