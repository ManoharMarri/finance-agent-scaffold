"""Short-term memory using LangGraph checkpointers."""

from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver


class ShortTermMemory:
    """Manages conversation state persistence within a thread.

    Short-term memory stores:
    - Message history for the current session
    - Agent state transitions
    - Tool call results within the thread
    """

    def __init__(self, checkpointer: BaseCheckpointSaver | None = None) -> None:
        self.checkpointer = checkpointer or MemorySaver()

    async def get_thread_state(self, thread_id: str) -> dict[str, Any] | None:
        """Retrieve current state for a thread."""
        config = {"configurable": {"thread_id": thread_id}}
        # Note: Actual retrieval depends on checkpointer implementation
        return None  # Used via graph config

    @staticmethod
    async def create_postgres_saver(conn_string: str) -> AsyncPostgresSaver:
        """Factory for Postgres-backed short-term memory."""
        saver = AsyncPostgresSaver.from_conn_string(conn_string)
        await saver.setup()
        return saver
