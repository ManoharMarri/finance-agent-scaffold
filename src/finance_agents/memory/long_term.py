"""Long-term memory using LangGraph Store for cross-thread persistence."""

from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from langgraph.store.base import BaseStore, Item, SearchItem
from langgraph.store.memory import InMemoryStore
from langgraph.store.postgres.aio import AsyncPostgresStore


class LongTermMemory:
    """Semantic memory persisting across sessions.

    Stores:
    - User preferences and risk profiles
    - Past analysis conclusions
    - Entity relationships (e.g., "AAPL is tech growth stock")
    - Agent learnings and corrections
    """

    def __init__(
        self,
        store: BaseStore | None = None,
        embeddings: Embeddings | None = None,
    ) -> None:
        self.store = store or InMemoryStore()
        self.embeddings = embeddings or OpenAIEmbeddings(model="text-embedding-3-small")

    async def save(
        self,
        namespace: tuple[str, ...],
        key: str,
        value: dict[str, Any],
    ) -> None:
        """Save an item to long-term memory with embedding."""
        # Generate embedding for the value content
        content_str = str(value)
        embedding = await self.embeddings.aembed_query(content_str)

        await self.store.aput(
            namespace=namespace,
            key=key,
            value={**value, "_embedding": embedding},
        )

    async def search(
        self,
        namespace: tuple[str, ...],
        query: str,
        limit: int = 5,
    ) -> list[SearchItem]:
        """Semantic search across memory."""
        query_embedding = await self.embeddings.aembed_query(query)

        results = await self.store.asearch(
            namespace=namespace,
            query=query_embedding,
            limit=limit,
        )
        return results

    async def get(self, namespace: tuple[str, ...], key: str) -> Item | None:
        """Retrieve specific item by key."""
        return await self.store.aget(namespace=namespace, key=key)

    @staticmethod
    async def create_postgres_store(conn_string: str) -> AsyncPostgresStore:
        """Factory for Postgres-backed long-term memory."""
        store = AsyncPostgresStore.from_conn_string(conn_string)
        await store.setup()
        return store
