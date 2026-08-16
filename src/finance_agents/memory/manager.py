"""Unified memory manager coordinating short and long term storage."""

from typing import Any

from langgraph.store.base import BaseStore

from finance_agents.memory.long_term import LongTermMemory
from finance_agents.utils.logger import get_logger

logger = get_logger(__name__)


class MemoryManager:
    """Coordinates memory access for agents."""

    def __init__(
        self,
        store: BaseStore,
        user_id: str,
    ) -> None:
        self.user_id = user_id
        self.long_term = LongTermMemory(store=store)

    async def get_relevant_context(
        self,
        query: str,
        namespace: str = "global",
    ) -> dict[str, Any]:
        """Retrieve relevant long-term memory for current context."""
        try:
            results = await self.long_term.search(
                namespace=("users", self.user_id, namespace),
                query=query,
                limit=3,
            )

            context = {
                "memories": [
                    {
                        "key": r.key,
                        "value": r.value,
                        "score": r.score,
                    }
                    for r in results
                ],
                "user_id": self.user_id,
            }

            logger.info("memory_retrieved", count=len(results), query=query[:50])
            return context

        except Exception as e:
            logger.error("memory_retrieval_failed", error=str(e))
            return {"memories": [], "error": str(e)}

    async def save_interaction(
        self,
        messages: list[Any],
        namespace: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Persist important interaction patterns to long-term memory."""
        try:
            # Extract key insights (simplified - in production use LLM summarization)
            content = " ".join([str(m.content) for m in messages if hasattr(m, "content")])

            if len(content) > 100:  # Only save substantial interactions
                key = f"interaction_{namespace}_{hash(content) % 10000000}"
                await self.long_term.save(
                    namespace=("users", self.user_id, namespace),
                    key=key,
                    value={
                        "content_preview": content[:500],
                        "metadata": metadata or {},
                    },
                )
                logger.info("interaction_saved", namespace=namespace, key=key)
        except Exception as e:
            logger.error("memory_save_failed", error=str(e))

    async def save_user_fact(
        self,
        fact: str,
        category: str = "preferences",
    ) -> None:
        """Save explicit user fact (e.g., risk tolerance, preferences)."""
        await self.long_term.save(
            namespace=("users", self.user_id, "facts"),
            key=f"{category}_{hash(fact) % 10000000}",
            value={"fact": fact, "category": category},
        )
        logger.info("user_fact_saved", category=category)
