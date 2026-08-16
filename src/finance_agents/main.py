"""Application entry point."""

import asyncio

from finance_agents.config.settings import get_settings
from finance_agents.core.graph import FinanceAgentGraph
from finance_agents.utils.logger import configure_logging, get_logger

logger = get_logger(__name__)


async def main() -> None:
    """Run the finance multi-agent system."""
    configure_logging()
    settings = get_settings()

    logger.info("app_starting", environment=settings.environment)

    graph = FinanceAgentGraph(settings)

    async with graph.lifespan():
        # Example query
        result = await graph.ainvoke(
            message="Analyze AAPL for a potential swing trade and check risk limits",
            thread_id="session-001",
            user_id="trader-001",
            metadata={"request_type": "trade_analysis"},
        )

        # Print final messages
        for msg in result.get("messages", []):
            print(f"\n[{msg.type}] {msg.content[:500]}...")

        logger.info("request_completed", thread_id="session-001")


if __name__ == "__main__":
    asyncio.run(main())
