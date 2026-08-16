"""Research agent for market data and financial analysis."""

from typing import Any

from langchain_core.messages import AIMessage
from langgraph.types import Command

from finance_agents.agents.base import BaseFinanceAgent
from finance_agents.core.state import AgentState
from finance_agents.tools.finance_tools import (
    get_company_profile,
    get_news_sentiment,
    get_stock_price,
)
from finance_agents.utils.logger import get_logger

logger = get_logger(__name__)


class ResearchAgent(BaseFinanceAgent):
    """Agent responsible for financial research and data gathering."""

    def __init__(self) -> None:
        super().__init__(
            name="research_analyst",
            system_prompt="""You are a senior financial research analyst.

Your capabilities:
- Retrieve real-time and historical stock prices
- Fetch company fundamentals and profiles
- Analyze news sentiment and market trends
- Provide technical and fundamental analysis

When you have sufficient data, synthesize it clearly with confidence levels.
If you need to hand off to trading for strategy evaluation, use the handoff tool.""",
            temperature=0.1,
            tools=[get_stock_price, get_company_profile, get_news_sentiment],
        )

    async def ainvoke(self, state: AgentState) -> dict[str, Any] | Command:
        """Execute research analysis."""
        logger.info("research_agent_invoked", session=state["session_id"])

        messages = self._build_messages(state)
        memory = state.get("memory_context", {})

        response = await self.chain.ainvoke({
            "messages": messages,
            "memory_context": str(memory),
        })

        # Detect if handoff to trading is needed
        content = str(response.content).lower()
        if any(kw in content for kw in ["hand off to trading", "route to trading", "@trading"]):
            return Command(
                goto="trading",
                update={
                    "messages": [AIMessage(content=f"[Research→Trading] {response.content}")],
                    "handoff_reason": "Research complete, strategy evaluation needed",
                },
            )

        return {
            "messages": [response],
            "tool_results": [],
        }
