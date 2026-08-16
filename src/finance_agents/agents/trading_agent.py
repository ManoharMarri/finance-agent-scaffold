"""Trading strategy and execution analysis agent."""

from typing import Any

from langchain_core.messages import AIMessage
from langgraph.types import Command

from finance_agents.agents.base import BaseFinanceAgent
from finance_agents.core.state import AgentState
from finance_agents.tools.finance_tools import analyze_technical_indicators
from finance_agents.utils.logger import get_logger

logger = get_logger(__name__)


class TradingAgent(BaseFinanceAgent):
    """Agent for trading strategy evaluation and execution planning."""

    def __init__(self) -> None:
        super().__init__(
            name="trading_strategist",
            system_prompt="""You are a quantitative trading strategist.

Your capabilities:
- Analyze technical indicators (RSI, MACD, Bollinger Bands, etc.)
- Evaluate entry/exit strategies and position sizing
- Assess market microstructure and execution quality
- Calculate expected returns and Sharpe ratios

CRITICAL: You NEVER execute actual trades. You only provide analysis and recommendations.
Always route to risk management before finalizing any strategy.""",
            temperature=0.2,
            tools=[analyze_technical_indicators],
        )

    async def ainvoke(self, state: AgentState) -> dict[str, Any] | Command:
        """Execute trading analysis."""
        logger.info("trading_agent_invoked", session=state["session_id"])

        messages = self._build_messages(state)
        memory = state.get("memory_context", {})

        response = await self.chain.ainvoke({
            "messages": messages,
            "memory_context": str(memory),
        })

        # Auto-handoff to risk after strategy formulation
        content = str(response.content).lower()
        if any(kw in content for kw in ["strategy", "recommendation", "position"]):
            if "risk" not in content:  # Avoid infinite loops
                return Command(
                    goto="risk",
                    update={
                        "messages": [AIMessage(content=f"[Trading→Risk] {response.content}")],
                        "handoff_reason": "Strategy formulated, risk assessment required",
                    },
                )

        return {"messages": [response]}
