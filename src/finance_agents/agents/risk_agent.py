"""Risk assessment and portfolio risk management agent."""

from typing import Any

from langchain_core.messages import AIMessage
from langgraph.types import Command

from finance_agents.agents.base import BaseFinanceAgent
from finance_agents.core.state import AgentState
from finance_agents.tools.finance_tools import calculate_var, stress_test_portfolio
from finance_agents.utils.logger import get_logger

logger = get_logger(__name__)


class RiskAgent(BaseFinanceAgent):
    """Agent for risk metrics and limit monitoring."""

    def __init__(self) -> None:
        super().__init__(
            name="risk_manager",
            system_prompt="""You are a chief risk officer.

Your capabilities:
- Calculate Value-at-Risk (VaR) and Conditional VaR (CVaR)
- Run stress tests and scenario analysis
- Monitor concentration risk and correlation exposure
- Enforce risk limits and flag violations

SEVERITY LEVELS:
- GREEN: Within all limits
- YELLOW: Approaching limits, caution advised
- RED: Limit breach, action required

If risk is acceptable, route to compliance for final approval.
If risk is unacceptable, return to trading with specific constraints.""",
            temperature=0.0,
            tools=[calculate_var, stress_test_portfolio],
        )

    async def ainvoke(self, state: AgentState) -> dict[str, Any] | Command:
        """Execute risk assessment."""
        logger.info("risk_agent_invoked", session=state["session_id"])

        messages = self._build_messages(state)
        memory = state.get("memory_context", {})

        response = await self.chain.ainvoke({
            "messages": messages,
            "memory_context": str(memory),
        })

        content = str(response.content).lower()

        # Route based on risk severity
        if "red" in content or "breach" in content or "violation" in content:
            return Command(
                goto="trading",
                update={
                    "messages": [AIMessage(content=f"[Risk→Trading] {response.content}")],
                    "handoff_reason": "Risk limits breached, strategy revision required",
                },
            )
        elif "green" in content or "acceptable" in content:
            return Command(
                goto="compliance",
                update={
                    "messages": [AIMessage(content=f"[Risk→Compliance] {response.content}")],
                    "handoff_reason": "Risk approved, compliance check required",
                },
            )

        return {"messages": [response]}
