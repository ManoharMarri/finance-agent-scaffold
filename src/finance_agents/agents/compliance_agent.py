"""Regulatory compliance and audit agent."""

from typing import Any

from langchain_core.messages import AIMessage

from finance_agents.agents.base import BaseFinanceAgent
from finance_agents.core.state import AgentState
from finance_agents.tools.finance_tools import check_regulatory_restrictions
from finance_agents.utils.logger import get_logger

logger = get_logger(__name__)


class ComplianceAgent(BaseFinanceAgent):
    """Agent for regulatory compliance verification."""

    def __init__(self) -> None:
        super().__init__(
            name="compliance_officer",
            system_prompt="""You are a compliance officer.

Your capabilities:
- Verify SEC, FINRA, and MiFID II compliance
- Check insider trading restrictions and blackout periods
- Ensure proper documentation and audit trail requirements
- Validate suitability and best execution obligations

AUTHORITY: You can APPROVE or BLOCK proposals.
If blocking, provide specific regulatory citations and remediation steps.""",
            temperature=0.0,
            tools=[check_regulatory_restrictions],
        )

    async def ainvoke(self, state: AgentState) -> dict[str, Any]:
        """Execute compliance check."""
        logger.info("compliance_agent_invoked", session=state["session_id"])

        messages = self._build_messages(state)
        memory = state.get("memory_context", {})

        response = await self.chain.ainvoke({
            "messages": messages,
            "memory_context": str(memory),
        })

        # Compliance is terminal - always return to supervisor with status
        approval_status = "APPROVED" if "approve" in str(response.content).lower() else "BLOCKED"

        return {
            "messages": [AIMessage(
                content=f"[Compliance: {approval_status}] {response.content}"
            )],
            "metadata": {
                "compliance_status": approval_status,
                "compliance_reviewed": True,
            },
        }
