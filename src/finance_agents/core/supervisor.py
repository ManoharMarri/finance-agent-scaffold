"""Supervisor agent for orchestrating multi-agent handoffs."""

from typing import Literal

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from finance_agents.config.settings import get_settings
from finance_agents.core.state import AgentState
from finance_agents.utils.logger import get_logger

logger = get_logger(__name__)

settings = get_settings()


class RouterDecision(BaseModel):
    """Structured output from supervisor routing decision."""

    next_agent: Literal["research", "trading", "risk", "compliance", "FINISH"] = Field(
        ..., description="The next agent to route to, or FINISH if complete"
    )
    reasoning: str = Field(..., description="Brief reasoning for the routing decision")
    requires_clarification: bool = Field(
        False, description="Whether user clarification is needed before proceeding"
    )


class Supervisor:
    """Orchestrates agent selection and workflow routing."""

    MEMBERS = ["research", "trading", "risk", "compliance"]

    def __init__(self) -> None:
        self.llm = ChatOpenAI(
            model=settings.openai_model,
            temperature=0.0,
            api_key=settings.openai_api_key.get_secret_value(),
        ).with_structured_output(RouterDecision)

        self.prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                f"""You are a workflow supervisor managing these specialized financial agents: {', '.join(self.MEMBERS)}.

Your job is to analyze the conversation and route to the most appropriate next agent.

ROUTING RULES:
- research: Market data, fundamental/technical analysis, news research
- trading: Strategy evaluation, execution planning, order analysis
- risk: Risk metrics, portfolio exposure, limit checking, stress testing
- compliance: Regulatory checks, audit trails, restriction verification
- FINISH: Only when the user's request is fully resolved

If an agent has just completed work, review their output and either:
1. Route to another agent if more analysis is needed
2. Return FINISH if the task is complete
3. Route back to the same agent if their output was insufficient

Always consider the full conversation history. Be concise in reasoning.""",
            ),
            MessagesPlaceholder(variable_name="messages"),
            (
                "system",
                "Based on the conversation above, decide the next step. "
                "If the user's request is fully answered, respond with FINISH.",
            ),
        ])

        self.chain = self.prompt | self.llm

    def __call__(self, state: AgentState) -> dict:
        """Invoke supervisor routing decision."""
        logger.info(
            "supervisor_routing",
            current_agent=state.get("current_agent"),
            message_count=len(state["messages"]),
        )

        decision: RouterDecision = self.chain.invoke({"messages": state["messages"]})

        logger.info(
            "supervisor_decision",
            next_agent=decision.next_agent,
            reasoning=decision.reasoning,
        )

        return {
            "next": decision.next_agent,
            "metadata": {
                **state.get("metadata", {}),
                "supervisor_reasoning": decision.reasoning,
                "requires_clarification": decision.requires_clarification,
            },
        }
