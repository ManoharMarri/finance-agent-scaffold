"""LangGraph construction with memory, handoffs, and conditional routing."""

from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.postgres.aio import AsyncPostgresStore
from langgraph.types import Command

from finance_agents.agents.compliance_agent import ComplianceAgent
from finance_agents.agents.research_agent import ResearchAgent
from finance_agents.agents.risk_agent import RiskAgent
from finance_agents.agents.trading_agent import TradingAgent
from finance_agents.config.settings import Settings, get_settings
from finance_agents.core.state import AgentState
from finance_agents.core.supervisor import Supervisor
from finance_agents.memory.manager import MemoryManager
from finance_agents.utils.logger import get_logger

logger = get_logger(__name__)


class FinanceAgentGraph:
    """Production multi-agent graph with persistence and memory."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.supervisor = Supervisor()
        self.memory_manager: MemoryManager | None = None
        self.checkpointer: AsyncPostgresSaver | None = None
        self.store: AsyncPostgresStore | None = None
        self._graph: StateGraph | None = None
        self._compiled = None

        # Agent instances
        self.research = ResearchAgent()
        self.trading = TradingAgent()
        self.risk = RiskAgent()
        self.compliance = ComplianceAgent()

    @asynccontextmanager
    async def lifespan(self) -> AsyncGenerator[None, None]:
        """Initialize and cleanup graph resources."""
        # Initialize Postgres checkpointer (short-term memory)
        self.checkpointer = AsyncPostgresSaver.from_conn_string(
            str(self.settings.database_url)
        )
        await self.checkpointer.setup()

        # Initialize Postgres store (long-term memory)
        self.store = AsyncPostgresStore.from_conn_string(
            str(self.settings.database_url)
        )
        await self.store.setup()

        # Memory manager
        self.memory_manager = MemoryManager(
            store=self.store,
            user_id="default",
        )

        # Build graph
        self._build_graph()

        logger.info("graph_initialized")
        try:
            yield
        finally:
            await self.checkpointer.aclose()
            await self.store.aclose()
            logger.info("graph_shutdown")

    def _build_graph(self) -> None:
        """Construct the StateGraph with all agents and routing."""
        builder = StateGraph(AgentState)

        # Add nodes
        builder.add_node("supervisor", self.supervisor)
        builder.add_node("research", self._agent_node("research", self.research))
        builder.add_node("trading", self._agent_node("trading", self.trading))
        builder.add_node("risk", self._agent_node("risk", self.risk))
        builder.add_node("compliance", self._agent_node("compliance", self.compliance))

        # Add edges: All agents report back to supervisor
        for member in Supervisor.MEMBERS:
            builder.add_edge(member, "supervisor")

        # Conditional routing from supervisor
        builder.add_conditional_edges(
            "supervisor",
            lambda state: state["next"],
            {
                "research": "research",
                "trading": "trading",
                "risk": "risk",
                "compliance": "compliance",
                "FINISH": END,
            },
        )

        # Entry point
        builder.add_edge(START, "supervisor")

        # Compile with checkpointer for short-term memory
        self._compiled = builder.compile(
            checkpointer=self.checkpointer,
            store=self.store,
            interrupt_before=[],  # Can add human-in-the-loop here
        )

    def _agent_node(self, name: str, agent: Any):
        """Wrap an agent to handle memory injection and handoffs."""

        async def node(state: AgentState) -> Command | dict:
            # Inject long-term memory into state
            if self.memory_manager:
                memory_context = await self.memory_manager.get_relevant_context(
                    query=str(state["messages"][-1].content),
                    namespace=name,
                )
                state["memory_context"] = memory_context

            # Execute agent
            result = await agent.ainvoke(state)

            # Save to long-term memory
            if self.memory_manager and "messages" in result:
                await self.memory_manager.save_interaction(
                    messages=result["messages"],
                    namespace=name,
                    metadata={"agent": name},
                )

            # Handle handoffs: agents can return Command(goto=...) for direct handoff
            if isinstance(result, Command):
                return result

            # Standard return with updated current_agent
            return {
                **result,
                "current_agent": name,
            }

        return node

    async def ainvoke(
        self,
        message: str,
        thread_id: str,
        user_id: str = "anonymous",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Invoke the graph asynchronously."""
        if not self._compiled:
            raise RuntimeError("Graph not initialized. Use 'lifespan' context manager.")

        config = {
            "configurable": {
                "thread_id": thread_id,
                "user_id": user_id,
            },
            "metadata": metadata or {},
        }

        initial_state: AgentState = {
            "messages": [HumanMessage(content=message)],
            "next": "supervisor",
            "current_agent": "supervisor",
            "memory_context": {},
            "tool_results": [],
            "metadata": {},
            "user_id": user_id,
            "session_id": thread_id,
            "handoff_reason": None,
            "requires_human": False,
        }

        result = await self._compiled.ainvoke(initial_state, config=config)
        return result

    def get_graph_visualization(self) -> bytes:
        """Get Mermaid diagram of the graph."""
        if not self._compiled:
            raise RuntimeError("Graph not compiled")
        return self._compiled.get_graph().draw_mermaid_png()
