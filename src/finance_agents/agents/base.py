"""Base agent class with tool binding and memory integration."""

from abc import ABC, abstractmethod
from typing import Any

from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

from finance_agents.config.settings import get_settings
from finance_agents.core.state import AgentState
from finance_agents.memory.manager import MemoryManager
from finance_agents.tools.registry import ToolRegistry
from finance_agents.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


class BaseFinanceAgent(ABC):
    """Abstract base for all finance domain agents."""

    def __init__(
        self,
        name: str,
        system_prompt: str,
        model: str | None = None,
        temperature: float = 0.1,
        tools: list | None = None,
    ) -> None:
        self.name = name
        self.system_prompt = system_prompt
        self.tools = tools or []
        self.registry = ToolRegistry()

        self.llm = ChatOpenAI(
            model=model or settings.openai_model,
            temperature=temperature,
            api_key=settings.openai_api_key.get_secret_value(),
        )

        if self.tools:
            self.llm_with_tools = self.llm.bind_tools(self.tools)
        else:
            self.llm_with_tools = self.llm

        self.prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            MessagesPlaceholder(variable_name="messages"),
            (
                "system",
                "Memory Context: {memory_context}\n\n"
                "Use the provided tools when necessary. Be precise and cite sources.",
            ),
        ])

        self.chain = self.prompt | self.llm_with_tools

    @abstractmethod
    async def ainvoke(self, state: AgentState) -> dict[str, Any] | Any:
        """Execute agent logic. May return dict updates or Command for handoff."""
        pass

    def _build_messages(self, state: AgentState) -> list:
        """Prepare message list from state."""
        messages = list(state["messages"])

        # Inject memory context as system context if available
        memory = state.get("memory_context", {})
        if memory and not isinstance(messages[0], SystemMessage):
            # Memory is injected via prompt template, but we can prepend context
            pass

        return messages
