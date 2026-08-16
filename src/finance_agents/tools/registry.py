"""Tool registry with metadata, auth, and execution tracking."""

from typing import Any, Callable

from langchain_core.tools import BaseTool, StructuredTool

from finance_agents.utils.logger import get_logger

logger = get_logger(__name__)


class ToolRegistry:
    """Registry for managing agent tools."""

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}
        self._metadata: dict[str, dict[str, Any]] = {}

    def register(
        self,
        tool: BaseTool | Callable,
        name: str | None = None,
        description: str | None = None,
        requires_auth: bool = False,
        auth_service: str | None = None,
    ) -> None:
        """Register a tool with optional metadata."""
        if isinstance(tool, Callable) and not isinstance(tool, BaseTool):
            tool = StructuredTool.from_function(
                func=tool,
                name=name or tool.__name__,
                description=description or tool.__doc__ or "",
            )

        tool_name = name or tool.name
        self._tools[tool_name] = tool
        self._metadata[tool_name] = {
            "requires_auth": requires_auth,
            "auth_service": auth_service,
            "call_count": 0,
            "error_count": 0,
        }

        logger.info("tool_registered", name=tool_name)

    def get(self, name: str) -> BaseTool:
        """Retrieve tool by name."""
        if name not in self._tools:
            raise KeyError(f"Tool '{name}' not found in registry")
        return self._tools[name]

    def list_tools(self) -> list[str]:
        """List all registered tool names."""
        return list(self._tools.keys())

    def get_tools_for_agent(self, agent_name: str) -> list[BaseTool]:
        """Get tools available to a specific agent."""
        return list(self._tools.values())

    async def execute(
        self,
        name: str,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Execute a tool with tracking."""
        tool = self.get(name)
        meta = self._metadata[name]

        try:
            meta["call_count"] += 1
            result = await tool.ainvoke(*args, **kwargs) if hasattr(tool, "ainvoke") else tool.invoke(*args, **kwargs)
            logger.info("tool_executed", name=name, args=str(args)[:100])
            return result
        except Exception as e:
            meta["error_count"] += 1
            logger.error("tool_execution_failed", name=name, error=str(e))
            raise
