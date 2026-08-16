"""Adapter converting MCP tools to LangChain tools."""

from typing import Any

from langchain_core.tools import StructuredTool

from finance_agents.mcp.client import MCPClient
from finance_agents.utils.logger import get_logger

logger = get_logger(__name__)


class MCPToolAdapter:
    """Adapts MCP server tools for use with LangChain/LangGraph."""

    def __init__(self, client: MCPClient) -> None:
        self.client = client

    async def discover_and_convert(self) -> list[StructuredTool]:
        """Discover MCP tools and convert to LangChain tools."""
        mcp_tools = self.client.list_tools()
        langchain_tools: list[StructuredTool] = []

        for tool_info in mcp_tools:
            tool = self._create_langchain_tool(tool_info)
            langchain_tools.append(tool)
            logger.info("mcp_tool_adapted", name=tool_info["name"])

        return langchain_tools

    def _create_langchain_tool(self, tool_info: dict[str, Any]) -> StructuredTool:
        """Create a LangChain tool from MCP tool metadata."""
        name = tool_info["name"]
        description = tool_info["description"]
        schema = tool_info["parameters"]

        async def tool_func(**kwargs: Any) -> Any:
            result = await self.client.call_tool(name, kwargs)
            if result.content:
                return result.content[0].text
            return str(result)

        from pydantic import BaseModel, create_model

        properties = schema.get("properties", {})
        required = schema.get("required", [])
        fields = {}

        for prop_name, prop_schema in properties.items():
            field_type = self._json_schema_to_python_type(prop_schema)
            default = ... if prop_name in required else None
            fields[prop_name] = (field_type, default)

        args_model = create_model(f"{name}_args", **fields)

        return StructuredTool.from_function(
            coroutine=tool_func,
            name=name,
            description=description,
            args_schema=args_model,
        )

    def _json_schema_to_python_type(self, schema: dict[str, Any]) -> type:
        """Convert JSON schema type to Python type."""
        type_map = {
            "string": str,
            "integer": int,
            "number": float,
            "boolean": bool,
            "array": list,
            "object": dict,
        }
        return type_map.get(schema.get("type"), Any)
