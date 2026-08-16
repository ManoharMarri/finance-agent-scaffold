"""MCP client for discovering and invoking external tools."""

from typing import Any

from mcp import ClientSession
from mcp.client.sse import sse_client

from finance_agents.config.settings import get_settings
from finance_agents.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


class MCPClient:
    """Client for connecting to MCP servers and using their tools."""

    def __init__(self, server_url: str | None = None) -> None:
        self.server_url = server_url or settings.mcp_server_url
        self.session: ClientSession | None = None
        self._tools: list[dict[str, Any]] = []
        self._client = None

    async def connect(self) -> None:
        """Connect to MCP server via SSE."""
        headers = {}
        if settings.mcp_server_token:
            headers["Authorization"] = f"Bearer {settings.mcp_server_token.get_secret_value()}"

        self._client = sse_client(url=self.server_url, headers=headers)
        read, write = await self._client.__aenter__()

        self.session = ClientSession(read, write)
        await self.session.__aenter__()
        await self.session.initialize()

        # Discover tools
        tools_response = await self.session.list_tools()
        self._tools = [
            {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.inputSchema,
            }
            for tool in tools_response.tools
        ]

        logger.info("mcp_connected", tools_count=len(self._tools))

    async def disconnect(self) -> None:
        """Clean disconnect from MCP server."""
        if self.session:
            await self.session.__aexit__(None, None, None)
        if self._client:
            await self._client.__aexit__(None, None, None)
        logger.info("mcp_disconnected")

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        """Call a tool on the MCP server."""
        if not self.session:
            raise RuntimeError("Not connected to MCP server")

        result = await self.session.call_tool(name, arguments=arguments)
        logger.info("mcp_tool_called", tool=name)
        return result

    def list_tools(self) -> list[dict[str, Any]]:
        """List discovered tools."""
        return self._tools.copy()

    async def __aenter__(self) -> "MCPClient":
        await self.connect()
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.disconnect()
