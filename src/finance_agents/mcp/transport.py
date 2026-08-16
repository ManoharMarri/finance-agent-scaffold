"""MCP transport layer implementations."""

from typing import Any

from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client


class TransportFactory:
    """Factory for creating MCP transports."""

    @staticmethod
    async def create_sse_transport(url: str, headers: dict[str, str] | None = None) -> Any:
        """Create SSE transport for MCP server connection."""
        return sse_client(url=url, headers=headers or {})

    @staticmethod
    async def create_stdio_transport(command: str, args: list[str] | None = None) -> Any:
        """Create stdio transport for local MCP server."""
        return stdio_client(command=command, args=args or [])
