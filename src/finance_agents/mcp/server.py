"""MCP server exposing finance tools to external clients."""

from typing import Any

from mcp.server import Server
from mcp.server.sse import SseServerTransport
from mcp.types import TextContent, Tool

from finance_agents.tools.finance_tools import (
    calculate_var,
    check_regulatory_restrictions,
    get_stock_price,
)
from finance_agents.utils.logger import get_logger

logger = get_logger(__name__)

# Create MCP server instance
mcp_server = Server("finance-agents-server")


@mcp_server.list_tools()
async def list_tools() -> list[Tool]:
    """Expose available finance tools."""
    return [
        Tool(
            name="get_stock_price",
            description="Get current stock price for a ticker",
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "Stock ticker symbol"},
                },
                "required": ["ticker"],
            },
        ),
        Tool(
            name="calculate_var",
            description="Calculate portfolio Value-at-Risk",
            inputSchema={
                "type": "object",
                "properties": {
                    "portfolio_value": {"type": "number"},
                    "positions": {"type": "array"},
                    "confidence": {"type": "number", "default": 0.95},
                },
                "required": ["portfolio_value", "positions"],
            },
        ),
        Tool(
            name="check_compliance",
            description="Check regulatory compliance",
            inputSchema={
                "type": "object",
                "properties": {
                    "action": {"type": "string"},
                    "ticker": {"type": "string"},
                    "user_id": {"type": "string"},
                },
                "required": ["action", "ticker", "user_id"],
            },
        ),
    ]


@mcp_server.call_tool()
async def call_tool(name: str, arguments: Any) -> list[TextContent]:
    """Handle tool execution from MCP clients."""
    logger.info("mcp_server_tool_call", tool=name, args=arguments)

    try:
        if name == "get_stock_price":
            result = await get_stock_price.ainvoke(arguments)
            return [TextContent(type="text", text=str(result))]

        elif name == "calculate_var":
            result = await calculate_var.ainvoke(arguments)
            return [TextContent(type="text", text=str(result))]

        elif name == "check_compliance":
            result = await check_regulatory_restrictions.ainvoke(arguments)
            return [TextContent(type="text", text=str(result))]

        else:
            return [TextContent(type="text", text=f"Unknown tool: {name}")]

    except Exception as e:
        logger.error("mcp_tool_error", tool=name, error=str(e))
        return [TextContent(type="text", text=f"Error: {str(e)}")]


async def run_sse_server(host: str = "0.0.0.0", port: int = 3000) -> None:
    """Run the MCP server with SSE transport."""
    from starlette.applications import Starlette
    from starlette.routing import Route
    import uvicorn

    sse = SseServerTransport("/messages/")

    async def handle_sse(request: Any) -> None:
        async with sse.connect_session(request.scope, request.receive, request._send) as streams:
            await mcp_server.run(
                streams[0],
                streams[1],
                mcp_server.create_initialization_options(),
            )

    app = Starlette(
        debug=True,
        routes=[
            Route("/sse", endpoint=handle_sse),
            Route("/messages/", endpoint=sse.handle_post_message, methods=["POST"]),
        ],
    )

    uvicorn.run(app, host=host, port=port)
