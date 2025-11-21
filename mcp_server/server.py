"""
MCP Server for M5 Time Series Transformer Forecasting Model.
"""
import asyncio
import sys
from typing import Any, Sequence

try:
    from mcp.server import Server
    from mcp.server.stdio import stdio_server
    from mcp.types import Tool, TextContent, ImageContent
except ImportError:
    try:
        from mcp import Server, stdio_server, Tool, TextContent, ImageContent
    except ImportError:
        print("Error: MCP SDK not installed.", file=sys.stderr)
        sys.exit(1)

from .tools import get_available_items, forecast_and_plot
from .model_loader import ModelLoader

app = Server("m5-forecast-server")

@app.list_tools()
async def list_tools() -> list[Tool]:
    """List available MCP tools."""
    return [
        Tool(
            name="get_available_items",
            description="Get available forecasting targets.",
            inputSchema={
                "type": "object",
                "properties": {
                    "store_id_encoded": {"type": "integer"},
                    "item_id_encoded": {"type": "integer"},
                    "sample_size": {"type": "integer", "default": 10}
                }
            }
        ),
        Tool(
            name="forecast_and_plot",
            description="Generate forecast plot using core predict.py logic.",
            inputSchema={
                "type": "object",
                "properties": {
                    "store_id_encoded": {"type": "integer"},
                    "item_id_encoded": {"type": "integer"},
                    "forecast_months": {"type": "integer", "default": 12}
                },
                "required": ["store_id_encoded", "item_id_encoded"]
            }
        )
    ]

@app.call_tool()
async def call_tool(name: str, arguments: dict[str, Any]) -> Sequence[TextContent | ImageContent]:
    import json
    try:
        if name == "get_available_items":
            result = get_available_items(**arguments)
            return [TextContent(type="text", text=json.dumps(result, indent=2))]
        
        elif name == "forecast_and_plot":
            result = forecast_and_plot(**arguments)
            if result.get("type") == "image":
                return [
                    ImageContent(type="image", data=result["data"], mimeType=result["mimeType"]),
                    TextContent(type="text", text=json.dumps(result.get("metadata", {}), indent=2))
                ]
            else:
                return [TextContent(type="text", text=result.get("text", "Error"))]
        
        else:
            raise ValueError(f"Unknown tool: {name}")
    
    except Exception as e:
        return [TextContent(type="text", text=f"Error: {str(e)}")]

async def main():
    try:
        loader = ModelLoader()
        loader.load_model()
    except Exception:
        pass
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())

if __name__ == "__main__":
    asyncio.run(main())