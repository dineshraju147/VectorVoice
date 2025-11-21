# MCP Server Quick Start Guide

## Prerequisites

1. **Trained Model**: Ensure you have trained the model using `train.py`
   - Model files should exist in `model_paths/`
   - Metadata file: `model_paths/m5_enhanced_metadata.pkl`
   - Model weights: `model_paths/m5_enhanced_model.pth`

2. **Processed Data**: Ensure preprocessed data exists
   - File: `data/m5_daily_processed.pkl`

3. **Python Environment**: Python 3.10+ with dependencies installed

## Installation Steps

### 1. Install MCP SDK

The MCP SDK package name may vary. Try one of these:

```bash
# Option 1: Standard MCP package
pip install mcp

# Option 2: Anthropic's MCP package
pip install anthropic-mcp

# Option 3: If using uv
uv add mcp
```

**Note**: If the package name is different, check the [MCP documentation](https://modelcontextprotocol.io) for the correct package name.

### 2. Install Project Dependencies

```bash
# Using uv (recommended)
uv sync

# Or using pip
pip install -e .
```

### 3. Configure Claude Desktop

1. Locate your Claude Desktop config file:
   - **macOS**: `~/Library/Application Support/Claude/claude_desktop_config.json`
   - **Windows**: `%APPDATA%\Claude\claude_desktop_config.json`
   - **Linux**: `~/.config/Claude/claude_desktop_config.json`

2. If the file doesn't exist, create it with this structure:

```json
{
  "mcpServers": {}
}
```

3. Add the MCP server configuration:

```json
{
  "mcpServers": {
    "m5-forecast": {
      "command": "python",
      "args": ["-m", "mcp_server.server"],
      "cwd": "/absolute/path/to/m5_forecast_dataset"
    }
  }
}
```

**Important**: Replace `/absolute/path/to/m5_forecast_dataset` with the **absolute path** to your project directory.

4. **Restart Claude Desktop** after making changes.

### 4. Verify Installation

1. Open Claude Desktop
2. Check if the MCP server is connected (look for connection status)
3. Try asking Claude:
   ```
   List available items for forecasting
   ```

## Testing the Server

You can test the server tools directly in Python:

```python
from mcp_server.tools import get_available_items, forecast_item_sales

# Get available items
items = get_available_items(limit=10)
print(f"Found {items['total_count']} items")

# Generate forecast
forecast = forecast_item_sales(
    store_id_encoded=0,
    item_id_encoded=0,
    forecast_months=6
)
print(f"Forecast generated for {len(forecast['forecast_data'])} days")
```

## Troubleshooting

### "MCP SDK not installed" Error

- Install the MCP SDK: `pip install mcp` or `pip install anthropic-mcp`
- Check which package name works for your MCP SDK version

### "Model not found" Error

- Ensure you've run `train.py` to train the model
- Check that files exist in `model_paths/`
- Verify paths in `config/model_config_enhanced_m5.yaml`

### "Data not found" Error

- Run the preprocessor to generate `data/m5_daily_processed.pkl`
- Check file permissions

### Server Not Connecting in Claude Desktop

1. **Check Python Path**: Ensure `python` in config points to the correct Python with dependencies
2. **Check Working Directory**: Use absolute path for `cwd`
3. **Check Logs**: Look for error messages in Claude Desktop logs
4. **Test Manually**: Run `python -m mcp_server.server` to see if there are import errors

### Import Errors

- Ensure project is installed: `pip install -e .`
- Check Python environment matches the one used in Claude Desktop config
- Verify all dependencies in `pyproject.toml` are installed

## Usage Examples

### Get Available Items

```
User: Show me all available items for forecasting
Claude: [Uses get_available_items tool]
```

### Generate Forecast

```
User: Forecast sales for store 0, item 0 for the next 6 months
Claude: [Uses forecast_item_sales tool]
```

### Visualize Forecast

```
User: Create a plot showing the forecast for store 0, item 0
Claude: [Uses visualize_forecast tool]
```

## Next Steps

- Read `README_MCP.md` for detailed documentation
- Check `ai_docs/mcp_server_implementation_task.md` for implementation details
- Customize tools in `mcp_server/tools.py` if needed


