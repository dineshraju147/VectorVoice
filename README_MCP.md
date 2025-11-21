# MCP Server for M5 Forecasting Model

This directory contains an MCP (Model Context Protocol) server that exposes the trained M5 time series transformer model as tools accessible through Claude Desktop.

## Overview

The MCP server provides three main tools:

1. **`get_available_items`** - Get a catalog of all available forecasting targets (store-item combinations)
2. **`forecast_item_sales`** - Generate sales forecasts for specific store-item combinations
3. **`visualize_forecast`** - Generate visualization plots of forecast results

## Installation

1. Install dependencies:
```bash
uv sync
# or
pip install -e .
```

2. Ensure the MCP SDK is installed:
```bash
pip install mcp
```

## Configuration

### Claude Desktop Configuration

Add the following to your Claude Desktop configuration file:

**macOS:**
```
~/Library/Application Support/Claude/claude_desktop_config.json
```

**Windows:**
```
%APPDATA%\Claude\claude_desktop_config.json
```

**Linux:**
```
~/.config/Claude/claude_desktop_config.json
```

Example configuration:

```json
{
  "mcpServers": {
    "m5-forecast": {
      "command": "python",
      "args": ["-m", "mcp_server.server"],
      "cwd": "/path/to/m5_forecast_dataset"
    }
  }
}
```

**Important:** Replace `/path/to/m5_forecast_dataset` with the absolute path to your project directory.

### Alternative Configuration (using full path)

If you prefer to use the full path to Python:

```json
{
  "mcpServers": {
    "m5-forecast": {
      "command": "/usr/bin/python3",
      "args": ["-m", "mcp_server.server"],
      "cwd": "/path/to/m5_forecast_dataset"
    }
  }
}
```

## Usage

After configuring Claude Desktop and restarting it, you can use the tools in Claude Desktop:

### Get Available Items

```
List all available items for forecasting.
```

Or with filters:
```
Show me items from store 0 with department 1.
```

### Generate Forecast

```
Forecast sales for store 0, item 0 for the next 12 months.
```

### Visualize Forecast

```
Create a visualization plot for store 0, item 0.
```

## Tool Details

### get_available_items

Returns a catalog of available forecasting targets.

**Parameters:**
- `store_id_encoded` (optional): Filter by store ID
- `item_id_encoded` (optional): Filter by item ID
- `dept_id_encoded` (optional): Filter by department ID
- `cat_id_encoded` (optional): Filter by category ID
- `state_id_encoded` (optional): Filter by state ID
- `limit` (optional): Maximum number of results

**Returns:**
- List of items with metadata (store_id, item_id, total_sales, date_range, etc.)

### forecast_item_sales

Generates sales forecast for a specific store-item combination.

**Parameters:**
- `store_id_encoded` (required): Store identifier
- `item_id_encoded` (required): Item identifier
- `forecast_months` (optional, default: 12): Number of months to forecast

**Returns:**
- Historical data with predictions
- Future forecast with confidence intervals (if quantile model)
- Prediction metrics (MAE, RMSE, MAPE, bias)

### visualize_forecast

Generates visualization plot of forecast results.

**Parameters:**
- `store_id_encoded` (required): Store identifier
- `item_id_encoded` (required): Item identifier
- `forecast_months` (optional, default: 12): Number of months to forecast
- `output_format` (optional, default: "base64"): "file" or "base64"

**Returns:**
- Base64-encoded PNG image (if output_format="base64")
- File path (if output_format="file")

## File Structure

```
mcp_server/
  __init__.py          # Package initialization
  server.py            # Main MCP server entry point
  tools.py             # Tool implementations
  model_loader.py      # Model loading and caching
  forecast_engine.py   # Forecast generation logic
  utils.py             # Utility functions
```

## Model Files

The server expects the following files to exist:

- `model_paths/m5_enhanced_model.pth` - Trained model weights
- `model_paths/m5_enhanced_metadata.pkl` - Model metadata
- `data/m5_daily_processed.pkl` - Preprocessed data
- `config/model_config_enhanced_m5.yaml` - Model configuration
- `config/config_m5.yaml` - Data configuration

## Troubleshooting

### Model Not Loading

If you see errors about model files not found:
1. Ensure you've trained the model using `train.py`
2. Check that model files exist in `model_paths/`
3. Verify the paths in `config/model_config_enhanced_m5.yaml`

### Data Not Found

If you see errors about processed data not found:
1. Run the preprocessor to generate `data/m5_daily_processed.pkl`
2. Check that the file exists and is readable

### MCP Server Not Connecting

1. Verify the configuration file path is correct
2. Check that Python path is correct in the config
3. Ensure the `cwd` path is absolute and correct
4. Restart Claude Desktop after configuration changes
5. Check Claude Desktop logs for error messages

### Import Errors

If you see import errors:
1. Ensure all dependencies are installed: `uv sync` or `pip install -e .`
2. Verify you're using the correct Python environment
3. Check that the project is installed in editable mode: `pip install -e .`

## Development

To test the server locally:

```bash
python -m mcp_server.server
```

The server communicates via stdio, so it's designed to be called by Claude Desktop, not run directly.

## Notes

- The model is loaded once at server startup for efficiency
- All inference runs on CPU (device is set to "cpu")
- Forecasts are generated using autoregressive iteration
- Historical predictions are included in the forecast response for backtesting
- The server handles both quantile and non-quantile models automatically

