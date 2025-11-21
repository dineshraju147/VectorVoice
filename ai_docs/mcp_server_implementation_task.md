# MCP Server Implementation Task for M5 Forecasting Model

## 1. Task Overview

### Task Title
**Title:** Build MCP Server for M5 Time Series Transformer Forecasting Model

### Goal Statement
**Goal:** Create a Model Context Protocol (MCP) server that exposes the trained M5 forecasting transformer model as accessible tools through Claude Desktop. This will enable users to query available forecasting targets and generate sales forecasts directly from Claude Desktop, with results formatted as JSON for visualization in Cursor.

---

## 2. Project Analysis & Current State

### Technology & Architecture
- **Frameworks & Versions:** 
  - PyTorch >= 2.0.0
  - Python >= 3.10.13
  - MCP SDK (to be added)
- **Language:** Python 3.10+
- **Model Architecture:** Enhanced Transformer with quantile/Tweedie/MSE loss support
- **Data Format:** Pickle files for processed data, PyTorch checkpoints for models
- **Key Architectural Patterns:** 
  - Model Context Protocol (MCP) server pattern
  - Tool-based API design
  - JSON-based response format

### Current State
- **Existing Model:** `model/time_transformer.py` - EnhancedForecastingModel with quantile/Tweedie/MSE loss support
- **Training Script:** `train.py` - Handles model training and saves metadata
- **Prediction Script:** `predict.py` - Standalone CLI script for forecasting
- **Model Files:** 
  - `model_paths/m5_enhanced_model.pth` - Trained model weights
  - `model_paths/m5_enhanced_metadata.pkl` - Model metadata, normalization stats, configs
- **Data Files:**
  - `data/m5_daily_processed.pkl` - Preprocessed time series data
  - `config/model_config_enhanced_m5.yaml` - Model configuration
  - `config/config_m5.yaml` - Data configuration

**What's Missing:**
- MCP server implementation
- Tool definitions for Claude Desktop integration
- JSON-formatted forecast output
- Catalog/listing functionality for available items

---

## 3. Context & Problem Definition

### Problem Statement
Currently, users must run the `predict.py` script from the command line with specific arguments to generate forecasts. This requires:
1. Knowledge of available store_id_encoded and item_id_encoded values
2. Manual command-line execution
3. Separate visualization steps
4. No programmatic access from AI assistants

The MCP server will solve this by:
- Providing a discoverable catalog of available forecasting targets
- Enabling programmatic forecast generation through Claude Desktop
- Returning structured JSON that can be visualized in Cursor
- Handling edge cases gracefully (missing items, invalid IDs)

### Success Criteria
- [ ] MCP server successfully starts and connects to Claude Desktop
- [ ] `get_available_items` tool returns a catalog of all available store-item combinations
- [ ] `forecast_item_sales` tool generates forecasts and returns JSON results
- [ ] Forecast JSON includes historical data, predictions, confidence intervals (if quantile), and dates
- [ ] Server handles edge cases (missing items, invalid IDs) with clear error messages
- [ ] Visualization tool (optional) generates plot files or returns base64-encoded images
- [ ] Server can be configured in Claude Desktop config file

---

## 4. Development Mode Context

### Development Mode Context
- **🚨 Project Stage:** Production-ready model, adding MCP integration layer
- **Breaking Changes:** None - this is a new addition, doesn't modify existing code
- **Data Handling:** Must preserve existing data formats and model loading logic
- **User Base:** Data scientists and analysts using Claude Desktop for forecasting queries
- **Priority:** Stability and correctness over speed (inference is already optimized)

---

## 5. Technical Requirements

### Functional Requirements

#### Tool 1: `get_available_items`
- **Purpose:** Return a catalog of all available forecasting targets
- **Input:** Optional filters (store_id, item_id, dept_id, cat_id, state_id)
- **Output:** JSON array of items with:
  - `store_id_encoded`: Store identifier
  - `item_id_encoded`: Item identifier
  - `series_id`: Unique time series ID (store-item combination)
  - `dept_id_encoded`: Department identifier
  - `cat_id_encoded`: Category identifier
  - `state_id_encoded`: State identifier
  - `total_sales`: Total historical sales (for ranking)
  - `date_range`: First and last available dates
  - `num_days`: Number of historical data points
- **Behavior:**
  - Load preprocessed data from `data/m5_daily_processed.pkl`
  - Group by store_id_encoded and item_id_encoded
  - Aggregate metadata (sales totals, date ranges)
  - Apply optional filters
  - Return sorted by total_sales (descending) by default
  - Handle missing data file gracefully

#### Tool 2: `forecast_item_sales`
- **Purpose:** Generate sales forecast for a specific store-item combination
- **Input:**
  - `store_id_encoded` (required): Store identifier
  - `item_id_encoded` (required): Item identifier
  - `forecast_months` (optional, default=12): Number of months to forecast
- **Output:** JSON object with:
  - `series_info`: Store/item identifiers and metadata
  - `historical_data`: Array of {date, sales, prediction_q50, prediction_q10, prediction_q90} (if quantile)
  - `forecast_data`: Array of {date, forecast_q50, forecast_q10, forecast_q90, confidence_interval} (if quantile)
  - `metrics`: Historical prediction metrics (MAE, RMSE, MAPE, bias)
  - `forecast_metadata`: Loss type, forecast horizon, model info
- **Behavior:**
  - Load model and metadata from `model_paths/`
  - Load preprocessed data and filter to target series
  - Run inference using existing `autoregressive_forecast` logic
  - Denormalize predictions (handle log1p transform)
  - Convert to original sales space (expm1)
  - Calculate metrics on historical predictions
  - Return structured JSON
  - Handle missing items with clear error messages

#### Tool 3: `visualize_forecast` (Optional but Recommended)
- **Purpose:** Generate visualization of forecast results
- **Input:**
  - `store_id_encoded` (required)
  - `item_id_encoded` (required)
  - `forecast_months` (optional, default=12)
  - `output_format` (optional, "file" or "base64", default="base64")
- **Output:**
  - If `output_format="file"`: Path to saved PNG file
  - If `output_format="base64"`: Base64-encoded PNG image string
- **Behavior:**
  - Reuse `plot_enhanced_forecast` logic from `predict.py`
  - Generate plot with historical data, predictions, and forecast
  - Return file path or base64 string
  - Handle missing data gracefully

### Non-Functional Requirements
- **Performance:** 
  - Model loading should be cached (load once, reuse)
  - Forecast generation should complete in < 30 seconds for 12-month forecast
  - Catalog generation should complete in < 5 seconds
- **Security:** 
  - Validate all input parameters
  - Sanitize file paths to prevent directory traversal
  - Handle file I/O errors gracefully
- **Usability:** 
  - Clear error messages for invalid inputs
  - Consistent JSON response format
  - Comprehensive documentation in tool descriptions

### Technical Constraints
- Must use existing model loading logic from `predict.py`
- Must preserve normalization/denormalization logic
- Must handle all three loss types (quantile, MSE, Tweedie)
- Must work with existing data format (log1p transformed sales)
- Must be compatible with MCP protocol specification

---

## 6. Data & Database Changes

### Database Schema Changes
N/A - No database changes required. All data is file-based.

### Data Model Updates

#### MCP Tool Request Schema
```python
# get_available_items
{
  "store_id_encoded": Optional[int],
  "item_id_encoded": Optional[int],
  "dept_id_encoded": Optional[int],
  "cat_id_encoded": Optional[int],
  "state_id_encoded": Optional[int],
  "limit": Optional[int]  # Max number of results
}

# forecast_item_sales
{
  "store_id_encoded": int,  # Required
  "item_id_encoded": int,   # Required
  "forecast_months": int    # Optional, default 12
}

# visualize_forecast
{
  "store_id_encoded": int,
  "item_id_encoded": int,
  "forecast_months": int,   # Optional, default 12
  "output_format": str      # Optional, "file" or "base64"
}
```

#### MCP Tool Response Schema
```python
# get_available_items response
{
  "items": [
    {
      "store_id_encoded": int,
      "item_id_encoded": int,
      "series_id": str,
      "dept_id_encoded": int,
      "cat_id_encoded": int,
      "state_id_encoded": int,
      "total_sales": float,
      "date_range": {"start": str, "end": str},
      "num_days": int
    }
  ],
  "total_count": int
}

# forecast_item_sales response
{
  "series_info": {
    "store_id_encoded": int,
    "item_id_encoded": int,
    "series_id": str
  },
  "historical_data": [
    {
      "date": str,  # ISO format
      "sales": float,
      "prediction_q50": float,
      "prediction_q10": Optional[float],
      "prediction_q90": Optional[float]
    }
  ],
  "forecast_data": [
    {
      "date": str,
      "forecast_q50": float,
      "forecast_q10": Optional[float],
      "forecast_q90": Optional[float],
      "confidence_interval": Optional[{"lower": float, "upper": float}]
    }
  ],
  "metrics": {
    "historical_mae": float,
    "historical_rmse": float,
    "historical_mape": float,
    "historical_bias": float,
    "loss_type": str
  },
  "forecast_metadata": {
    "forecast_months": int,
    "forecast_days": int,
    "loss_type": str,
    "model_version": str
  }
}
```

### Data Migration Plan
N/A - No data migration required.

---

## 7. API & Backend Changes

### Data Access Pattern Rules
- **Model Loading:** Cache model and metadata in server instance (load once at startup)
- **Data Loading:** Load preprocessed data on-demand (can be cached if memory allows)
- **Inference:** Reuse existing `autoregressive_forecast` function logic
- **Error Handling:** Return structured error responses, don't raise exceptions

### Server Actions

#### MCP Server Structure
```
mcp_server/
  __init__.py
  server.py          # Main MCP server implementation
  tools.py           # Tool implementations
  model_loader.py    # Model loading and caching
  forecast_engine.py  # Forecast generation logic
```

#### Key Functions
1. **`load_model()`** - Load model and metadata, cache in memory
2. **`get_available_items_tool()`** - MCP tool handler for catalog
3. **`forecast_item_sales_tool()`** - MCP tool handler for forecasting
4. **`visualize_forecast_tool()`** - MCP tool handler for visualization
5. **`generate_forecast()`** - Core forecast generation (extracted from predict.py)
6. **`format_forecast_json()`** - Convert forecast results to JSON

### Database Queries
N/A - File-based data access only.

---

## 8. Frontend Changes
N/A - MCP server is backend-only. Claude Desktop handles UI.

---

## 9. Implementation Plan

### Phase 1: Project Setup
1. Add MCP SDK dependency to `pyproject.toml`
2. Create `mcp_server/` directory structure
3. Set up basic MCP server skeleton

### Phase 2: Model Loading Infrastructure
1. Implement `model_loader.py` with caching
2. Extract model loading logic from `predict.py`
3. Handle metadata loading and normalization stats
4. Test model loading on startup

### Phase 3: Catalog Tool Implementation
1. Implement `get_available_items_tool()` in `tools.py`
2. Load and parse preprocessed data
3. Aggregate store-item combinations
4. Apply filtering logic
5. Format JSON response
6. Test with various filter combinations

### Phase 4: Forecast Tool Implementation
1. Extract `autoregressive_forecast` logic to `forecast_engine.py`
2. Implement `generate_forecast()` function
3. Implement `forecast_item_sales_tool()` in `tools.py`
4. Handle denormalization and log1p conversion
5. Calculate metrics
6. Format JSON response
7. Test with various store-item combinations

### Phase 5: Visualization Tool (Optional)
1. Extract `plot_enhanced_forecast` logic
2. Implement `visualize_forecast_tool()` in `tools.py`
3. Add base64 encoding support
4. Test file and base64 output formats

### Phase 6: Integration & Testing
1. Create main server entry point
2. Test MCP server startup
3. Test all tools with Claude Desktop
4. Handle edge cases (missing files, invalid IDs)
5. Add error handling and logging

### Phase 7: Documentation
1. Create README for MCP server
2. Document Claude Desktop configuration
3. Add usage examples
4. Document tool schemas

---

## 10. Task Completion Tracking

### Real-Time Progress Tracking
- Update this document as each phase completes
- Mark checkboxes in Success Criteria section
- Document any deviations from plan
- Note any issues encountered and resolutions

---

## 11. File Structure & Organization

### New Files to Create
```
mcp_server/
  __init__.py                    # Package initialization
  server.py                      # Main MCP server (MCP SDK integration)
  tools.py                       # MCP tool definitions and handlers
  model_loader.py                # Model loading and caching
  forecast_engine.py              # Forecast generation logic
  utils.py                       # Helper functions (denorm, get_norm_stats, etc.)

mcp_server_config.json           # Example Claude Desktop config
README_MCP.md                    # MCP server documentation
```

### Files to Reference (No Changes)
- `model/time_transformer.py` - Model definition
- `predict.py` - Reference for inference logic
- `train.py` - Reference for model loading
- `config/model_config_enhanced_m5.yaml` - Model configuration
- `config/config_m5.yaml` - Data configuration
- `model_paths/m5_enhanced_model.pth` - Model weights
- `model_paths/m5_enhanced_metadata.pkl` - Model metadata
- `data/m5_daily_processed.pkl` - Preprocessed data

---

## 12. AI Agent Instructions

### Implementation Workflow
🎯 **MANDATORY PROCESS:**
1. **Read and understand** existing `predict.py` inference logic
2. **Extract reusable functions** from `predict.py` (autoregressive_forecast, denorm, get_norm_stats)
3. **Create MCP server structure** following MCP SDK patterns
4. **Implement tools one at a time**, testing each before moving to next
5. **Reuse existing code** - don't duplicate logic, import from existing modules where possible
6. **Handle all edge cases** - missing files, invalid IDs, empty data
7. **Test with Claude Desktop** before marking complete
8. **Document tool schemas** clearly in tool descriptions

### Communication Preferences
- Report progress after each phase
- Ask for clarification if inference logic is unclear
- Document any assumptions made about data format
- Note any deviations from existing code patterns

### Code Quality Standards
- Follow existing code style (PEP 8)
- Add docstrings to all functions
- Include type hints where possible
- Handle errors gracefully with informative messages
- Cache model loading to avoid repeated I/O
- Use existing normalization/denormalization logic exactly as implemented

---

## 13. Second-Order Impact Analysis

### Impact Assessment

#### Code Reuse
- **Risk:** Duplicating inference logic instead of reusing
- **Mitigation:** Extract common functions to shared utility module, import in both `predict.py` and MCP server

#### Model Loading Performance
- **Risk:** Loading model on every request (slow)
- **Mitigation:** Cache model and metadata in server instance, load once at startup

#### Data Loading Memory
- **Risk:** Loading full preprocessed data on every catalog request (memory intensive)
- **Mitigation:** Load data on-demand, consider caching if memory allows, or lazy-load with filtering

#### Normalization Consistency
- **Risk:** Inconsistent normalization between CLI and MCP server
- **Mitigation:** Reuse exact same normalization functions from `pre_processing/preprocessor.py`

#### Error Handling
- **Risk:** Unclear error messages for invalid inputs
- **Mitigation:** Validate all inputs, return structured error responses with helpful messages

#### Claude Desktop Integration
- **Risk:** MCP server not compatible with Claude Desktop
- **Mitigation:** Follow MCP SDK patterns exactly, test configuration file format

---

## 14. Common Bug Fixes & Patterns

### Data Preprocessing & Normalization Issues

#### Pattern: Missing Required Columns in Data Normalization
**Problem:** When creating future/prediction templates, required columns for normalization functions may be missing, causing `KeyError` during merge operations.

**Solution Pattern:**
1. Identify required merge columns from normalization function signature
2. Extract the merge key value from historical data (e.g., `series_id = history_df['id'].iloc[0]`)
3. Add the merge column to the template before calling normalization
4. Call normalization function
5. Select only required feature columns after normalization

**Files to Check:**
- `forecast_engine.py` - Future template creation
- `tools.py` - Forecast tool implementation

#### Pattern: Log1p Transform Consistency
**Problem:** Sales data is stored in log1p space, but forecasts need to be converted back to original space.

**Solution Pattern:**
1. Keep all intermediate calculations in log1p space
2. Denormalize from normalized log1p to log1p space
3. Apply `expm1()` to convert from log1p to original sales space
4. Document the transformation clearly in code comments

**Files to Check:**
- `forecast_engine.py` - Forecast generation
- `utils.py` - Denormalization functions

#### Pattern: Model Device Configuration
**Problem:** Model may be trained on GPU but inference needs to run on CPU for MCP server.

**Solution Pattern:**
1. Always load model to CPU for MCP server
2. Set `device = torch.device("cpu")` explicitly
3. Use `map_location="cpu"` when loading checkpoint

**Files to Check:**
- `model_loader.py` - Model loading

---

## 15. MCP Server Specific Considerations

### MCP Protocol Requirements
- **Tool Definitions:** Must follow MCP tool schema exactly
- **Error Responses:** Must return structured error objects, not raise exceptions
- **Input Validation:** Validate all inputs before processing
- **Response Format:** Always return JSON-serializable objects

### Claude Desktop Configuration
Example config file structure:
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

### Performance Optimization
- **Model Caching:** Load model once at server startup
- **Data Caching:** Consider caching preprocessed data if memory allows
- **Lazy Loading:** Load data only when needed for catalog requests
- **Batch Processing:** Not applicable (single-item forecasts)

---

**🎯 Ready to Implement!**

This template provides the complete framework for building the MCP server. Follow the implementation plan phase by phase, testing each component before moving to the next.

