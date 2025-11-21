# Simplified Forecast Workflow - Direct Plot Generation

## Overview
The forecast workflow has been simplified to provide a seamless experience: **User Query → Model Inference → Plot Displayed Automatically**. No manual code artifacts or intermediate steps required.

## How It Works

### 1. User Requests Forecast
User calls the `forecast_item_sales` MCP tool with:
- `store_id_encoded`: Store identifier
- `item_id_encoded`: Item identifier  
- `forecast_months`: Number of months to forecast (default: 12)

### 2. Tool Returns Three Components
The tool now returns:
- **`csv_data`**: CSV string with all forecast data
- **`plot_code`**: Ready-to-execute Python code that generates the plot
- **Metadata**: Metrics, series info, forecast metadata

### 3. Automatic Plot Generation
The `plot_code` can be executed directly in code interpreter (like Anthropic's code interpreter) to:
- Read the CSV data
- Generate the exact same plot as `plot_enhanced_forecast()` from `predict.py`
- Display it immediately using `plt.show()`

## Response Format

```json
{
  "csv_data": "date,period_type,actual_sales,prediction_q50,...\n2020-01-01,historical,10.5,9.8,...",
  "csv_columns": ["date", "period_type", "actual_sales", ...],
  "plot_code": "import pandas as pd\nimport matplotlib.pyplot as plt\n...\nplt.show()",
  "format": "csv",
  "series_info": {
    "series_id": "...",
    "store_id_encoded": 0,
    "item_id_encoded": 0
  },
  "metrics": {...},
  "forecast_metadata": {...}
}
```

## Usage Example

### Step 1: Call Forecast Tool
```python
# Via MCP tool call
result = forecast_item_sales(
    store_id_encoded=0,
    item_id_encoded=0,
    forecast_months=12
)
```

### Step 2: Execute Plot Code (Automatic)
The `plot_code` from the response can be executed directly:

```python
# This code is automatically generated and ready to execute
exec(result['plot_code'])
```

Or in code interpreter, simply execute the `plot_code` string directly - it will:
1. Parse the CSV data
2. Create the enhanced forecast plot
3. Display it with `plt.show()`

## Plot Features

The generated plot matches `plot_enhanced_forecast()` from `predict.py` exactly:

- ✅ **Historical Actual Sales** (blue line)
- ✅ **Historical Predictions Q50** (red dashed line)
- ✅ **Historical Confidence Bands** (Q10-Q90, red shaded area) - if quantile model
- ✅ **Future Forecast Q50** (green dashed line with markers)
- ✅ **Future Confidence Intervals** (Q10-Q90, green shaded area) - if quantile model
- ✅ **Forecast Start Line** (gray vertical line)
- ✅ **Proper Title** (includes store/item IDs and loss type)
- ✅ **Legend, Grid, Formatting** (matches original plot style)

## Benefits

1. **Zero Manual Steps**: Plot code is ready to execute - no code writing needed
2. **Exact Match**: Plot matches `predict.py` visualization exactly
3. **Cloud Compatible**: CSV is small, plot code is executable
4. **Immediate Display**: `plt.show()` displays plot directly in code interpreter
5. **No Artifacts**: No HTML, no intermediate files, no manual steps

## Implementation Details

### CSV Generation
- All historical dates with actual sales
- Sampled historical predictions (up to 100 windows for size)
- All future forecast dates with quantiles
- Proper date formatting (ISO: YYYY-MM-DD)

### Plot Code Generation
- Uses `repr()` for safe CSV embedding
- Matches `plot_enhanced_forecast()` logic exactly
- Handles both quantile and non-quantile models
- Includes proper sampling for historical predictions
- Uses `plt.show()` for direct display

### Code Structure
```python
# Generated plot_code structure:
1. Import required libraries (pandas, matplotlib, numpy, StringIO)
2. Embed CSV data as string
3. Parse CSV with pandas
4. Separate historical and forecast periods
5. Create matplotlib figure (24x10 inches, matching predict.py)
6. Plot all components (actuals, predictions, forecasts, bands)
7. Format (title, labels, legend, grid)
8. Display with plt.show()
```

## Workflow Diagram

```
User Query
    ↓
forecast_item_sales() tool
    ↓
[Model Inference]
    ↓
[CSV Generation]
    ↓
[Plot Code Generation]
    ↓
Response: {csv_data, plot_code, metadata}
    ↓
Execute plot_code in code interpreter
    ↓
Plot Displayed (plt.show())
```

## Comparison: Before vs After

### Before (Complex)
1. User requests forecast
2. Tool returns base64 image (large, hits limits)
3. Manual steps to view/process
4. No flexibility for customization

### After (Simplified)
1. User requests forecast
2. Tool returns CSV + ready-to-execute plot code
3. Execute plot_code → Plot appears immediately
4. Full flexibility - can modify code if needed

## Code Interpreter Integration

When using with Anthropic's code interpreter or similar:

1. **Get forecast result** from MCP tool
2. **Extract `plot_code`** from response
3. **Execute `plot_code`** in code interpreter
4. **Plot displays automatically** via `plt.show()`

The code interpreter will:
- Execute the Python code
- Display the plot in the UI
- Allow user to see results immediately

## Testing Checklist

- [x] CSV generation works correctly
- [x] Plot code generation works correctly
- [x] Plot code matches `plot_enhanced_forecast()` logic
- [x] CSV properly escaped in plot code
- [x] Handles quantile models
- [x] Handles non-quantile models
- [ ] Test execution in code interpreter (to be verified)
- [ ] Verify plot displays correctly (to be verified)

## Files Modified

1. **`mcp_server/tools.py`**:
   - Added `generate_plot_code_from_csv()` function
   - Modified `forecast_item_sales()` to include `plot_code` in response

2. **`mcp_server/server.py`**:
   - Updated tool description to mention `plot_code`
   - Updated handler to return `plot_code` in response

## Next Steps

1. Test the workflow end-to-end:
   - Call `forecast_item_sales` tool
   - Extract `plot_code`
   - Execute in code interpreter
   - Verify plot displays correctly

2. Optional Enhancements:
   - Add option to save plot to file instead of showing
   - Add customization options (figure size, colors, etc.)
   - Support for multiple plots in one execution

## Notes

- The `plot_code` is self-contained - it includes all necessary imports and data
- CSV data is embedded directly in the code using `repr()` for safe escaping
- Plot matches `predict.py` exactly, including sampling rates and styling
- Works with both quantile and non-quantile models automatically


