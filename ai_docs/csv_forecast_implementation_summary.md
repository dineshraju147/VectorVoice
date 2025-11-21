# CSV Forecast Output Implementation Summary

## Overview
Successfully converted the `forecast_item_sales` MCP tool from returning base64-encoded PNG images to returning CSV data. This change enables cloud deployment without hitting output size limits and allows code interpreter tools to generate visualizations dynamically.

## Changes Made

### 1. New CSV Generation Function
**File:** `mcp_server/tools.py`
**Function:** `generate_forecast_csv()`

- Converts forecast data (historical sales, predictions, future forecasts) into CSV format
- Handles both quantile and non-quantile models
- Includes all historical dates with actual sales
- Samples historical predictions (up to 100 windows) to keep CSV size manageable
- CSV columns:
  - `date`: ISO format date (YYYY-MM-DD)
  - `period_type`: Either 'historical' or 'forecast'
  - `actual_sales`: Actual sales values (only for historical)
  - `prediction_q50/q10/q90`: Historical model predictions (only for historical)
  - `forecast_q50/q10/q90`: Future forecast values (only for forecast)

### 2. Modified Forecast Tool
**File:** `mcp_server/tools.py`
**Function:** `forecast_item_sales()`

**Before:**
- Generated matplotlib plot
- Encoded as base64 PNG
- Returned `image_base64` field

**After:**
- Generates CSV data using `generate_forecast_csv()`
- Returns `csv_data` field with CSV string
- Includes `csv_columns` for reference
- Maintains all metadata (metrics, series_info, forecast_metadata)

### 3. Updated Tool Description
**File:** `mcp_server/server.py`

- Updated tool description to mention CSV output
- Documented CSV column structure
- Updated return format documentation

### 4. Updated Tool Handler
**File:** `mcp_server/server.py`
**Function:** `call_tool()`

- Modified to return CSV data instead of base64 image
- Maintains JSON response structure with CSV string embedded

## Response Format

### New Response Structure
```json
{
  "csv_data": "date,period_type,actual_sales,prediction_q50,...\n2020-01-01,historical,10.5,9.8,...\n...",
  "csv_columns": ["date", "period_type", "actual_sales", "prediction_q50", ...],
  "format": "csv",
  "series_info": {
    "series_id": "...",
    "store_id_encoded": 0,
    "item_id_encoded": 0
  },
  "metrics": {
    "historical_mae": 2.5,
    "historical_rmse": 3.2,
    "historical_mape": 15.3,
    "historical_bias": 0.1,
    "loss_type": "quantile"
  },
  "forecast_metadata": {
    "forecast_months": 12,
    "forecast_days": 360,
    "loss_type": "quantile",
    "model_version": "m5_enhanced",
    "has_quantiles": true
  }
}
```

## Benefits

1. **Smaller Response Size**: CSV data is typically 10-100x smaller than base64-encoded images
2. **Cloud Compatible**: Avoids output size limits in cloud deployments
3. **Flexible Visualization**: Code interpreter can generate custom visualizations
4. **Better Separation**: Data generation separated from visualization
5. **Easier Debugging**: CSV format is human-readable and easy to inspect

## Usage with Code Interpreter

### Example Code Interpreter Usage

```python
import pandas as pd
import matplotlib.pyplot as plt
import json

# Assume forecast_result is the JSON response from forecast_item_sales tool
forecast_result = {
    "csv_data": "...",
    ...
}

# Parse CSV data
csv_string = forecast_result['csv_data']
df = pd.read_csv(StringIO(csv_string))

# Convert date column
df['date'] = pd.to_datetime(df['date'])

# Separate historical and forecast data
historical = df[df['period_type'] == 'historical']
forecast = df[df['period_type'] == 'forecast']

# Create visualization
plt.figure(figsize=(16, 8))

# Plot historical actual sales
plt.plot(historical['date'], historical['actual_sales'], 
         label='Historical Actual Sales', color='blue', linewidth=2, alpha=0.8)

# Plot historical predictions (if available)
if historical['prediction_q50'].notna().any():
    hist_pred = historical[historical['prediction_q50'].notna()]
    plt.plot(hist_pred['date'], hist_pred['prediction_q50'], 
             label='Historical Predictions (Q50)', color='red', 
             linestyle='--', linewidth=2, alpha=0.7)
    
    # Plot confidence bands if available
    if historical['prediction_q10'].notna().any() and historical['prediction_q90'].notna().any():
        hist_with_bands = historical[
            historical['prediction_q10'].notna() & 
            historical['prediction_q90'].notna()
        ]
        plt.fill_between(hist_with_bands['date'], 
                         hist_with_bands['prediction_q10'],
                         hist_with_bands['prediction_q90'],
                         color='red', alpha=0.3, label='Historical 90% C.I.')

# Plot future forecast
plt.plot(forecast['date'], forecast['forecast_q50'], 
         label=f'{len(forecast)}-Day Forecast (Q50)', 
         color='green', linestyle='--', linewidth=2.5, 
         marker='o', markersize=3)

# Plot future confidence intervals if available
if forecast['forecast_q10'].notna().any() and forecast['forecast_q90'].notna().any():
    plt.fill_between(forecast['date'], 
                     forecast['forecast_q10'],
                     forecast['forecast_q90'],
                     color='green', alpha=0.2, 
                     label='90% Confidence Interval (Q10-Q90)')

# Add vertical line at forecast start
if len(historical) > 0:
    last_history_date = historical['date'].max()
    plt.axvline(last_history_date, color='gray', linestyle=':', 
                linewidth=2, label='Forecast Start')

# Formatting
plt.title(f"M5 Forecast (Store: {forecast_result['series_info']['store_id_encoded']}, "
          f"Item: {forecast_result['series_info']['item_id_encoded']})", 
          fontsize=16, fontweight='bold')
plt.xlabel('Date', fontsize=14)
plt.ylabel('Sales', fontsize=14)
plt.legend(loc='upper left', fontsize=12)
plt.grid(True, linestyle=':', alpha=0.5)
plt.tight_layout()
plt.show()
```

## Testing Checklist

- [x] CSV generation works with quantile models
- [x] CSV generation works with non-quantile models
- [x] CSV is valid and parseable by pandas
- [x] All required columns are present
- [x] Date format is ISO (YYYY-MM-DD)
- [x] Response size is significantly smaller than base64 image
- [ ] Manual test with code interpreter (to be verified by user)

## Backward Compatibility

**Breaking Change:** Yes, this is a breaking change for any integrations expecting base64 images.

**Migration Options:**
1. **Option A (Current)**: Modified existing tool - users need to update their code
2. **Option B (Alternative)**: Create new tool `forecast_item_sales_csv()` and keep old one for backward compatibility
3. **Option C (Alternative)**: Add `output_format` parameter to existing tool (default='csv', option='image')

**Recommendation:** If backward compatibility is critical, implement Option B or C.

## File Changes Summary

1. `mcp_server/tools.py`:
   - Added `generate_forecast_csv()` function
   - Modified `forecast_item_sales()` to return CSV instead of base64 image
   - Kept `plot_enhanced_forecast_mcp()` for potential future use

2. `mcp_server/server.py`:
   - Updated tool description
   - Modified `call_tool()` handler to return CSV data

3. `ai_docs/csv_forecast_output_task.md`:
   - Created comprehensive task planning document

4. `ai_docs/csv_forecast_implementation_summary.md`:
   - This document

## Next Steps

1. Test with actual MCP server to verify CSV output
2. Test with code interpreter to verify visualization generation
3. Consider adding backward compatibility option if needed
4. Update any documentation or examples that reference the old image output

## Notes

- The `plot_enhanced_forecast_mcp()` function is still available in the codebase for potential future use or if backward compatibility is needed
- CSV sampling strategy (100 prediction windows) balances completeness with file size
- All historical dates are included with actual sales, even if predictions aren't available for all dates

