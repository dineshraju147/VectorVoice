# AI Task Planning Template - CSV Forecast Output for Cloud Deployment

## 1. Task Overview

### Task Title
**Title:** Convert Forecast Tool Output from Base64 Image to CSV Data for Code Interpreter Integration

### Goal Statement
**Goal:** Modify the MCP forecast tool to return CSV data instead of base64-encoded images, enabling cloud deployment without hitting output size limits. The CSV will contain all forecast data (historical sales, predictions, future forecasts, quantile bounds) that can be consumed by Anthropic's code interpreter tool to generate visualizations dynamically. This separation of data generation and visualization improves scalability, reduces payload size, and provides flexibility for different visualization needs.

---

## 2. Project Analysis & Current State

### Technology & Architecture
- **Frameworks & Versions:** 
  - MCP (Model Context Protocol) server for tool integration
  - PyTorch for model inference
  - Pandas/NumPy for data processing
  - Matplotlib for visualization (currently generating base64 images)
- **Language:** Python 3.x
- **Database & ORM:** N/A (using pickle files for data storage)
- **UI & Styling:** N/A (MCP server, consumed by Claude Desktop/API)
- **Authentication:** N/A
- **Key Architectural Patterns:** 
  - MCP tool pattern (tools.py contains tool implementations)
  - Model loader pattern (model_loader.py)
  - Forecast engine pattern (forecast_engine.py)

### Current State
**What's Working:**
- `forecast_item_sales()` function in `mcp_server/tools.py` successfully generates forecasts
- Returns base64-encoded PNG images with full visualization
- Includes historical sales, predictions, future forecasts, and confidence intervals
- Works well for local/desktop usage

**What's Broken/Missing:**
- Base64-encoded images are too large for cloud deployment (can exceed output limits)
- No way to separate data from visualization
- Cannot leverage code interpreter tools for dynamic visualization

**What Needs to Change:**
- Modify `forecast_item_sales()` to return CSV data instead of base64 image
- Create CSV structure that contains all necessary data for plotting
- Update tool description to reflect CSV output
- Maintain backward compatibility or create new tool variant

---

## 3. Context & Problem Definition

### Problem Statement
The current `forecast_item_sales` MCP tool returns base64-encoded PNG images, which can be several hundred KB to several MB in size. When deployed to cloud environments (e.g., Anthropic's API), this approach:
1. **Hits output size limits** - Base64 encoding increases size by ~33%, and large images can exceed API response limits
2. **Inefficient bandwidth usage** - Transmitting large images when only data is needed
3. **Lack of flexibility** - Visualization is fixed at generation time, cannot be customized
4. **Poor separation of concerns** - Data generation and visualization are tightly coupled

**User Impact:**
- Cloud deployments fail or timeout due to large responses
- Users cannot customize visualizations
- Slower response times due to image generation overhead

**Why Now:**
- Cloud deployment is a priority for scalability
- Code interpreter tools (like Anthropic's) can handle CSV data and generate visualizations dynamically
- Better architecture for future extensibility

### Success Criteria
- [ ] `forecast_item_sales()` returns CSV data (as string or file path) instead of base64 image
- [ ] CSV contains all necessary columns: date, historical_sales, historical_prediction_q50, future_forecast_q50, future_forecast_q10, future_forecast_q90 (if quantile mode)
- [ ] CSV format is readable by pandas and code interpreter tools
- [ ] Tool description updated to reflect CSV output
- [ ] Response size is significantly smaller than base64 image (target: <100KB for typical forecasts)
- [ ] Code interpreter can successfully read CSV and generate visualization
- [ ] Backward compatibility maintained (or new tool created) for existing integrations

---

## 4. Development Mode Context

### Development Mode Context
- **🚨 Project Stage:** Production system (MCP server in active use)
- **Breaking Changes:** Acceptable if we create a new tool variant (e.g., `forecast_item_sales_csv`) OR add output_format parameter to existing tool
- **Data Handling:** No data migration needed (only changing output format)
- **User Base:** Users consuming MCP tools via Claude Desktop/API
- **Priority:** High - blocking cloud deployment, but must maintain stability

---

## 5. Technical Requirements

### Functional Requirements
- **User can** call `forecast_item_sales()` and receive CSV data instead of base64 image
- **System automatically** formats forecast data into CSV with proper column headers
- **When** quantile mode is enabled, **then** CSV includes Q10, Q50, Q90 columns
- **When** non-quantile mode, **then** CSV includes single prediction column
- **System automatically** includes metadata (store_id, item_id, forecast_months, loss_type) in response
- **System** returns CSV as string in JSON response OR provides file path option

### Non-Functional Requirements
- **Performance:** CSV generation should be faster than image generation (no matplotlib overhead)
- **Security:** CSV data should not contain sensitive information beyond what's already exposed
- **Usability:** CSV format should be self-documenting with clear column names
- **Responsive Design:** N/A (data format, not UI)
- **Theme Support:** N/A (visualization handled by code interpreter)

### Technical Constraints
- Must maintain compatibility with existing `generate_forecast()` function in `forecast_engine.py`
- Must work with both quantile and non-quantile models
- CSV must be valid and parseable by pandas
- Response must fit within MCP tool response limits (JSON format)

---

## 6. Data & Database Changes

### Database Schema Changes
N/A - No database changes required

### Data Model Updates
**CSV Structure:**
```python
# CSV columns (all rows):
- date: datetime string (YYYY-MM-DD)
- period_type: string ('historical' or 'forecast')
- actual_sales: float (only for historical period_type)
- prediction_q50: float (historical predictions, median)
- prediction_q10: float (historical predictions, lower bound) - optional
- prediction_q90: float (historical predictions, upper bound) - optional
- forecast_q50: float (future forecast, median)
- forecast_q10: float (future forecast, lower bound) - optional
- forecast_q90: float (future forecast, upper bound) - optional
```

**Alternative Structure (Separate Historical/Forecast):**
```python
# Option 2: Two separate CSV strings or sections
# Historical CSV:
- date, actual_sales, prediction_q50, prediction_q10, prediction_q90

# Forecast CSV:
- date, forecast_q50, forecast_q10, forecast_q90
```

### Data Migration Plan
N/A - No data migration needed

---

## 7. API & Backend Changes

### Data Access Pattern Rules
- Tool implementations in `mcp_server/tools.py`
- Forecast generation logic in `mcp_server/forecast_engine.py`
- Model loading in `mcp_server/model_loader.py`

### Server Actions
**Modified Function: `forecast_item_sales()`**
- **Input:** Same as before (store_id_encoded, item_id_encoded, forecast_months)
- **Output:** Dictionary with:
  - `csv_data`: String containing CSV data
  - `csv_columns`: List of column names for reference
  - `series_info`: Store/item identifiers
  - `metrics`: Historical prediction metrics
  - `forecast_metadata`: Forecast configuration info

**New Optional Function: `forecast_item_sales_csv()`**
- Alternative: Create new tool that returns CSV, keep old one for backward compatibility

### Database Queries
N/A - No database queries

---

## 8. Frontend Changes
N/A - MCP server, no frontend

---

## 9. Implementation Plan

### Phase 1: Create CSV Generation Function
1. Create `generate_forecast_csv()` helper function in `tools.py`
   - Takes forecast_result from `generate_forecast()`
   - Converts to pandas DataFrame
   - Formats as CSV string
   - Handles both quantile and non-quantile modes

### Phase 2: Modify Forecast Tool
1. Update `forecast_item_sales()` in `tools.py`
   - Remove image generation code
   - Call `generate_forecast_csv()` instead
   - Return CSV data in response dictionary
   - Keep metadata (metrics, series_info, forecast_metadata)

### Phase 3: Update Tool Registration
1. Update tool description in `server.py`
   - Change description to mention CSV output
   - Update return type documentation

### Phase 4: Testing & Validation
1. Test CSV generation with quantile model
2. Test CSV generation with non-quantile model
3. Verify CSV is parseable by pandas
4. Test with code interpreter (manual verification)
5. Compare response sizes (CSV vs base64 image)

---

## 10. Task Completion Tracking

### Real-Time Progress Tracking
- Update this document as each phase completes
- Mark success criteria checkboxes when met
- Document any issues or deviations from plan

---

## 11. File Structure & Organization

### Files to Modify
- `mcp_server/tools.py` - Modify `forecast_item_sales()`, add `generate_forecast_csv()`
- `mcp_server/server.py` - Update tool description

### Files to Create
- None (all changes in existing files)

### Files to Review (No Changes)
- `mcp_server/forecast_engine.py` - Understand data structure
- `predict.py` - Reference for plotting logic (for CSV column design)

---

## 12. AI Agent Instructions

### Implementation Workflow
🎯 **MANDATORY PROCESS:**
1. **Read and understand** current `forecast_item_sales()` implementation
2. **Design CSV structure** that includes all data needed for visualization
3. **Create helper function** `generate_forecast_csv()` that converts forecast_result to CSV
4. **Modify `forecast_item_sales()`** to use CSV generation instead of image generation
5. **Update tool description** in `server.py` to reflect CSV output
6. **Test** with both quantile and non-quantile models
7. **Verify** CSV is valid and parseable

### Communication Preferences
- Provide clear explanations of changes
- Show before/after examples of response format
- Document CSV column meanings

### Code Quality Standards
- Follow existing code style in `tools.py`
- Add docstrings explaining CSV structure
- Handle edge cases (missing quantiles, empty forecasts, etc.)
- Maintain type hints

---

## 13. Second-Order Impact Analysis

### Impact Assessment
**Potential Breaking Changes:**
- Existing integrations expecting base64 images will break
- **Mitigation:** Add `output_format` parameter (default='csv') OR create new tool `forecast_item_sales_csv()`

**Performance Impact:**
- Positive: CSV generation is faster than image generation
- Positive: Smaller response sizes reduce network overhead

**User Workflow Impact:**
- Users will need to use code interpreter to visualize CSV data
- More flexible: Users can customize visualizations
- Slight learning curve for CSV format

**Code Maintenance:**
- Simpler code (no matplotlib dependency in tool)
- CSV format easier to debug than base64 images
- Better testability (can verify CSV structure directly)

---

## 14. Common Bug Fixes & Patterns

### CSV Generation Issues

#### Pattern: Missing Columns in CSV
**Problem:** CSV may be missing required columns for visualization, causing code interpreter to fail.

**Solution Pattern:**
1. Always include date column
2. Include period_type to distinguish historical vs forecast
3. Include all quantile columns even if None (use NaN)
4. Document required vs optional columns

#### Pattern: Date Format Inconsistency
**Problem:** Dates may not be in ISO format, causing parsing issues.

**Solution Pattern:**
1. Always use ISO format: YYYY-MM-DD
2. Convert pandas datetime to string explicitly
3. Test with code interpreter to verify parsing

---

## 15. Code Interpreter Integration Guide

### Expected CSV Format for Code Interpreter
The CSV should be structured such that a code interpreter can easily generate visualizations:

```python
# Example code interpreter usage:
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('forecast_data.csv')
df['date'] = pd.to_datetime(df['date'])

# Plot historical vs forecast
historical = df[df['period_type'] == 'historical']
forecast = df[df['period_type'] == 'forecast']

plt.figure(figsize=(16, 8))
plt.plot(historical['date'], historical['actual_sales'], label='Historical Actual')
plt.plot(historical['date'], historical['prediction_q50'], label='Historical Prediction')
plt.plot(forecast['date'], forecast['forecast_q50'], label='Future Forecast')
if 'forecast_q10' in forecast.columns:
    plt.fill_between(forecast['date'], forecast['forecast_q10'], forecast['forecast_q90'], alpha=0.2)
plt.legend()
plt.show()
```

### CSV Column Documentation
- **date**: ISO format date string (YYYY-MM-DD)
- **period_type**: Either 'historical' or 'forecast'
- **actual_sales**: Actual sales values (only for historical)
- **prediction_q50/q10/q90**: Historical model predictions (only for historical)
- **forecast_q50/q10/q90**: Future forecast values (only for forecast)

