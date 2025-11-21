# AI Task Planning Template - SKU Segmentation on M5 Dataset

> **About This Template:** This is a systematic framework for planning and executing technical projects with AI assistance. Use this structure to break down complex features, improvements, or fixes into manageable, trackable tasks that AI agents can execute effectively.

---

## 1. Task Overview

### Task Title
**Title:** SKU Segmentation Analysis on M5 Forecasting Dataset

### Goal Statement
**Goal:** Perform a comprehensive SKU segmentation analysis on the M5 forecasting dataset by calculating sparsity and coefficient of variation metrics for each item-store combination over the last 52 weeks (365 days). Classify each SKU into one of four segments (Dense-Smooth, Dense-Erratic, Intermittent-Smooth, Intermittent-Erratic) to enable better inventory management, forecasting strategy selection, and demand planning decisions.

---

## 2. Project Analysis & Current State

### Technology & Architecture
- **Frameworks & Versions:** pandas (latest), numpy (latest)
- **Language:** Python 3.x
- **Database & ORM:** N/A - Working with CSV files
- **UI & Styling:** N/A - Data analysis script
- **Authentication:** N/A
- **Key Architectural Patterns:** Data processing pipeline, metric calculation, classification logic

### Current State
The project currently contains:
- M5 dataset files in the `data/` directory
- `sales_train_validation.csv` with historical sales data (1913 days of data)
- No existing segmentation analysis or scripts
- Need to create a new Python script to perform the segmentation analysis

## 3. Context & Problem Definition

### Problem Statement
The M5 forecasting dataset contains sales data for thousands of item-store combinations (SKUs) over multiple years. To effectively manage inventory and select appropriate forecasting methods, we need to understand the demand patterns of each SKU. This segmentation will help identify:
- Items with consistent, regular demand (Dense-Smooth)
- Items with regular but volatile demand (Dense-Erratic)
- Items with irregular but predictable demand (Intermittent-Smooth)
- Items with irregular and volatile demand (Intermittent-Erratic)

This classification enables data-driven decisions about which forecasting methods to apply, inventory policies to implement, and how to handle different demand patterns.

### Success Criteria
- [ ] Successfully load `sales_train_validation.csv` with all item-store combinations
- [ ] Calculate sparsity metric (percentage of zero-sales days) for each SKU over last 365 days (d_1549 to d_1913)
- [ ] Calculate cv_squared metric (squared coefficient of variation) for non-zero sales days only, with proper edge case handling
- [ ] Classify each SKU into one of four segments based on sparsity and cv_squared thresholds
- [ ] Generate output CSV file `item_segmentation.csv` with all required columns
- [ ] Display first 20 rows of results and segment distribution counts

---

## 4. Development Mode Context

### Development Mode Context
- **🚨 Project Stage:** New development - Creating a data analysis script from scratch
- **Breaking Changes:** N/A - New script, no existing dependencies
- **Data Handling:** Read-only access to input CSV, create new output CSV
- **User Base:** Data analysts, forecasting teams, inventory managers
- **Priority:** Accuracy and correctness over speed - must handle edge cases properly

---

## 5. Technical Requirements

### Functional Requirements
- **System must load** `sales_train_validation.csv` from the `data/` directory
- **System must extract** the last 365 days of sales data (columns d_1549 through d_1913) for each row
- **System must calculate** sparsity = (number of zero-sales days) / 365 for each SKU
- **System must calculate** cv_squared = (std / mean)² for non-zero sales days only
- **System must handle** edge case where all 365 days have zero sales (set cv_squared = 0.0)
- **System must classify** each SKU into segments based on:
  - Segment 1: sparsity < 0.30 AND cv_squared < 0.5 → "Dense-Smooth"
  - Segment 2: sparsity < 0.30 AND cv_squared >= 0.5 → "Dense-Erratic"
  - Segment 3: sparsity >= 0.30 AND cv_squared < 0.5 → "Intermittent-Smooth"
  - Segment 4: sparsity >= 0.30 AND cv_squared >= 0.5 → "Intermittent-Erratic"
- **System must preserve** original identifying columns (id, item_id, dept_id, cat_id, store_id, state_id)
- **System must save** results to `item_segmentation.csv` with columns: ['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id', 'sparsity', 'cv_squared', 'segment']
- **System must display** first 20 rows and segment distribution counts

### Non-Functional Requirements
- **Performance:** Must process all rows in the dataset efficiently (likely 30,000+ rows)
- **Accuracy:** Calculations must be mathematically correct with proper handling of edge cases
- **Usability:** Output should be clear and easy to interpret
- **Maintainability:** Code should be well-commented and structured

### Technical Constraints
- Must use the exact column range d_1549 to d_1913 (365 days)
- Must perform segmentation at the id (item-store) level, not aggregated
- Must handle division-by-zero errors for cv_squared calculation
- Must preserve all original identifying columns in output

---

## 6. Data & Database Changes

### Database Schema Changes
N/A - Working with CSV files, no database involved

### Data Model Updates
**Input Data Structure:**
- File: `data/sales_train_validation.csv`
- Columns: id, item_id, dept_id, cat_id, store_id, state_id, d_1, d_2, ..., d_1913
- Each row represents one item-store combination (SKU)

**Output Data Structure:**
- File: `item_segmentation.csv`
- Columns: id, item_id, dept_id, cat_id, store_id, state_id, sparsity, cv_squared, segment
- sparsity: float (0.0 to 1.0)
- cv_squared: float (>= 0.0)
- segment: string ("Dense-Smooth", "Dense-Erratic", "Intermittent-Smooth", "Intermittent-Erratic")

### Data Migration Plan
N/A - No data migration needed, creating new analysis output

---

## 7. API & Backend Changes

### Data Access Pattern Rules
N/A - Standalone data analysis script

### Server Actions
N/A - No server/API involved

### Database Queries
N/A - Reading from CSV files directly

---

## 8. Frontend Changes

### New Components
N/A - Command-line script, no UI

### Page Updates
N/A - No web interface

### State Management
N/A - Script-based processing

---

## 9. Implementation Plan

### Phase 1: Setup and Data Loading
1. Create Python script `sku_segmentation.py`
2. Import required libraries (pandas, numpy)
3. Load `sales_train_validation.csv` from `data/` directory
4. Verify data structure and column names

### Phase 2: Extract Analysis Window
1. Identify columns d_1549 through d_1913 (365 days)
2. Extract these columns for each row
3. Store identifying columns separately

### Phase 3: Calculate Metrics
1. For each row, calculate sparsity:
   - Count zero-sales days in the 365-day window
   - Divide by 365
2. For each row, calculate cv_squared:
   - Filter out zero-sales days
   - Calculate mean and std of non-zero sales
   - Compute cv_squared = (std / mean)²
   - Handle edge case: if mean == 0, set cv_squared = 0.0

### Phase 4: Classification
1. Apply classification rules based on sparsity and cv_squared thresholds
2. Assign segment label to each SKU

### Phase 5: Output and Display
1. Combine identifying columns with calculated metrics and segments
2. Save to `item_segmentation.csv`
3. Display first 20 rows using `.head(20)`
4. Display segment distribution counts

---

## 10. Task Completion Tracking

### Real-Time Progress Tracking
- Update progress as each phase completes
- Report any issues or edge cases encountered
- Verify calculations on sample rows before processing full dataset

---

## 11. File Structure & Organization

**New Files to Create:**
- `sku_segmentation.py` - Main analysis script

**Files to Read:**
- `data/sales_train_validation.csv` - Input data

**Files to Generate:**
- `item_segmentation.csv` - Output results

---

## 12. AI Agent Instructions

### Implementation Workflow
🎯 **MANDATORY PROCESS:**
1. Read and understand the requirements thoroughly
2. Create the Python script with proper structure
3. Implement data loading with error handling
4. Implement metric calculations with edge case handling
5. Test calculations on a few sample rows manually
6. Implement classification logic
7. Generate output file
8. Display results as specified
9. Verify output format matches requirements exactly

### Communication Preferences
- Provide clear progress updates
- Explain any assumptions made
- Highlight any potential issues or edge cases found
- Show sample calculations for verification

### Code Quality Standards
- Use clear variable names
- Add comments for complex logic
- Handle edge cases explicitly
- Use pandas/numpy efficiently for performance
- Follow PEP 8 style guidelines

---

## 13. Second-Order Impact Analysis

### Impact Assessment
- **Data Integrity:** Ensure no data loss during processing - all original identifying columns must be preserved
- **Calculation Accuracy:** Edge cases (all zeros, single non-zero value) must be handled correctly
- **Performance:** Large dataset (30,000+ rows) requires efficient vectorized operations
- **Output Format:** Output CSV must match exact column order and naming specified
- **Reproducibility:** Script should be deterministic and produce consistent results

---

**🎯 Ready to Execute**

This template provides the complete framework for implementing the SKU segmentation analysis. The implementation will follow this plan step by step.

