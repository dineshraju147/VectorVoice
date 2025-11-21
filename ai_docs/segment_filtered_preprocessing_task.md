# AI Task Planning Template - Segment-Filtered Preprocessing for Transformer Training

> **About This Template:** This is a systematic framework for planning and executing technical projects with AI assistance. Use this structure to break down complex features, improvements, or fixes into manageable, trackable tasks that AI agents can execute effectively.

---

## 1. Task Overview

### Task Title
**Title:** Filter Preprocessing Pipeline for Dense-Smooth and Dense-Erratic Segments

### Goal Statement
**Goal:** Modify the M5 dataset preprocessor to filter and process only items classified as "Dense-Smooth" and "Dense-Erratic" segments from the segmentation analysis. This filtered dataset will be used to train transformer models, which require high-quality, consistent time series data. By focusing on dense segments (items with regular demand patterns), we can improve model training efficiency and forecast accuracy for these specific demand patterns.

---

## 2. Project Analysis & Current State

### Technology & Architecture
- **Frameworks & Versions:** pandas, numpy, sklearn, torch (PyTorch)
- **Language:** Python 3.x
- **Database & ORM:** N/A - Working with CSV files and pickle outputs
- **UI & Styling:** N/A - Data preprocessing pipeline
- **Authentication:** N/A
- **Key Architectural Patterns:** 
  - Data preprocessing pipeline
  - Feature engineering (lags, rolling windows)
  - Sequence generation for time series models
  - Label encoding for categorical features

### Current State
The project currently contains:
- `preprocessor.py` - Main preprocessing script that processes all items in the M5 dataset
- `data/item_segmentation.csv` - Segmentation results with columns: id, item_id, dept_id, cat_id, store_id, state_id, sparsity, cv_squared, segment
- Segmentation identifies 4 segments: Dense-Smooth, Dense-Erratic, Intermittent-Smooth, Intermittent-Erratic
- Preprocessor currently processes ALL items without filtering
- Need to add filtering logic to only process "Dense-Smooth" and "Dense-Erratic" segments

---

## 3. Context & Problem Definition

### Problem Statement
The current preprocessor processes all items in the M5 dataset, including intermittent demand patterns that may not be suitable for transformer model training. Transformer models work best with dense, regular time series data. By filtering to only "Dense-Smooth" and "Dense-Erratic" segments:
- We reduce dataset size, improving training efficiency
- We focus on items with regular demand patterns (sparsity < 0.30)
- We can train specialized models for dense demand patterns
- We ensure consistent data quality for transformer architectures

### Success Criteria
- [ ] Preprocessor successfully loads segmentation file and filters items
- [ ] Only items with "Dense-Smooth" and "Dense-Erratic" segments are processed
- [ ] Filtering happens early in the pipeline (before expensive operations like melting)
- [ ] Output data maintains all required features for transformer training
- [ ] Sequence generation functions work correctly with filtered data
- [ ] Data validation confirms correct filtering (counts match segmentation file)
- [ ] Preprocessor outputs are compatible with transformer model requirements

---

## 4. Development Mode Context

### Development Mode Context
- **🚨 Project Stage:** Active development - building transformer forecasting pipeline
- **Breaking Changes:** Acceptable - this is a new filtering feature
- **Data Handling:** Must preserve all existing preprocessing logic, just add filtering step
- **User Base:** Research/development team
- **Priority:** High - needed for transformer model training

---

## 5. Technical Requirements

### Functional Requirements
- **System must load** segmentation file from `data/item_segmentation.csv`
- **System must filter** sales data to only include items where segment is "Dense-Smooth" or "Dense-Erratic"
- **System must filter** early in pipeline (right after loading sales data, before melting)
- **System must preserve** all existing preprocessing steps (melting, merging, encoding, feature engineering)
- **System must validate** that filtering worked correctly (print counts, verify segments)
- **System must handle** cases where segmentation file is missing or has missing segments
- **System must maintain** backward compatibility with config structure

### Non-Functional Requirements
- **Performance:** Filtering should be fast (simple merge/filter operation)
- **Accuracy:** Must correctly match items by 'id' column between sales and segmentation data
- **Usability:** Clear logging of filtering results (how many items filtered, segment distribution)
- **Maintainability:** Code should be well-commented and easy to disable filtering if needed

### Technical Constraints
- Must use 'id' column to match between sales data and segmentation data
- Must filter before melting (to avoid processing unnecessary data)
- Must preserve all existing preprocessing logic
- Must work with existing config structure
- Segmentation file path should be configurable via config or default to `data/item_segmentation.csv`

---

## 6. Data & Database Changes

### Database Schema Changes
N/A - Working with CSV files, no database involved

### Data Model Updates
**Input Data Structure:**
- File: `data/item_segmentation.csv`
- Columns: id, item_id, dept_id, cat_id, store_id, state_id, sparsity, cv_squared, segment
- Segment values: "Dense-Smooth", "Dense-Erratic", "Intermittent-Smooth", "Intermittent-Erratic"

**Filtering Logic:**
- Load segmentation file
- Filter to rows where segment IN ["Dense-Smooth", "Dense-Erratic"]
- Extract list of 'id' values from filtered segmentation
- Filter sales DataFrame to only include rows where 'id' is in the filtered list

**Output Data Structure:**
- Same as current preprocessor output
- But only contains data for filtered segments
- All features preserved (lags, rollings, encoded features, etc.)

### Data Migration Plan
N/A - This is a filtering step, not a migration

---

## 7. API & Backend Changes

### Data Access Pattern Rules
- Preprocessor function `load_and_preprocess_daily(config)` will be modified
- Add new filtering step after loading sales data (line ~112)
- Add optional config parameter for segmentation file path
- Add validation and logging for filtering results

### Server Actions
N/A - This is a preprocessing script, not a server application

### Database Queries
N/A - No database involved

---

## 8. Frontend Changes
N/A - This is a backend preprocessing script

---

## 9. Implementation Plan

### Phase 1: Analysis & Validation
1. ✅ Analyze current preprocessor.py structure
2. ✅ Verify segmentation file structure and segment values
3. ✅ Identify optimal filtering point in pipeline
4. ✅ Validate transformer compatibility of current preprocessor outputs

### Phase 2: Preprocessor Analysis for Transformer Compatibility
1. ✅ Check sequence generation function (`create_sequences_daily`)
2. ✅ Verify normalization function (`normalize_data`)
3. ✅ Validate feature engineering (lags, rollings)
4. ✅ Check data types and formats (float32, proper shapes)
5. ✅ Verify log1p transform on target variable
6. ✅ Ensure static and sequential features are properly separated

### Phase 3: Implementation
1. Add segmentation file loading function
2. Add filtering logic after sales data loading
3. Add validation and logging for filtered data
4. Add config parameter for segmentation file path (optional)
5. Test filtering with sample data
6. Verify output data structure matches requirements

### Phase 4: Testing & Validation
1. Run preprocessor with filtering enabled
2. Verify filtered item counts match segmentation file
3. Check that all preprocessing steps complete successfully
4. Validate output data can be used for sequence generation
5. Test with transformer model input requirements

---

## 10. Task Completion Tracking

### Real-Time Progress Tracking
- Update this document as each phase completes
- Log any issues or deviations from plan
- Document any assumptions or design decisions

---

## 11. File Structure & Organization

**Files to Modify:**
- `preprocessor.py` - Add filtering logic in `load_and_preprocess_daily()` function

**Files to Read:**
- `data/item_segmentation.csv` - Segmentation results

**Files to Generate:**
- Same output files as current preprocessor (filtered data)

---

## 12. AI Agent Instructions

### Implementation Workflow
🎯 **MANDATORY PROCESS:**
1. **First:** Create this task template document
2. **Second:** Analyze preprocessor.py for transformer compatibility
3. **Third:** Implement filtering logic in preprocessor.py
4. **Fourth:** Add validation and logging
5. **Fifth:** Test with sample data
6. **Sixth:** Verify transformer compatibility of outputs
7. **Seventh:** Document any issues or improvements needed

### Communication Preferences
- Provide clear progress updates at each phase
- Explain any assumptions made (e.g., default segmentation file path)
- Highlight any potential issues or edge cases found
- Show validation results (item counts, segment distribution)

### Code Quality Standards
- Use clear variable names (e.g., `segmentation_df`, `filtered_ids`)
- Add comments explaining filtering logic
- Handle edge cases (missing file, no matching items)
- Use efficient pandas operations (merge/filter)
- Follow existing code style in preprocessor.py
- Add informative print statements for logging

---

## 13. Second-Order Impact Analysis

### Impact Assessment
- **Data Integrity:** Filtering must preserve all item-store combinations correctly - verify 'id' matching
- **Performance:** Early filtering reduces memory usage and processing time for subsequent steps
- **Model Training:** Filtered dataset will be smaller but higher quality - may need to adjust batch sizes
- **Reproducibility:** Filtering should be deterministic - same segmentation file should produce same results
- **Backward Compatibility:** Should add config flag to enable/disable filtering for flexibility
- **Sequence Generation:** Must verify that `create_sequences_daily` works correctly with filtered data
- **Transformer Inputs:** Must ensure filtered data produces correct sequence shapes and feature sets

### Transformer Compatibility Checklist
- ✅ Sequences are properly shaped (batch, sequence_length, features)
- ✅ Static features are separated from sequential features
- ✅ Data types are float32 (compatible with PyTorch)
- ✅ Normalization is applied correctly
- ✅ Target variable is properly transformed (log1p)
- ✅ No data leakage (lags/rollings use shift)
- ✅ Missing values are handled appropriately

---

## 14. Preprocessor Analysis for Transformer Compatibility

### Current Preprocessor Features Analysis

#### ✅ Sequence Generation (`create_sequences_daily`)
- **Status:** GOOD
- **Function:** Creates sliding window sequences (X_seq, X_static, Y)
- **Output Shapes:** 
  - X_seq: (num_samples, feature_lag, num_seq_features)
  - X_static: (num_samples, num_static_features)
  - Y: (num_samples, forecast_steps)
- **Data Type:** float32 (PyTorch compatible)
- **Compatibility:** ✅ Perfect for transformer models

#### ✅ Normalization (`normalize_data`)
- **Status:** GOOD
- **Function:** Z-score normalization with metadata tracking
- **Features:** Handles mean/std calculation and application
- **Safety:** Includes epsilon (1e-8) to prevent division by zero
- **Compatibility:** ✅ Standard normalization for neural networks

#### ✅ Feature Engineering
- **Lags:** [1, 2, 3, 7, 28] - Good mix of short and medium-term
- **Rollings:** [7, 28] - Weekly and monthly windows
- **Data Leakage Prevention:** Uses `shift(1)` for rollings ✅
- **Compatibility:** ✅ Rich feature set for transformers

#### ✅ Target Transformation
- **Transform:** log1p (log(1 + x)) applied to sales
- **Purpose:** Handles skewed distributions, ensures non-negative
- **Compatibility:** ✅ Standard for count/time series data

#### ✅ Categorical Encoding
- **Method:** LabelEncoder from sklearn
- **Features:** item_id, dept_id, cat_id, store_id, state_id, events
- **Compatibility:** ✅ Encoded features work with transformers

#### ⚠️ Potential Issues to Verify
1. **Date Features:** day_of_week, month, year - should be normalized or encoded
2. **SNAP Features:** Binary (0/1) - should be fine as-is
3. **Price Features:** sell_price - should be normalized
4. **Sequence Length:** Need to verify minimum sequence length requirements

### Recommendations
1. ✅ Filtering will not break any existing functionality
2. ✅ All transformer-compatible features are preserved
3. ⚠️ Consider normalizing date features (day_of_week, month) if using as sequential features
4. ⚠️ Verify sell_price is included in normalization if used as a feature

---

**🎯 Ready to Execute**

This template provides the complete framework for implementing segment-based filtering in the preprocessor. The implementation will follow this plan step by step, ensuring transformer compatibility throughout.

