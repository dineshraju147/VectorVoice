# Preprocessor Enhancement Task - Group-wise Normalization & Feature Engineering

## 1. Task Overview

### Task Title
**Title:** Enhance M5 Preprocessor with Group-wise Normalization, Cyclical Date Encoding, and Configurable Segmentation

### Goal Statement
**Goal:** Improve the M5 forecasting transformer's preprocessing pipeline by implementing group-wise normalization (per time series ID), proper cyclical encoding for temporal features, and moving segmentation configuration to config files for better maintainability. This will enhance model performance by preserving relative patterns within each time series while properly encoding cyclical temporal relationships.

---

## 2. Project Analysis & Current State

### Technology & Architecture
- **Frameworks & Versions:** PyTorch, pandas, numpy, sklearn
- **Language:** Python 3.x
- **Model Architecture:** Transformer-based time series forecasting (EnhancedForecastingModel)
- **Data Format:** Daily-level time series with hierarchical structure (item-store combinations)
- **Key Architectural Patterns:** 
  - Sequence-to-sequence forecasting
  - Autoregressive prediction
  - Quantile regression for uncertainty estimation

### Current State
**Working:**
- ✅ Basic preprocessing pipeline loads and processes M5 data
- ✅ Sequence generation for transformer input
- ✅ Global normalization (mean/std across all data)
- ✅ Segmentation filtering (hardcoded in preprocessor)
- ✅ Lag and rolling window features
- ✅ Categorical encoding

**Needs Improvement:**
- ⚠️ Normalization is global (loses per-series patterns)
- ⚠️ Date features (day_of_week, month) are raw integers (not cyclical)
- ⚠️ Segmentation config is hardcoded in preprocessor
- ⚠️ Price features normalization needs verification
- ⚠️ Normalization metadata format incompatible with group-wise approach

---

## 3. Context & Problem Definition

### Problem Statement
The current preprocessing pipeline uses global normalization, which centers all time series around a global mean. This is problematic because:
1. **Different scales:** Items have vastly different sales volumes (e.g., food items vs. household items)
2. **Lost patterns:** Global normalization obscures relative patterns within each series
3. **Poor generalization:** Model struggles to learn series-specific patterns

Additionally:
- **Date features** (day_of_week, month) are treated as linear integers, but they're cyclical (day 6 is adjacent to day 0)
- **Segmentation configuration** is hardcoded, making it difficult to experiment with different segment combinations
- **Price normalization** may not be properly handled

### Success Criteria
- [ ] Group-wise normalization implemented (normalize by 'id' group)
- [ ] Normalization metadata stored as DataFrame (compatible with group-wise stats)
- [ ] Date features (day_of_week, month) converted to cyclical encoding (sin/cos)
- [ ] Segmentation configuration moved to config files
- [ ] train.py updated to pass segmentation config to preprocessor
- [ ] predict.py updated to handle new normalization format
- [ ] All existing functionality preserved (backward compatibility where possible)
- [ ] Price features properly normalized
- [ ] Code tested and verified with existing transformer model

---

## 4. Development Mode Context

### Development Mode Context
- **🚨 Project Stage:** Active development - enhancing existing production-ready model
- **Breaking Changes:** Acceptable - normalization format change is necessary improvement
- **Data Handling:** Must preserve all existing data processing logic except normalization
- **User Base:** Internal data science team
- **Priority:** Stability > Speed - ensure correctness over speed

---

## 5. Technical Requirements

### Functional Requirements

**Normalization:**
- System automatically normalizes features per time series ID (group-wise)
- System stores normalization metadata as DataFrame with columns: `id`, `{feature}_mean`, `{feature}_std`
- System handles missing IDs in validation/test (fill with 0-centered values)
- System prevents division by zero (std = 1.0 if std == 0)

**Date Features:**
- System converts `day_of_week` (0-6) to cyclical encoding (sin/cos) → 2 features
- System converts `month` (1-12) to cyclical encoding (sin/cos) → 2 features
- System keeps `year` as normalized value (or removes if not needed)

**Segmentation:**
- User can configure segmentation via config files
- System filters items based on segmentation file and target segments
- System provides clear error messages if segmentation fails

**Price Features:**
- System includes `sell_price` in group-wise normalization
- System handles missing prices (forward fill, then mean fill)

### Non-Functional Requirements
- **Performance:** Group-wise normalization should not significantly slow preprocessing (< 2x current time)
- **Memory:** Normalization metadata should be stored efficiently (DataFrame format)
- **Compatibility:** Must work with existing transformer model architecture
- **Maintainability:** Config-driven approach for easy experimentation

### Technical Constraints
- Must maintain compatibility with existing `create_sequences_daily` function
- Must preserve sequence shapes: `(batch, seq_len, features)`
- Must work with existing `EnhancedForecastingModel` architecture
- Must handle edge cases (empty sequences, missing data)

---

## 6. Data & Database Changes

### Data Model Updates

**Normalization Metadata Format:**
```python
# Old format (Dict):
norm_meta = {
    'sales': {'mean': 2.5, 'std': 1.2},
    'sell_price': {'mean': 3.1, 'std': 0.8}
}

# New format (DataFrame):
norm_meta = pd.DataFrame({
    'id': ['FOODS_1_001_CA_1', ...],
    'sales_mean': [2.5, ...],
    'sales_std': [1.2, ...],
    'sell_price_mean': [3.1, ...],
    'sell_price_std': [0.8, ...]
})
```

**Date Features:**
```python
# Old format:
day_of_week: [0, 1, 2, 3, 4, 5, 6]  # Single integer column
month: [1, 2, 3, ..., 12]            # Single integer column

# New format:
day_of_week_sin: [0.0, 0.866, 0.866, ...]  # Cyclical encoding
day_of_week_cos: [1.0, 0.5, -0.5, ...]     # Cyclical encoding
month_sin: [0.5, 0.866, 1.0, ...]          # Cyclical encoding
month_cos: [0.866, 0.5, 0.0, ...]          # Cyclical encoding
```

### Configuration Schema

**config_m5.yaml additions:**
```yaml
dataset:
  # ... existing fields ...
  segmentation_path: 'data/item_segmentation.csv'  # NEW
  target_segments:                                  # NEW
    - 'Dense-Smooth'
    - 'Dense-Erratic'
```

---

## 7. API & Backend Changes

### Function Signatures

**preprocessor.py:**
```python
# OLD:
def normalize_data(
    df: pd.DataFrame, 
    columns: List[str], 
    norm_meta: Dict = None
) -> Tuple[pd.DataFrame, Dict]

# NEW:
def normalize_data(
    df: pd.DataFrame, 
    columns: List[str], 
    norm_meta: Union[pd.DataFrame, None] = None
) -> Tuple[pd.DataFrame, pd.DataFrame]

# OLD:
def load_and_preprocess_daily(config):
    # segmentation_path and target_segments hardcoded

# NEW:
def load_and_preprocess_daily(config):
    # segmentation_path and target_segments from config['dataset']
```

**train.py:**
```python
# build_dataset function needs update:
def build_dataset(
    df: pd.DataFrame,
    model_config: Dict,
    norm_meta: Union[pd.DataFrame, None]  # Changed from Dict
) -> Tuple[TensorDataset, pd.DataFrame]:  # Changed return type
```

**predict.py:**
```python
# normalize_data calls need update to handle DataFrame format
# denorm function may need update
```

---

## 8. Implementation Plan

### Phase 1: Configuration Updates
1. **Update config_m5.yaml**
   - Add `segmentation_path` field
   - Add `target_segments` field with default values
   - Document new fields

### Phase 2: Preprocessor Enhancements
1. **Update normalize_data function**
   - Change to group-wise normalization (by 'id')
   - Return DataFrame instead of Dict
   - Handle training vs. inference modes
   - Add proper error handling

2. **Add cyclical encoding function**
   - Create `apply_cyclical_encoding` function
   - Convert day_of_week (0-6) → sin/cos
   - Convert month (1-12) → sin/cos
   - Update feature names in SEQUENTIAL_FEATURES

3. **Update load_and_preprocess_daily**
   - Read segmentation config from config dict
   - Apply cyclical encoding to date features
   - Ensure price features are normalized

### Phase 3: Training Script Updates
1. **Update train.py**
   - Modify `build_dataset` to handle DataFrame norm_meta
   - Update metadata saving to store DataFrame
   - Ensure backward compatibility

### Phase 4: Prediction Script Updates
1. **Update predict.py**
   - Modify normalization calls to handle DataFrame
   - Update denorm function if needed
   - Test with new normalization format

### Phase 5: Model Config Updates
1. **Update model_config_enhanced_m5.yaml**
   - Update SEQUENTIAL_FEATURES to include cyclical date features
   - Update input_dim_seq count (add 2 for date features: 4 new - 2 old = +2)

### Phase 6: Testing & Validation
1. **Test preprocessing pipeline**
   - Verify group-wise normalization works
   - Verify cyclical encoding is correct
   - Verify segmentation filtering works
   - Check sequence shapes are correct

2. **Test training pipeline**
   - Run training with new preprocessing
   - Verify model trains successfully
   - Check metrics are reasonable

3. **Test prediction pipeline**
   - Generate predictions with new preprocessing
   - Verify forecasts are reasonable

---

## 9. File Structure & Organization

### Files to Modify
1. **config/config_m5.yaml**
   - Add segmentation configuration

2. **pre_processing/preprocessor.py**
   - Replace `normalize_data` function
   - Add `apply_cyclical_encoding` function
   - Update `load_and_preprocess_daily` to read config

3. **train.py**
   - Update `build_dataset` function
   - Update metadata handling

4. **predict.py**
   - Update normalization calls
   - Update denorm if needed

5. **config/model_config_enhanced_m5.yaml**
   - Update SEQUENTIAL_FEATURES list
   - Update input_dim_seq count

### New Functions to Add
- `apply_cyclical_encoding(df, date_col, max_val)` in preprocessor.py
- Helper functions for cyclical encoding

---

## 10. Technical Details

### Cyclical Encoding Formula
```python
# For day_of_week (0-6):
day_sin = sin(2 * π * day / 7)
day_cos = cos(2 * π * day / 7)

# For month (1-12):
month_sin = sin(2 * π * (month - 1) / 12)
month_cos = cos(2 * π * (month - 1) / 12)
```

### Group-wise Normalization Logic
```python
# Training: Calculate stats per group
stats = df.groupby('id')[columns].agg(['mean', 'std'])

# Apply normalization
df_norm = df.merge(stats, on='id')
df_norm[col] = (df_norm[col] - df_norm[f'{col}_mean']) / df_norm[f'{col}_std']
```

### Feature Count Changes
- **Before:** 17 sequential features
- **After:** 19 sequential features
  - Remove: day_of_week (1), month (1)
  - Add: day_of_week_sin (1), day_of_week_cos (1), month_sin (1), month_cos (1)
  - Net: +2 features

---

## 11. AI Agent Instructions

### Implementation Workflow
🎯 **MANDATORY PROCESS:**
1. **Read and understand** all existing code files
2. **Create task template** (this document) first
3. **Implement changes** in order: config → preprocessor → train → predict
4. **Test each phase** before moving to next
5. **Update documentation** as you go
6. **Verify backward compatibility** where possible

### Communication Preferences
- Provide clear explanations for technical decisions
- Explain why cyclical encoding is better than normalization for dates
- Explain why group-wise normalization is better than global
- Show before/after examples where helpful

### Code Quality Standards
- Follow existing code style
- Add comprehensive comments for complex logic
- Include error handling for edge cases
- Preserve existing function signatures where possible
- Add type hints for new functions

---

## 12. Second-Order Impact Analysis

### Impact Assessment

**Breaking Changes:**
- Normalization metadata format change (Dict → DataFrame)
  - **Impact:** train.py and predict.py must be updated
  - **Mitigation:** Update all normalization calls simultaneously

- Sequential features count change (17 → 19)
  - **Impact:** Model architecture must be updated
  - **Mitigation:** Update model_config_enhanced_m5.yaml

**Performance Concerns:**
- Group-wise normalization may be slower
  - **Impact:** Preprocessing time may increase
  - **Mitigation:** Use efficient pandas groupby operations

**User Workflow Impacts:**
- Config file changes required
  - **Impact:** Users must update config files
  - **Mitigation:** Provide clear documentation and examples

**Model Performance:**
- Group-wise normalization should improve model performance
- Cyclical encoding should improve temporal pattern learning
- Overall: Expected positive impact

---

## 13. Validation & Testing Plan

### Unit Tests Needed
- [ ] Test group-wise normalization on sample data
- [ ] Test cyclical encoding produces correct values
- [ ] Test segmentation filtering works correctly
- [ ] Test edge cases (empty groups, zero std, etc.)

### Integration Tests Needed
- [ ] Test full preprocessing pipeline
- [ ] Test training with new preprocessing
- [ ] Test prediction with new preprocessing
- [ ] Verify model metrics are reasonable

### Validation Checklist
- [ ] All sequences have correct shapes
- [ ] Normalization metadata is saved correctly
- [ ] Date features are properly encoded
- [ ] Price features are normalized
- [ ] Segmentation filtering works
- [ ] Model trains successfully
- [ ] Predictions are generated correctly

---

## 14. Rollback Plan

If issues arise:
1. **Keep old normalization function** as backup
2. **Version control** all changes
3. **Test incrementally** - can rollback individual components
4. **Document** any issues encountered

---

**Status:** 📋 **PLANNING COMPLETE - READY FOR IMPLEMENTATION**

**Next Steps:**
1. Review and approve this plan
2. Begin Phase 1: Configuration Updates
3. Proceed through phases sequentially
4. Test thoroughly before finalizing

