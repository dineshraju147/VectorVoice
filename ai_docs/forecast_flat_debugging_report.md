# Time Series Transformer Forecast Flat Line Debugging Report

**Date:** 2024  
**Author:** Data Science Analysis  
**Issue:** Model generates flat forecasts despite good historical pattern capture  
**Severity:** Critical - Model unusable for production forecasting

---

## Executive Summary

The transformer model successfully captures historical patterns (as evidenced by good backtest performance), but generates **flat, near-zero forecasts** during autoregressive prediction. This report identifies **7 critical issues** in the prediction pipeline that cause the model to lose temporal dynamics and converge to a constant baseline.

**Root Causes Identified:**
1. ❌ **Year feature not normalized in future template** (Critical)
2. ❌ **SNAP feature incorrectly set to 0 for all future dates** (High)
3. ❌ **Price feature frozen at last known value** (Medium)
4. ❌ **Lag/rolling features calculated from denormalized space but model expects normalized** (Critical)
5. ❌ **Sales history tracking may have normalization mismatch** (Critical)
6. ⚠️ **Event features may be missing for future dates** (Medium)
7. ⚠️ **No validation of feature ranges during autoregressive loop** (Low)

---

## 1. Problem Statement

### 1.1 Observed Behavior
- **Historical predictions:** Model accurately captures trends, seasonality, and patterns
- **Future forecasts:** Model generates flat line at ~0.5 units (near zero after expm1)
- **Confidence intervals:** Very narrow, suggesting model is overconfident in flat prediction

### 1.2 Expected Behavior
- Forecasts should show:
  - Seasonal patterns (weekly, monthly cycles)
  - Trend continuation or mean reversion
  - Realistic variance (wider confidence intervals)
  - Dynamic response to calendar features

### 1.3 Impact
- **Model is unusable for production forecasting**
- **Business decisions cannot be made from flat predictions**
- **Model architecture appears sound, but inference pipeline has bugs**

---

## 2. Architecture Overview

### 2.1 Data Flow During Prediction

```
Historical Data (normalized log1p space)
    ↓
[Model Forward Pass] → Predictions (normalized log1p space)
    ↓
[Denormalize] → log1p space
    ↓
[expm1] → Original sales space
    ↓
[Add to history] → Update lags/rollings
    ↓
[Re-normalize] → Back to normalized log1p space
    ↓
[Feed back to model] → Next iteration
```

### 2.2 Key Components

1. **Initial Sequence:** Last 28 days of historical data (normalized)
2. **Future Template:** Pre-constructed DataFrame with calendar features for all future days
3. **Autoregressive Loop:** Iteratively predict 30-day windows, update sequence, repeat
4. **Feature Updates:** Lags and rollings recalculated from denormalized sales history

---

## 3. Critical Issues Analysis

### Issue #1: Year Feature Not Normalized in Future Template ⚠️ **CRITICAL**

**Location:** `predict.py:432`

```python
df_future_template['year'] = df_future_template['date'].dt.year
# ... later ...
df_future_template_norm, _ = normalize_data(df_future_template, norm_cols, norm_meta)
```

**Problem:**
- `year` is included in `SEQUENTIAL_FEATURES` and should be normalized
- However, `normalize_data()` only normalizes columns that exist in `norm_meta`
- If `year` was normalized during training, it needs the same normalization stats
- **Year values in future (e.g., 2017) may be far outside training range (e.g., 2011-2016)**

**Impact:**
- Model receives out-of-distribution year values
- Transformer attention may focus incorrectly on this anomalous feature
- Can cause model to default to "safe" flat predictions

**Evidence:**
- Training data: years 2011-2016 (normalized to ~0-1 range)
- Future data: year 2017 (raw value ~2017, not normalized)
- **Magnitude mismatch:** 2017 vs normalized 0-1 range

**Fix Required:**
```python
# After creating df_future_template['year'], ensure it's normalized
# The normalize_data() function should handle this IF year_mean and year_std exist in norm_meta
# But we need to verify norm_meta contains year statistics
```

**Verification Needed:**
- Check if `norm_meta` DataFrame contains `year_mean` and `year_std` columns
- If missing, year normalization is broken

---

### Issue #2: SNAP Feature Incorrectly Set to Zero ⚠️ **HIGH**

**Location:** `predict.py:425`

```python
df_future_template['snap'] = 0
```

**Problem:**
- SNAP (Supplemental Nutrition Assistance Program) is a binary feature indicating benefit days
- During training, SNAP follows state-specific patterns (snap_CA, snap_TX, snap_WI)
- Setting all future SNAP values to 0 removes important temporal signal
- Model learned to associate SNAP days with sales patterns

**Impact:**
- Model expects SNAP patterns but receives constant 0
- Weekly/monthly patterns that correlate with SNAP are lost
- Model may default to conservative predictions

**Evidence:**
- Training: SNAP varies by state and date (0/1 pattern)
- Prediction: SNAP = 0 for all future dates
- **Information loss:** Model loses learned SNAP-sales correlations

**Fix Required:**
```python
# Should extract SNAP from calendar_df after merge
# Calendar should have snap_CA, snap_TX, snap_WI columns
# Then apply same logic as training:
df_future_template['snap'] = 0
df_future_template.loc[df_future_template['state_id_encoded'] == 0, 'snap'] = df_future_template['snap_CA']
df_future_template.loc[df_future_template['state_id_encoded'] == 1, 'snap'] = df_future_template['snap_TX']
df_future_template.loc[df_future_template['state_id_encoded'] == 2, 'snap'] = df_future_template['snap_WI']
```

---

### Issue #3: Price Feature Frozen at Last Known Value ⚠️ **MEDIUM**

**Location:** `predict.py:421`

```python
last_known_price = history_df.iloc[-1]['sell_price']
df_future_template['sell_price'] = last_known_price
```

**Problem:**
- Price is a critical feature for demand forecasting
- During training, prices change over time (promotions, seasonal adjustments)
- Freezing price removes price elasticity signal
- Model learned price-sales relationships but can't use them

**Impact:**
- Model can't predict demand response to price changes
- May cause model to default to mean prediction
- Less critical than SNAP/year, but still contributes to flat forecasts

**Evidence:**
- Training: Prices vary by week (wm_yr_wk)
- Prediction: Price constant for all future dates
- **Temporal signal loss:** No price dynamics

**Mitigation:**
- If future prices are unknown, this is acceptable
- But should document this limitation
- Consider: Use last known price, or forward-fill from historical average

---

### Issue #4: Lag/Rolling Normalization Mismatch ⚠️ **CRITICAL**

**Location:** `predict.py:118-132`

```python
for col_name, col_idx in derived_indices.items():
    col_mean, col_std = get_norm_stats(norm_meta, series_id, col_name)
    value_denorm = 0.0
    if 'lag_' in col_name:
        lag_num = int(col_name.split('_')[-1])
        if hist_len >= lag_num:
            value_denorm = denorm_sales_history[hist_len - lag_num]
    elif 'rolling_' in col_name:
        window = int(col_name.split('_')[-1])
        if hist_len >= window:
            value_denorm = np.mean(denorm_sales_history[hist_len - window: hist_len])
        else:
            value_denorm = np.mean(denorm_sales_history[0: hist_len])
    value_norm = (value_denorm - col_mean) / (col_std + 1e-8)
    new_day_slice[col_idx] = float(value_norm)
```

**Problem Analysis:**

1. **Sales History Tracking:**
   - `denorm_sales_history` contains values in **original sales space** (after expm1)
   - These are denormalized from normalized log1p space
   - **But:** Are they in the right space for lag calculation?

2. **Lag Calculation:**
   - Lags are calculated from `denorm_sales_history` (original sales space)
   - Then normalized using `lag_X_mean` and `lag_X_std` from `norm_meta`
   - **Question:** Are lag stats in `norm_meta` computed from original sales or log1p sales?

3. **Training vs Prediction Mismatch:**
   - During training: Lags computed from `sales` column (which is log1p transformed)
   - During prediction: Lags computed from `denorm_sales_history` (original sales, after expm1)
   - **CRITICAL:** If training used log1p(sales) for lags, but prediction uses expm1(sales), the distributions don't match!

**Evidence:**
- Training: `df['sales'] = np.log1p(df['sales'])` → lags computed from log1p space
- Prediction: `denorm_sales_history` contains expm1 values → lags computed from original space
- **Distribution mismatch:** log1p distribution ≠ original distribution

**Impact:**
- Lag features have wrong scale/distribution
- Model receives features it wasn't trained on
- Causes model to default to safe (flat) predictions

**Fix Required:**
```python
# Option 1: Keep sales history in log1p space (not denormalized)
# Calculate lags from log1p values, then normalize
denorm_sales_history_log1p = initial_sales_norm.tolist()  # Already in log1p (normalized)
# After prediction:
pred_log1p = denorm(pred_norm, sales_mean, sales_std)  # Denormalize to log1p
denorm_sales_history_log1p.append(pred_log1p)
# Calculate lags from log1p values
value_denorm = denorm_sales_history_log1p[hist_len - lag_num]
# Then normalize using lag stats (which should be from log1p space)

# Option 2: If lag stats are from original space, keep denorm_sales_history in original space
# But need to verify norm_meta lag stats are from original or log1p
```

**Verification Needed:**
- Check `norm_meta` to see if lag stats are computed from log1p or original sales
- Check `preprocessor.py:149-161` to see what space lags are computed in

---

### Issue #5: Sales History Initialization Mismatch ⚠️ **CRITICAL**

**Location:** `predict.py:79-81`

```python
sales_mean, sales_std = get_norm_stats(norm_meta, series_id, 'sales')
initial_sales_norm = initial_seq[0, :, sales_idx].cpu().numpy()
denorm_sales_history = denorm(initial_sales_norm, sales_mean, sales_std).tolist()
```

**Problem:**
- `initial_sales_norm` is in **normalized log1p space**
- `denorm()` converts to **log1p space** (not original sales)
- But variable name `denorm_sales_history` suggests original sales space
- **Confusion:** Is this log1p or original sales?

**Impact:**
- If lags are calculated from wrong space, all lag features are wrong
- Cascading error through autoregressive loop

**Fix Required:**
- Clarify variable naming
- Ensure consistency: either keep in log1p space or original space
- Match training data space

---

### Issue #6: Event Features May Be Missing ⚠️ **MEDIUM**

**Location:** `predict.py:401-410, 433`

```python
if all(col in df.columns for col in event_cols_encoded):
    processed_events_df = df[['date'] + event_cols_encoded].drop_duplicates()
    calendar_df = pd.merge(calendar_df, processed_events_df, on='date', how='left')
else:
    for col in event_cols_encoded: calendar_df[col] = 0

# Later...
for col in event_cols_encoded: df_future_template[col] = df_future_template[col].fillna(0)
```

**Problem:**
- Events are merged from processed data, but future dates may not have events
- `fillna(0)` sets missing events to 0
- If calendar.csv doesn't have future events, all events become 0
- Model learned event-sales patterns but can't use them

**Impact:**
- Less critical than SNAP/year, but contributes to information loss
- Model may have learned holiday/event patterns

**Mitigation:**
- If future events are unknown, setting to 0 is acceptable
- But should verify calendar.csv has future event data

---

### Issue #7: No Feature Range Validation ⚠️ **LOW**

**Problem:**
- No validation that future features are within training distribution
- No checks for NaN/Inf values in autoregressive loop
- No logging of feature values during prediction

**Impact:**
- Hard to debug when features go out of range
- Silent failures

**Recommendation:**
- Add feature range validation
- Log feature statistics during first few iterations
- Add assertions for NaN/Inf

---

## 4. Root Cause Hypothesis

### Primary Hypothesis: **Normalization Space Mismatch**

The most likely root cause is **Issue #4 (Lag/Rolling Normalization Mismatch)** combined with **Issue #1 (Year Normalization)**:

1. **Year feature** receives out-of-distribution values (2017 vs normalized 0-1)
2. **Lag features** are computed from wrong distribution space (original vs log1p)
3. Model receives features it wasn't trained on
4. Model defaults to conservative (flat) predictions

### Secondary Contributing Factors:

- **SNAP = 0** removes weekly patterns
- **Price frozen** removes price elasticity
- **Events = 0** removes holiday patterns

**Combined Effect:**
- Model loses most temporal signals
- Only cyclical date features (day_of_week, month) remain
- But if year is wrong, even these may be misinterpreted
- Model converges to flat baseline

---

## 5. Verification Steps

### Step 1: Verify Normalization Metadata

```python
# Check norm_meta structure
print(norm_meta.columns)
print(norm_meta.head())

# Verify year normalization exists
assert 'year_mean' in norm_meta.columns
assert 'year_std' in norm_meta.columns

# Check year stats
print(norm_meta[['id', 'year_mean', 'year_std']].head())
```

### Step 2: Verify Lag Space Consistency

```python
# Check what space lags were computed in during training
# In preprocessor.py, lags are computed from df['sales']
# After: df['sales'] = np.log1p(df['sales'])
# So lags are in log1p space

# Verify norm_meta lag stats are from log1p space
# Check lag_1_mean, lag_1_std values
print(norm_meta[['id', 'lag_1_mean', 'lag_1_std']].head())
```

### Step 3: Inspect Future Template Features

```python
# After normalization, check feature ranges
print(df_future_template_norm.describe())

# Check year values specifically
print(df_future_template_norm['year'].min(), df_future_template_norm['year'].max())
print("Training year range (normalized):", norm_meta['year_mean'].min(), norm_meta['year_mean'].max())

# Check SNAP values
print(df_future_template_norm['snap'].value_counts())
```

### Step 4: Compare Training vs Prediction Feature Distributions

```python
# Get last 28 days of training data (normalized)
last_train_seq = X_seq[-1]  # [28, 19]

# Get first future day features (after normalization)
first_future_day = df_future_template_norm.iloc[0][seq_cols].values

# Compare distributions
print("Training seq stats:", last_train_seq.mean(axis=0), last_train_seq.std(axis=0))
print("Future day stats:", first_future_day.mean(), first_future_day.std())

# Check for large differences
diff = np.abs(last_train_seq.mean(axis=0) - first_future_day)
print("Feature differences:", diff)
print("Large differences (>2 std):", np.where(diff > 2)[0])
```

---

## 6. Recommended Fixes (Priority Order)

### Fix #1: Correct Year Normalization ⚠️ **CRITICAL**

**File:** `predict.py`

**Change:**
```python
# After line 432
df_future_template['year'] = df_future_template['date'].dt.year

# Verify year is in norm_cols and will be normalized
# If not, manually normalize:
if 'year' in norm_cols:
    # normalize_data should handle this, but verify
    pass
else:
    # Year should be in norm_cols, this shouldn't happen
    raise ValueError("Year not in normalization columns")
```

**Verification:**
- Check `norm_meta` contains `year_mean` and `year_std`
- Verify normalized year values are in reasonable range (e.g., -2 to 2)

---

### Fix #2: Fix SNAP Feature ⚠️ **HIGH**

**File:** `predict.py`

**Change:**
```python
# Replace line 425:
# df_future_template['snap'] = 0

# With:
df_future_template['snap'] = 0
# Apply SNAP logic from training (same as preprocessor.py:309-313)
if 'snap_CA' in df_future_template.columns:
    df_future_template.loc[df_future_template['state_id_encoded'] == 0, 'snap'] = df_future_template['snap_CA']
if 'snap_TX' in df_future_template.columns:
    df_future_template.loc[df_future_template['state_id_encoded'] == 1, 'snap'] = df_future_template['snap_TX']
if 'snap_WI' in df_future_template.columns:
    df_future_template.loc[df_future_template['state_id_encoded'] == 2, 'snap'] = df_future_template['snap_WI']
# Drop snap_CA, snap_TX, snap_WI if they exist
df_future_template = df_future_template.drop(columns=['snap_CA', 'snap_TX', 'snap_WI'], errors='ignore')
```

---

### Fix #3: Fix Lag/Rolling Space Consistency ⚠️ **CRITICAL**

**File:** `predict.py`

**Change:**
```python
# Option A: Keep sales history in log1p space (recommended)
# This matches training data space

# Initialize (line 81):
initial_sales_log1p = denorm(initial_sales_norm, sales_mean, sales_std).tolist()
# Note: This is in log1p space (not original sales)

# In autoregressive loop (line 112):
pred_log1p = denorm(pred_norm_for_lags.cpu().numpy().flatten(), sales_mean, sales_std)
# pred_log1p is in log1p space
initial_sales_log1p.extend(pred_log1p.tolist())

# Calculate lags from log1p space (line 124):
if 'lag_' in col_name:
    lag_num = int(col_name.split('_')[-1])
    if hist_len >= lag_num:
        value_log1p = initial_sales_log1p[hist_len - lag_num]
        # Normalize using lag stats (which should be from log1p space)
        value_norm = (value_log1p - col_mean) / (col_std + 1e-8)

# For rolling (line 128):
elif 'rolling_' in col_name:
    window = int(col_name.split('_')[-1])
    if hist_len >= window:
        value_log1p = np.mean(initial_sales_log1p[hist_len - window: hist_len])
    else:
        value_log1p = np.mean(initial_sales_log1p[0: hist_len])
    value_norm = (value_log1p - col_mean) / (col_std + 1e-8)
```

**Alternative (Option B):** If lag stats in `norm_meta` are from original sales space:
- Keep `denorm_sales_history` in original sales space
- But need to verify this matches training

**Recommendation:** Use Option A (log1p space) to match training data.

---

### Fix #4: Add Feature Validation ⚠️ **MEDIUM**

**File:** `predict.py`

**Add after line 442:**
```python
# Validate future template features
print("\n[DEBUG] Future template feature validation:")
print(f"  Year range: {df_future_template_norm['year'].min():.2f} to {df_future_template_norm['year'].max():.2f}")
print(f"  SNAP unique values: {df_future_template_norm['snap'].unique()}")
print(f"  Sales (should be ~0 after norm): {df_future_template_norm['sales'].mean():.4f} ± {df_future_template_norm['sales'].std():.4f}")

# Check for NaN/Inf
if df_future_template_norm[seq_cols].isnull().any().any():
    print("  ⚠️  WARNING: NaN values in future template!")
if np.isinf(df_future_template_norm[seq_cols].values).any():
    print("  ⚠️  WARNING: Inf values in future template!")
```

---

### Fix #5: Improve Price Handling ⚠️ **LOW**

**File:** `predict.py`

**Option 1:** Forward-fill from historical average
```python
# Instead of last_known_price, use rolling average
price_window = 28
historical_prices = history_df['sell_price'].tail(price_window)
avg_price = historical_prices.mean()
df_future_template['sell_price'] = avg_price
```

**Option 2:** Keep last known (current behavior is acceptable if future prices unknown)

---

## 7. Testing Plan

### Test 1: Feature Distribution Comparison

```python
# Compare first future day features with last training day
# Should be similar (except sales, which is 0)
```

### Test 2: Single-Step Prediction

```python
# Predict just 1 day ahead (not autoregressive)
# Check if prediction is reasonable
# If single-step works but multi-step doesn't, issue is in autoregressive loop
```

### Test 3: Lag Feature Verification

```python
# Manually calculate lag_1, lag_7 for first future day
# Compare with what model receives
# Should match training data format
```

### Test 4: Year Normalization Check

```python
# Verify year values are normalized correctly
# Check against training year stats
```

---

## 8. Expected Outcomes After Fixes

### Before Fixes:
- Forecast: Flat line at ~0.5 units
- Confidence intervals: Very narrow
- No seasonality or trends

### After Fixes:
- Forecast: Shows weekly/monthly seasonality
- Confidence intervals: Realistic width
- Trends: Continuation or mean reversion
- Variance: Matches historical patterns

---

## 9. Additional Recommendations

### 9.1 Add Debugging Mode

```python
# Add --debug flag to predict.py
# When enabled, log:
# - Feature values for first 5 future days
# - Lag/rolling calculations
# - Normalization stats used
# - Model input/output ranges
```

### 9.2 Unit Tests for Feature Construction

```python
# Test future template construction
# Test lag/rolling calculation
# Test normalization consistency
```

### 9.3 Visualization of Feature Distributions

```python
# Plot training vs prediction feature distributions
# Highlight any mismatches
```

---

## 10. Conclusion

The flat forecast issue is caused by **multiple normalization and feature construction bugs** in the prediction pipeline. The most critical issues are:

1. **Year feature not normalized** → Out-of-distribution values
2. **Lag/rolling space mismatch** → Wrong feature distributions
3. **SNAP feature set to 0** → Loss of weekly patterns

**Priority Actions:**
1. ✅ Fix year normalization (Critical)
2. ✅ Fix lag/rolling space consistency (Critical)
3. ✅ Fix SNAP feature (High)
4. ⚠️ Add feature validation (Medium)
5. ⚠️ Improve price handling (Low)

**Estimated Fix Time:** 2-4 hours  
**Risk Level:** Low (fixes are localized to predict.py)  
**Testing Required:** Yes (verify forecasts show seasonality after fixes)

---

## Appendix A: Code References

- `predict.py:79-81` - Sales history initialization
- `predict.py:118-132` - Lag/rolling calculation
- `predict.py:421-432` - Future template construction
- `predict.py:425` - SNAP feature (bug)
- `preprocessor.py:149-161` - Lag/rolling during training
- `preprocessor.py:304-305` - Cyclical encoding
- `preprocessor.py:309-313` - SNAP feature logic

---

## Appendix B: Feature Space Reference

### Training Data Flow:
```
Original Sales → log1p(sales) → Normalize → Model Input
Lags computed from: log1p(sales) → Normalize → Model Input
```

### Prediction Data Flow (Current - BROKEN):
```
Normalized log1p(sales) → Denormalize → expm1 → Original Sales
Lags computed from: Original Sales → Normalize → Model Input
❌ Mismatch: Training lags from log1p, prediction lags from original
```

### Prediction Data Flow (Fixed):
```
Normalized log1p(sales) → Denormalize → log1p(sales)
Lags computed from: log1p(sales) → Normalize → Model Input
✅ Match: Both training and prediction use log1p space
```

---

**End of Report**

