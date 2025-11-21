# Forecast Over-Smoothing Analysis

**Date:** 2024  
**Status:** 🔍 Root Cause Identified  
**Issue:** Model generates overly smooth forecasts despite technical fixes

---

## Executive Summary

Despite implementing all critical fixes (log1p space consistency, SNAP features, year normalization), the model still produces **overly smooth forecasts** that don't capture the volatility and spikiness of the actual sales data. This is a **model architecture and training issue**, not a prediction pipeline bug.

---

## Observed Behavior

### From the Prediction Plot:

1. **Historical Predictions (Red Dashed Line):**
   - Much smoother than actual sales (blue bars)
   - Hovers between 0-2 units, occasionally peaking at 2-3 units
   - Maximum around 7 units in late 2015
   - **Does NOT capture the daily volatility** (spikes up to 12 units, frequent zeros)

2. **Future Forecast (Dark Green Line):**
   - Very flat and regular: oscillating between 0.5-1.5 units
   - Highly regular cyclical pattern (weekly seasonality)
   - **No spikes, no volatility, no intermittent demand pattern**
   - Remains flat over entire 5-year forecast horizon

3. **Actual Historical Sales (Blue Bars):**
   - Highly volatile with frequent spikes (up to 12 units)
   - Many days with zero sales
   - Intermittent demand pattern
   - Periods of high activity (late 2013, mid-2014, late 2015)

---

## Root Causes

### 1. Quantile Loss at Q50 (Median) Naturally Smooths ⚠️ **PRIMARY ISSUE**

**Problem:**
- The model is trained with `QuantileLoss` at quantiles [0.1, 0.5, 0.9]
- **Q50 (median) is inherently a smoothing statistic** - it represents the middle value, not the actual pattern
- For intermittent/sparse demand, the median will be close to zero or a low average

**Evidence:**
```python
# From model/time_transformer.py:227-241
class QuantileLoss(nn.Module):
    def forward(self, preds, target):
        # For Q50 (median), the loss encourages predictions near the median
        # This naturally smooths out spikes and zeros
```

**Impact:**
- Model learns to predict "typical" values rather than actual patterns
- Spikes and zeros are averaged out
- Forecast converges to a low, stable baseline

**Solution Options:**
1. Use a different loss function for sparse/intermittent demand (e.g., Zero-Inflated Negative Binomial)
2. Add a separate head for predicting probability of zero sales
3. Use a two-stage model: first predict if sale > 0, then predict the value
4. Weight the loss to penalize missing spikes more heavily

---

### 2. Transformer Architecture May Be Over-Averaging ⚠️ **SECONDARY ISSUE**

**Problem:**
- Multi-head attention mechanism aggregates information across the sequence
- Multi-scale convolutions (kernels 3, 5, 7) may be learning smoothed patterns
- The architecture may be learning to predict averages rather than capturing volatility

**Evidence:**
```python
# From model/time_transformer.py:40-61
class MultiScaleConv1D(nn.Module):
    # Convolutions with padding average out local patterns
    self.conv_3 = nn.Conv1d(in_channels, c1, kernel_size=3, padding=1)
    self.conv_5 = nn.Conv1d(in_channels, c2, kernel_size=5, padding=2)
    self.conv_7 = nn.Conv1d(in_channels, c3, kernel_size=7, padding=3)
```

**Impact:**
- Attention weights may be averaging out spikes
- Convolutions smooth local patterns
- Model learns smoothed representations

**Solution Options:**
1. Add skip connections that preserve raw input spikes
2. Use a separate "volatility" head that predicts variance
3. Add a "spike detection" mechanism in the architecture
4. Use a different architecture better suited for intermittent demand (e.g., N-BEATS, TCN)

---

### 3. Autoregressive Loop Amplifies Smoothing ⚠️ **TERTIARY ISSUE**

**Problem:**
- Each autoregressive step uses the previous prediction as input
- If the first prediction is smoothed, subsequent predictions become even smoother
- The model never sees the actual volatility pattern during forecasting

**Evidence:**
```python
# From predict.py:115-145
# Each iteration uses previous predictions to calculate lags
new_sale_log1p = pred_log1p_flat[j]  # Already smoothed
sales_history_log1p.append(new_sale_log1p)  # Smoothed value added to history
# Next prediction uses smoothed history → even smoother
```

**Impact:**
- Smoothing compounds over time
- Model loses ability to generate spikes
- Forecast becomes increasingly flat

**Solution Options:**
1. Add noise injection during autoregressive prediction (simulate volatility)
2. Use a probabilistic model that samples from a distribution (not just median)
3. Add a "volatility model" that predicts when spikes should occur
4. Use ensemble methods that combine multiple prediction strategies

---

### 4. Model May Not Be Learning Intermittent Demand Patterns ⚠️ **FUNDAMENTAL ISSUE**

**Problem:**
- The model is trained on all items, including those with regular demand
- For items with intermittent demand, the model may learn a low average rather than the pattern
- The loss function doesn't explicitly encourage learning of zero-inflation patterns

**Evidence:**
- Historical predictions show the model can capture trends but not spikes
- Forecast is very regular (weekly pattern) but no spikes
- Actual sales show clear intermittent demand (many zeros, occasional spikes)

**Solution Options:**
1. **Segment-based training:** Train separate models for different demand patterns
   - Dense-Smooth: Regular demand
   - Dense-Erratic: Regular but volatile
   - Intermittent-Smooth: Irregular but predictable
   - Intermittent-Erratic: Irregular and volatile
2. **Zero-inflated model:** Explicitly model probability of zero sales
3. **Demand pattern features:** Add features that indicate expected volatility
4. **Weighted loss:** Give higher weight to non-zero sales days

---

## Technical Fixes Status

### ✅ Fixed Issues:
1. ✅ SNAP feature extraction from calendar
2. ✅ Lag/rolling calculation in log1p space
3. ✅ Year normalization
4. ✅ Feature validation and debugging

### ❌ Remaining Issues (Architecture/Training):
1. ❌ Model architecture over-smoothing
2. ❌ Loss function not suited for intermittent demand
3. ❌ No explicit handling of zero-inflation
4. ❌ Autoregressive loop amplifying smoothing

---

## Recommended Solutions (Priority Order)

### Priority 1: Change Loss Function for Intermittent Demand

**Option A: Zero-Inflated Negative Binomial Loss**
```python
# Predicts: P(sale=0) and P(sale>0 | sale>0)
# Better handles sparse/intermittent demand
```

**Option B: Weighted Quantile Loss**
```python
# Give higher weight to non-zero sales
# Penalize missing spikes more heavily
weight = 1.0 + (target > 0).float() * spike_weight
loss = weight * quantile_loss
```

**Option C: Two-Stage Model**
```python
# Stage 1: Binary classifier (sale > 0?)
# Stage 2: Regression (if sale > 0, predict value)
```

---

### Priority 2: Add Volatility Modeling

**Option A: Separate Volatility Head**
```python
# Main head: Predicts Q50 (median)
# Volatility head: Predicts variance/uncertainty
# Use volatility to add noise during autoregressive prediction
```

**Option B: Probabilistic Sampling**
```python
# Instead of using Q50 directly, sample from Q10-Q90 distribution
# Adds variability to predictions
predicted_value = sample_from_quantiles(q10, q50, q90)
```

---

### Priority 3: Segment-Based Training

**Use the existing segmentation:**
- Train separate models for each segment type
- Intermittent-Erratic items get a model that handles spikes
- Dense-Smooth items get a model that handles regular patterns

**Implementation:**
```python
# Use item_segmentation.csv to filter training data
# Train 4 separate models (one per segment)
# During prediction, use the appropriate model
```

---

### Priority 4: Architecture Modifications

**Option A: Add Spike Detection**
```python
# Add a "spike indicator" feature based on recent volatility
# Model learns when spikes are likely
```

**Option B: Preserve Raw Input**
```python
# Add skip connections that preserve original input spikes
# Prevents over-smoothing in convolutions
```

---

## Immediate Next Steps

1. **Analyze training data distribution:**
   - What percentage of items have intermittent demand?
   - What's the zero-inflation rate?
   - What's the typical spike magnitude?

2. **Test with different loss functions:**
   - Try weighted quantile loss
   - Try zero-inflated loss
   - Compare results

3. **Experiment with probabilistic sampling:**
   - Instead of using Q50, sample from Q10-Q90
   - Add controlled noise to predictions
   - See if this improves volatility capture

4. **Consider segment-based models:**
   - Use existing segmentation to train separate models
   - Test if segment-specific models perform better

---

## Conclusion

The technical fixes were correct and necessary, but they address **prediction pipeline bugs**, not **model learning issues**. The model is fundamentally learning to predict smoothed averages rather than volatile patterns. This requires changes to:

1. **Loss function** (primary)
2. **Model architecture** (secondary)
3. **Training strategy** (tertiary)
4. **Prediction strategy** (autoregressive loop)

The model is working as designed, but the design is not suited for intermittent/sparse demand patterns. A different approach is needed for items with high volatility and zero-inflation.

---

## Related Documents

- `forecast_fixes_implementation_summary.md` - Technical fixes (completed)
- `forecast_flat_debugging_report.md` - Original debugging analysis
- `sku_segmentation_task.md` - Segmentation strategy
- `ai_project_template.md` - Project documentation

