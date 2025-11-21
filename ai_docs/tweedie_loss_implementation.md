# Tweedie Loss Implementation Summary

**Date:** 2024  
**Status:** ✅ Complete  
**Feature:** Added Tweedie Loss as third loss function option

---

## Overview

Tweedie Loss has been successfully integrated into the M5 forecasting pipeline as a third loss function option, alongside Quantile Loss and MSE Loss. Tweedie Loss is specifically designed for **zero-inflated continuous data** like retail sales, making it ideal for handling intermittent demand patterns.

---

## What is Tweedie Loss?

Tweedie distribution is a **compound Poisson-Gamma distribution** that combines:
- **Poisson component**: Handles zero-inflation (many days with zero sales)
- **Gamma component**: Handles continuous positive values (non-zero sales)

### Key Benefits for Retail Sales:
1. ✅ **Handles zero-inflation**: Many retail items have frequent zero-sales days
2. ✅ **Handles spikes**: Captures occasional high-sales days
3. ✅ **Non-negative constraint**: Naturally ensures predictions are non-negative
4. ✅ **Better than MSE for sparse data**: MSE tends to over-smooth, Tweedie preserves volatility

### Mathematical Formula:
```
L(y, μ) = -y * μ^(1-p) / (1-p) + μ^(2-p) / (2-p)
```

Where:
- `y`: Actual sales (target)
- `μ`: Predicted sales
- `p`: Power parameter (1 < p < 2)
  - `p=1.5`: Optimal for compound Poisson-Gamma (recommended for retail)
  - `p→1`: Approaches Poisson (count data)
  - `p→2`: Approaches Gamma (continuous, no zeros)

---

## Implementation Details

### 1. **TweedieLoss Class** (`model/time_transformer.py`)

```python
class TweedieLoss(nn.Module):
    def __init__(self, power=1.5, eps=1e-8):
        # power: Tweedie power parameter (1 < p < 2)
        # eps: Numerical stability
        
    def forward(self, preds_log1p, target_log1p):
        # Converts log1p predictions to original space
        # Computes Tweedie loss in original space
```

**Key Features:**
- Works with log1p predictions (converts to original space for loss)
- Handles numerical stability with epsilon
- Ensures non-negative predictions

### 2. **Configuration** (`config/model_config_enhanced_m5.yaml`)

```yaml
# Loss Configuration
LOSS_TYPE: tweedie  # Options: "quantile", "mse", "tweedie"
TWEEDIE_POWER: 1.5  # Power parameter (1 < p < 2)
```

**Options:**
- `"quantile"`: Predicts 3 quantiles (0.1, 0.5, 0.9) - uncertainty estimation
- `"mse"`: Mean squared error - standard regression
- `"tweedie"`: Tweedie loss - zero-inflated continuous data

### 3. **Training** (`train.py`)

- Automatically detects `LOSS_TYPE` from config
- Falls back to `USE_QUANTILE_LOSS` for backward compatibility
- Selects appropriate loss function
- Saves `loss_type` in metadata for prediction

### 4. **Prediction** (`predict.py`)

- Automatically detects loss type from saved metadata
- Handles Tweedie predictions (single value, like MSE)
- Updates plot titles and filenames to show "Tweedie"
- All metrics and labels correctly reflect loss type

---

## Usage

### Step 1: Configure Loss Type

Edit `config/model_config_enhanced_m5.yaml`:

```yaml
LOSS_TYPE: tweedie
TWEEDIE_POWER: 1.5  # Recommended for retail sales
```

### Step 2: Train Model

```bash
python train.py --model_config config/model_config_enhanced_m5.yaml
```

**Expected Output:**
```
[INFO] Loss type: TWEEDIE
[INFO] Tweedie power parameter: 1.5
Model parameters: ...
[INFO] Starting training...
```

### Step 3: Generate Predictions

```bash
python predict.py --model_config config/model_config_enhanced_m5.yaml
```

**Expected Output:**
```
[INFO] Model loss type: TWEEDIE
[INFO] Calculating metrics for historical predictions (backtest)...
  Historical MAE (Tweedie): ...
  Historical RMSE (Tweedie): ...
```

**Plot Filename:**
- `enhanced_forecast_store0_item0_Tweedie_hist.png`

---

## Comparison of Loss Functions

| Loss Function | Best For | Output | Zero-Inflation | Volatility Capture |
|--------------|----------|--------|----------------|-------------------|
| **Quantile** | Uncertainty estimation | 3 quantiles (Q10, Q50, Q90) | ⚠️ Moderate | ⚠️ Moderate (smooths) |
| **MSE** | Regular demand | Single value | ❌ Poor | ❌ Poor (over-smooths) |
| **Tweedie** | Intermittent demand | Single value | ✅ Excellent | ✅ Good |

### When to Use Each:

1. **Quantile Loss**: When you need uncertainty estimates (confidence intervals)
2. **MSE Loss**: When demand is regular and continuous (few zeros)
3. **Tweedie Loss**: When demand is intermittent with many zeros (retail sales)

---

## Expected Improvements with Tweedie Loss

### For Intermittent Demand Items:

1. **Better Zero Prediction**: 
   - Tweedie loss explicitly models zero-inflation
   - Should predict zeros more accurately than MSE

2. **Better Spike Capture**:
   - Less smoothing than MSE
   - Should capture occasional high-sales days better

3. **Reduced Over-Smoothing**:
   - Tweedie loss doesn't penalize spikes as heavily as MSE
   - Forecasts should show more volatility (matching actual data)

### Potential Issues:

1. **May Still Smooth**: 
   - If the model architecture itself is over-smoothing, Tweedie loss alone won't fix it
   - May need architecture changes (see `forecast_smoothing_analysis.md`)

2. **Power Parameter Tuning**:
   - Default `p=1.5` works well for most retail data
   - Can experiment with `p=1.3` (more Poisson-like) or `p=1.7` (more Gamma-like)

---

## Testing Recommendations

### 1. Compare All Three Loss Functions:

Train three models with different loss functions on the same data:
```bash
# Quantile
LOSS_TYPE: quantile
python train.py

# MSE
LOSS_TYPE: mse
python train.py

# Tweedie
LOSS_TYPE: tweedie
python train.py
```

### 2. Evaluate Metrics:

Compare:
- **MAE**: Mean Absolute Error
- **RMSE**: Root Mean Squared Error
- **MAPE**: Mean Absolute Percentage Error
- **Zero Prediction Accuracy**: How well each predicts zero sales days

### 3. Visual Inspection:

Compare forecast plots:
- `enhanced_forecast_store0_item0_Q50_hist.png`
- `enhanced_forecast_store0_item0_MSE_hist.png`
- `enhanced_forecast_store0_item0_Tweedie_hist.png`

Look for:
- Better volatility capture (Tweedie should show more spikes)
- Better zero prediction (Tweedie should predict zeros more accurately)
- Less over-smoothing (Tweedie should be less flat than MSE)

---

## Technical Notes

### Log1p Space Handling:

The implementation converts predictions from log1p space to original space for loss calculation:
```python
preds = torch.expm1(preds_log1p)  # Convert to original space
targets = torch.expm1(target_log1p)  # Convert to original space
loss = tweedie_loss(preds, targets)  # Compute loss in original space
```

This ensures:
- Loss is computed in the correct space (original sales)
- Model still trains in log1p space (better numerical stability)
- Predictions are naturally non-negative

### Numerical Stability:

- Added epsilon (`eps=1e-8`) to avoid division by zero
- Clamps predictions to be non-negative
- Handles edge cases (very small predictions)

---

## Files Modified

1. ✅ `model/time_transformer.py` - Added `TweedieLoss` class
2. ✅ `config/model_config_enhanced_m5.yaml` - Added `LOSS_TYPE` and `TWEEDIE_POWER`
3. ✅ `train.py` - Added Tweedie loss selection and training logic
4. ✅ `predict.py` - Added Tweedie prediction handling and labels

---

## Backward Compatibility

✅ **Fully backward compatible:**
- Old models trained with `USE_QUANTILE_LOSS` still work
- Prediction script automatically detects loss type from metadata
- Falls back gracefully if `loss_type` not found

---

## Next Steps

1. **Train a model with Tweedie loss** and compare with MSE/Quantile
2. **Evaluate metrics** on validation set
3. **Visual inspection** of forecasts
4. **Tune power parameter** if needed (try 1.3, 1.5, 1.7)
5. **Compare with segment-based models** (different loss for different demand patterns)

---

## References

- Tweedie, M. C. K. (1984). "An index which distinguishes between some important exponential families". Statistics: Applications and New Directions.
- Yang, Y., et al. (2018). "Deep Learning for Tweedie Compound Poisson Models". NeurIPS.
- Retail Sales Forecasting: Tweedie loss is commonly used in retail for intermittent demand.

---

**Implementation Complete:** ✅  
**Ready for Testing:** ✅

