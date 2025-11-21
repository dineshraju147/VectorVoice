# Tweedie Loss Training Results Analysis

**Date:** 2024  
**Status:** ⚠️ Issues Identified - Fix Required

---

## Training Results Summary

### Training Completed:
- ✅ Model trained successfully with Tweedie loss
- ✅ Early stopping triggered at epoch 52
- ✅ Best model saved at epoch 32 (Val Loss: -12.7502)

### Metrics:
- **Historical MAE**: 0.9417
- **Historical RMSE**: 1.1795
- **Historical MAPE**: 384.25% ⚠️ **VERY HIGH**
- **Historical BIAS**: 0.1919 (positive = over-predicting)

---

## Critical Issues Identified

### 1. ❌ **Negative Loss Values** (CRITICAL)

**Problem:**
- Training loss becomes negative starting around epoch 24
- Validation loss also goes negative (best model: -12.7502)
- This is mathematically incorrect for Tweedie deviance

**Root Cause:**
The current Tweedie loss formula:
```
L(y, μ) = -y * μ^(1-p) / (1-p) + μ^(2-p) / (2-p)
```

This is the **log-likelihood** (can be negative), not the **deviance** (should be non-negative).

**Impact:**
- Training instability
- Optimizer may try to maximize loss in some regions
- Model may not converge properly

**Fix Required:**
Use Tweedie **deviance** instead of log-likelihood:
```
D(y, μ) = 2 * [y * (y^(1-p) - μ^(1-p)) / (1-p) - (y^(2-p) - μ^(2-p)) / (2-p)]
```

This ensures loss is always ≥ 0.

---

### 2. ⚠️ **Very High MAPE (384%)**

**Problem:**
- MAPE of 384% indicates very poor predictions
- This is much higher than expected for retail sales

**Possible Causes:**
1. Model is over-predicting (positive bias: 0.1919)
2. Many zero sales days causing division issues in MAPE
3. Model not learning the pattern correctly

**Note:** MAPE can be misleading with zero-inflated data. Consider using:
- **SMAPE** (Symmetric MAPE)
- **Zero-adjusted MAPE**
- **MAE** (which is 0.94 - more reasonable)

---

### 3. ⚠️ **Increasing Metrics Over Time**

**Observation:**
- MAE increases: 0.94 → 1.11
- RMSE increases: 1.18 → 1.38
- MAPE increases: 149% → 460%
- Bias becomes more positive (over-predicting)

**This suggests:**
- Model is overfitting
- Or loss function is not guiding learning correctly
- Early stopping helped (stopped at epoch 52)

---

## Comparison with Expected Results

### What We Expected:
- ✅ Better zero prediction than MSE
- ✅ Better spike capture
- ✅ Less over-smoothing
- ✅ Lower MAPE than 384%

### What We Got:
- ⚠️ Very high MAPE (384%)
- ⚠️ Positive bias (over-predicting)
- ⚠️ Negative loss values (implementation issue)
- ❓ Need to check forecast plot to see if volatility is captured

---

## Recommended Fixes

### Priority 1: Fix Tweedie Loss Implementation

**Change from log-likelihood to deviance:**

```python
def forward(self, preds_log1p, target_log1p):
    # Convert to original space
    preds = torch.expm1(preds_log1p) + self.eps
    targets = torch.expm1(target_log1p) + self.eps
    
    preds = torch.clamp(preds, min=self.eps)
    targets = torch.clamp(targets, min=self.eps)
    
    p = self.power
    
    # Tweedie deviance (always non-negative)
    # D(y, μ) = 2 * [y * (y^(1-p) - μ^(1-p)) / (1-p) - (y^(2-p) - μ^(2-p)) / (2-p)]
    
    y_1_p = torch.pow(targets, 1 - p)
    y_2_p = torch.pow(targets, 2 - p)
    mu_1_p = torch.pow(preds, 1 - p)
    mu_2_p = torch.pow(preds, 2 - p)
    
    term1 = targets * (y_1_p - mu_1_p) / (1 - p)
    term2 = (y_2_p - mu_2_p) / (2 - p)
    
    deviance = 2 * (term1 - term2)
    
    # Ensure non-negative (should be by definition, but add clamp for safety)
    deviance = torch.clamp(deviance, min=0.0)
    
    return torch.mean(deviance)
```

### Priority 2: Re-train with Fixed Loss

After fixing the loss function:
1. Re-train the model
2. Monitor that loss stays positive
3. Check if metrics improve
4. Compare with MSE/Quantile baselines

### Priority 3: Evaluate Forecast Quality

Check the forecast plot (`enhanced_forecast_store0_item0_Tweedie_hist.png`):
- Does it show volatility?
- Does it predict zeros correctly?
- Is it less smooth than MSE?

---

## Next Steps

1. **Fix Tweedie loss implementation** (use deviance, not log-likelihood)
2. **Re-train model** with fixed loss
3. **Compare results** with MSE and Quantile baselines
4. **Evaluate forecast plots** visually
5. **Consider tuning power parameter** (try 1.3 or 1.7)

---

## Conclusion

The training completed, but there are **critical issues** with the Tweedie loss implementation:
- ❌ Negative loss values (should use deviance, not log-likelihood)
- ⚠️ Very high MAPE (may be due to zero-inflation, but still concerning)
- ⚠️ Model over-predicting (positive bias)

**Action Required:** Fix the loss function implementation before drawing conclusions about Tweedie loss performance.

