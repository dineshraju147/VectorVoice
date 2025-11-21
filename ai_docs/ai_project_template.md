# AI Project Template — Master Reference
## M5 Forecasting Dataset - Transformer-Based Time Series Forecasting

## Project Metadata
- **Project Name:** M5 Forecasting Dataset - Transformer Model
- **Short Description:** Time series forecasting system using transformer architecture to predict retail sales for the M5 competition dataset with quantile regression and hierarchical embeddings
- **Owner / Sponsor:** Data Science Team
- **Primary Contact(s):** Project Lead / Data Scientist
- **Start Date:** 2024
- **Target / Milestone Dates:** 
  - Phase 1: Data preprocessing & segmentation (Complete)
  - Phase 2: Model development & training (In Progress)
  - Phase 3: Prediction & evaluation (In Progress)
- **Status:** Active Development
- **Repository / Docs Links:** 
  - Main repo: `/Users/dineshraju/dinesh_env/git_repos/m5_forecast_dataset`
  - Documentation: `ai_docs/`

---

## 1. Purpose & Scope

### Purpose
Build a transformer-based time series forecasting model to predict daily retail sales for the M5 competition dataset, with support for quantile regression, hierarchical embeddings, and segment-based filtering to improve forecast accuracy for different demand patterns.

### Scope (In-scope)
- ✅ Daily-level sales forecasting (30-day horizon)
- ✅ Transformer architecture with multi-scale convolutions
- ✅ Quantile regression (Q10, Q50, Q90) for uncertainty estimation
- ✅ Hierarchical embeddings (item, store, department, category)
- ✅ Segment-based data filtering (Dense-Smooth, Dense-Erratic)
- ✅ Group-wise normalization per time series
- ✅ Cyclical encoding for temporal features
- ✅ Autoregressive multi-month forecasting
- ✅ Visualization with confidence intervals

### Out of scope
- Real-time inference API (batch prediction only)
- Multi-level hierarchical forecasting (store → state → total)
- External data integration (weather, promotions, etc.)
- Model serving infrastructure
- A/B testing framework

### Success Criteria
- **Model Performance:**
  - Validation MAE < baseline (naive forecast)
  - Validation RMSE competitive with M5 benchmarks
  - Quantile calibration: Q10-Q90 coverage ~80%
  
- **Code Quality:**
  - Configurable preprocessing pipeline
  - Reproducible training (seed control)
  - Comprehensive documentation
  
- **Usability:**
  - Easy configuration via YAML files
  - Clear visualization outputs
  - Backward compatible normalization

---

## 2. Stakeholders & Roles

- **Data Scientist:** Model development, feature engineering, training
- **ML Engineer:** Pipeline optimization, code quality
- **Project Lead:** Requirements, prioritization

---

## 3. High-Level Roadmap & Milestones

### Phase 1: Data Analysis & Segmentation ✅
- **Task:** `sku_segmentation_task.md`
- **Deliverables:**
  - SKU segmentation analysis (sparsity, CV²)
  - Segment classification (4 categories)
  - Segmentation CSV output
- **Status:** Complete

### Phase 2: Segment-Filtered Preprocessing ✅
- **Task:** `segment_filtered_preprocessing_task.md`
- **Deliverables:**
  - Preprocessor with segment filtering
  - Configurable target segments
- **Status:** Complete

### Phase 3: Preprocessor Enhancement ✅
- **Task:** `preprocessor_enhancement_task.md`
- **Deliverables:**
  - Group-wise normalization (per time series)
  - Cyclical date encoding
  - Config-driven segmentation
- **Status:** Complete

### Phase 4: Model Training & Evaluation 🚧
- **Deliverables:**
  - Trained transformer model
  - Validation metrics
  - Model checkpoints
- **Status:** In Progress

### Phase 5: Prediction & Visualization 🚧
- **Deliverables:**
  - Multi-month forecasts
  - Confidence interval plots
  - Performance metrics
- **Status:** In Progress

---

## 4. Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    M5 Forecasting Pipeline                    │
└─────────────────────────────────────────────────────────────┘

1. Data Loading
   ├── sales_train_validation.csv (1913 days)
   ├── calendar.csv (events, holidays)
   └── sell_prices.csv (price history)

2. Segmentation Analysis (Optional)
   ├── Calculate sparsity & CV² per SKU
   ├── Classify into 4 segments
   └── Filter by target segments (config)

3. Preprocessing
   ├── Melt wide format → long format
   ├── Merge calendar & prices
   ├── Feature engineering:
   │   ├── Lags: [1, 2, 3, 7, 28]
   │   ├── Rolling windows: [7, 28]
   │   ├── Cyclical encoding: day_of_week, month
   │   └── Categorical encoding
   ├── Group-wise normalization (per 'id')
   └── Log1p transform (sales)

4. Sequence Generation
   ├── Sliding windows (28 days history → 30 days forecast)
   ├── Sequential features (19 features)
   └── Static features (5 features)

5. Model Training
   ├── Transformer encoder (10 layers, 8 heads)
   ├── Quantile loss (Q10, Q50, Q90)
   ├── Early stopping
   └── OneCycleLR scheduler

6. Prediction
   ├── Autoregressive forecasting
   ├── Multi-month horizon
   └── Confidence intervals

7. Visualization
   ├── Historical predictions + bands
   ├── Future forecast + intervals
   └── Actual vs predicted comparison
```

---

## 5. Tech Stack & Versions

### Core Dependencies
- **Python:** >=3.10.13
- **PyTorch:** >=2.0.0 (with MPS/CUDA support)
- **pandas:** >=2.0.0
- **numpy:** >=1.24.0
- **scikit-learn:** >=1.3.0
- **matplotlib:** >=3.7.0
- **seaborn:** >=0.12.0
- **tqdm:** >=4.65.0
- **pyyaml:** >=6.0

### Development Tools
- **Package Manager:** uv (via pyproject.toml)
- **Version Control:** Git
- **Documentation:** Markdown

---

## 6. Data & Schema

### Input Data Files
- **sales_train_validation.csv:** 
  - Format: Wide (one row per item-store, columns d_1 to d_1913)
  - Columns: id, item_id, dept_id, cat_id, store_id, state_id, d_1...d_1913
  - Size: ~30,000+ time series × 1913 days
  
- **calendar.csv:**
  - Columns: date, d, weekday, wday, month, year, event_name_1, event_type_1, event_name_2, event_type_2, snap_CA, snap_TX, snap_WI
  
- **sell_prices.csv:**
  - Columns: store_id, item_id, wm_yr_wk, sell_price

### Processed Data Schema
- **id:** Unique time series identifier (item-store combination)
- **date:** Daily timestamp
- **sales:** Target variable (log1p transformed)
- **Sequential Features (19):**
  - sales, sell_price
  - event_name_1_encoded, event_type_1_encoded, event_name_2_encoded, event_type_2_encoded
  - day_of_week_sin, day_of_week_cos, month_sin, month_cos, year
  - snap
  - lag_1, lag_2, lag_3, lag_7, lag_28
  - rolling_7, rolling_28
  
- **Static Features (5):**
  - item_id_encoded, dept_id_encoded, cat_id_encoded, store_id_encoded, state_id_encoded

### Segmentation Schema
- **item_segmentation.csv:**
  - Columns: id, item_id, dept_id, cat_id, store_id, state_id, sparsity, cv_squared, segment
  - Segments: Dense-Smooth, Dense-Erratic, Intermittent-Smooth, Intermittent-Erratic

---

## 7. Feature Engineering

### Temporal Features
- **Cyclical Encoding:**
  - `day_of_week` → `day_of_week_sin`, `day_of_week_cos` (7-day cycle)
  - `month` → `month_sin`, `month_cos` (12-month cycle)
  - **Rationale:** Preserves temporal proximity (e.g., Saturday adjacent to Sunday)

- **Year:** Normalized integer (kept as sequential feature)

### Lag Features
- **Short-term:** lag_1, lag_2, lag_3 (captures immediate patterns)
- **Medium-term:** lag_7 (weekly patterns), lag_28 (monthly patterns)

### Rolling Window Features
- **rolling_7:** 7-day moving average (weekly trend)
- **rolling_28:** 28-day moving average (monthly trend)
- **Note:** Uses `shift(1)` to prevent data leakage

### Price Features
- **sell_price:** Group-wise normalized (per time series)
- **Rationale:** Preserves relative price changes within each item

### Categorical Features
- **Encoded:** item_id, dept_id, cat_id, store_id, state_id, events
- **Method:** LabelEncoder from sklearn

### Target Transformation
- **log1p(sales):** Handles skewed distributions, ensures non-negative
- **Inverse:** expm1() for predictions

---

## 8. Model Design & Training

### Model Architecture
- **Type:** Transformer Encoder (EnhancedForecastingModel)
- **Components:**
  - Multi-scale 1D convolutions (kernels: 3, 5, 7)
  - Hierarchical embeddings (item, store, dept, cat)
  - Positional encoding (sinusoidal + learnable)
  - Transformer encoder (10 layers, 8 heads, 1024 FFN)
  - Deep MLP head with batch normalization

### Training Configuration
- **Forecast Horizon:** 30 days
- **History Window:** 28 days (FEATURE_LAG)
- **Batch Size:** 128
- **Learning Rate:** 0.0005 (with OneCycleLR)
- **Epochs:** 1000 (with early stopping, patience=20)
- **Validation Split:** Last 180 days per series

### Loss Function
- **Quantile Loss:** Predicts Q10, Q50, Q90
- **Quantiles:** [0.1, 0.5, 0.9]
- **Rationale:** Better handles intermittent demand, provides uncertainty estimates

### Optimization
- **Optimizer:** AdamW (weight_decay=1e-4)
- **Scheduler:** OneCycleLR (10% warmup, cosine annealing)
- **Gradient Clipping:** max_norm=1.0
- **Early Stopping:** Patience=20, min_delta=0.001

### Normalization Strategy
- **Method:** Group-wise normalization (per time series 'id')
- **Rationale:** Preserves relative patterns within each series
- **Metadata Format:** DataFrame (id, {feature}_mean, {feature}_std)

---

## 9. Model Governance & Risk Management

### Model Card
- **Model Name:** EnhancedForecastingModel
- **Version:** 0.1.0
- **Training Data:** M5 sales_train_validation.csv (filtered by segments)
- **Validation Strategy:** Temporal split (last 180 days)
- **Performance Metrics:** MAE, RMSE, MAPE, Bias

### Risk Considerations
- **Data Quality:** Missing prices handled via forward fill + mean fill
- **Overfitting:** Early stopping, dropout (0.1), weight decay
- **Normalization:** Group-wise prevents scale issues across items
- **Temporal Leakage:** Lags/rollings use shift(1)

### Approval Process
- Code review for preprocessing changes
- Validation metrics review before deployment
- Visualization review for forecast quality

---

## 10. APIs & Integration Contracts

### Command-Line Interface

**Training:**
```bash
python train.py \
  --config config/config_m5.yaml \
  --model_config config/model_config_enhanced_m5.yaml
```

**Prediction:**
```bash
python predict.py \
  --model_config config/model_config_enhanced_m5.yaml \
  --store_id_encoded <id> \
  --item_id_encoded <id> \
  --forecast_months 12
```

### Configuration Schema
- **config_m5.yaml:** Dataset paths, segmentation, sampling
- **model_config_enhanced_m5.yaml:** Model architecture, training params, features

---

## 11. Frontend / UX Requirements

### Visualization Outputs
- **Plot Format:** PNG (150 DPI)
- **Components:**
  - Historical actual sales (blue line)
  - Historical predictions Q50 (red dashed) + Q10-Q90 bands
  - Future forecast Q50 (green dashed) + Q10-Q90 bands
  - Actual future sales (purple line, if available)
  - Forecast start line (gray vertical)

### Output Location
- **Predictions:** `predictions_m5_enhanced/`
- **Model Checkpoints:** `model_paths/`
- **Processed Data:** `data/m5_daily_processed.pkl`

---

## 12. Testing Strategy

### Unit Tests (Recommended)
- [ ] Normalization function (group-wise stats calculation)
- [ ] Cyclical encoding (sin/cos values)
- [ ] Sequence generation (shapes, no leakage)
- [ ] Denormalization (inverse transform)

### Integration Tests (Recommended)
- [ ] Full preprocessing pipeline
- [ ] Training end-to-end
- [ ] Prediction with saved model
- [ ] Visualization generation

### Model Validation
- **Backtesting:** Historical predictions vs actuals
- **Metrics:** MAE, RMSE, MAPE, Bias
- **Quantile Calibration:** Q10-Q90 coverage

---

## 13. CI/CD & Release Plan

### Version Control
- **Branching:** Main branch for stable code
- **Commits:** Feature-based commits with clear messages

### Release Process
- Update version in `pyproject.toml`
- Tag releases with semantic versioning
- Document changes in task templates

---

## 14. Deployment & Infrastructure

### Current Setup
- **Local Development:** Python environment with uv
- **Compute:** CPU/MPS/CUDA (auto-detected)
- **Storage:** Local filesystem

### Future Considerations
- Model serving API (Flask/FastAPI)
- Batch prediction service
- Model versioning system

---

## 15. Observability & Monitoring

### Training Metrics
- **Logged:** Train loss, Val loss, Val MAE, Val RMSE, Val MAPE, Bias, LR
- **Checkpointing:** Best model saved (lowest val loss)
- **Early Stopping:** Prevents overfitting

### Prediction Metrics
- **Historical Backtest:** MAE, RMSE, MAPE, Bias (Q50)
- **Future Comparison:** MAE Q50, MAE Q90 (if actuals available)

---

## 16. Security & Access Control

### Current Setup
- **Local Development:** File-based access
- **No Authentication:** CLI-based execution

### Future Considerations
- API authentication (if serving)
- Data access controls
- Model access controls

---

## 17. Documentation & Knowledge Transfer

### Documentation Structure
- **Project Template:** `ai_docs/ai_project_template.md` (this file)
- **Task Templates:** `ai_docs/*_task.md` (implementation details)
- **Analysis Summaries:** `ai_docs/*_summary.md` (technical decisions)

### Key Documents
1. **`sku_segmentation_task.md`:** SKU segmentation analysis
2. **`segment_filtered_preprocessing_task.md`:** Segment filtering implementation
3. **`preprocessor_enhancement_task.md`:** Group-wise normalization & cyclical encoding
4. **`preprocessor_analysis_summary.md`:** Preprocessor compatibility analysis
5. **`preprocessor_enhancement_summary.md`:** Enhancement implementation summary

### Onboarding Checklist
- [ ] Clone repository
- [ ] Install dependencies (`uv sync`)
- [ ] Download M5 dataset files
- [ ] Run segmentation analysis
- [ ] Run preprocessing
- [ ] Train model
- [ ] Generate predictions

---

## 18. Cost Management

### Current Costs
- **Compute:** Local development (no cloud costs)
- **Storage:** Local filesystem

### Resource Usage
- **Memory:** ~8-16GB for full dataset processing
- **Disk:** ~500MB for processed data + models
- **Training Time:** ~hours (depends on sample size, epochs)

---

## 19. Change Log & Versioning

### Version History

**v0.1.0 (Current)**
- ✅ Initial transformer model implementation
- ✅ SKU segmentation analysis
- ✅ Segment-filtered preprocessing
- ✅ Group-wise normalization
- ✅ Cyclical date encoding
- ✅ Quantile regression
- ✅ Multi-month forecasting

### Task Template References (Why Changes Were Made)

#### 1. SKU Segmentation (`sku_segmentation_task.md`)
- **Purpose:** Classify items into demand pattern segments
- **Impact:** Enables segment-based filtering for better model training
- **Files Changed:** `pre_processing/sku_segmentation.py`, `eda_output/`

#### 2. Segment-Filtered Preprocessing (`segment_filtered_preprocessing_task.md`)
- **Purpose:** Filter preprocessing to specific segments (Dense-Smooth, Dense-Erratic)
- **Impact:** Reduces dataset size, improves training quality for dense patterns
- **Files Changed:** `pre_processing/preprocessor.py`

#### 3. Preprocessor Enhancement (`preprocessor_enhancement_task.md`)
- **Purpose:** 
  - Group-wise normalization (preserves per-series patterns)
  - Cyclical date encoding (better temporal understanding)
  - Config-driven segmentation (maintainability)
- **Impact:** 
  - Better model performance (series-specific patterns)
  - Improved temporal feature learning
  - Easier configuration management
- **Files Changed:**
  - `pre_processing/preprocessor.py` (normalization, cyclical encoding)
  - `config/config_m5.yaml` (segmentation config)
  - `config/model_config_enhanced_m5.yaml` (feature list, dimensions)
  - `train.py` (DataFrame normalization handling)
  - `predict.py` (DataFrame normalization, cyclical encoding)

---

## 20. Project Templates & Task Patterns

### Task Template Structure
All task templates follow this structure:
1. Task Overview (Title, Goal)
2. Project Analysis & Current State
3. Context & Problem Definition
4. Development Mode Context
5. Technical Requirements
6. Data & Database Changes
7. API & Backend Changes
8. Implementation Plan
9. File Structure & Organization
10. Technical Details
11. Validation & Testing Plan

### Available Task Templates
- **`ai_task_template_skeleton.md`:** Base template for new tasks
- **`sku_segmentation_task.md`:** SKU segmentation analysis
- **`segment_filtered_preprocessing_task.md`:** Segment filtering
- **`preprocessor_enhancement_task.md`:** Normalization & encoding enhancements

### Usage
When implementing new features:
1. Create task template using skeleton
2. Fill out all sections
3. Reference in this project template
4. Update change log

---

## 21. Onboarding Checklist

### Environment Setup
- [ ] Python 3.10.13+ installed
- [ ] uv package manager installed
- [ ] Repository cloned
- [ ] Dependencies installed (`uv sync`)
- [ ] M5 dataset files downloaded to `data/`
- [ ] Config files reviewed

### First Run
- [ ] Run segmentation: `python pre_processing/sku_segmentation.py`
- [ ] Run preprocessing: Check `config/config_m5.yaml`, then run training
- [ ] Train model: `python train.py --config config/config_m5.yaml --model_config config/model_config_enhanced_m5.yaml`
- [ ] Generate predictions: `python predict.py --model_config config/model_config_enhanced_m5.yaml`

### Understanding the Codebase
- [ ] Read `pre_processing/preprocessor.py` (data pipeline)
- [ ] Read `model/time_transformer.py` (model architecture)
- [ ] Read `train.py` (training loop)
- [ ] Read `predict.py` (prediction & visualization)
- [ ] Review task templates in `ai_docs/`

---

## 22. Templates & Snippets

### Configuration Example
```yaml
# config_m5.yaml
dataset:
  sales_path: 'data/sales_train_validation.csv'
  prices_path: 'data/sell_prices.csv'
  calendar_path: 'data/calendar.csv'
  segmentation_path: 'data/item_segmentation.csv'
  target_segments:
    - 'Dense-Smooth'
    - 'Dense-Erratic'
  sample_items: 500
```

### Training Command
```bash
python train.py \
  --config config/config_m5.yaml \
  --model_config config/model_config_enhanced_m5.yaml
```

### Prediction Command
```bash
python predict.py \
  --model_config config/model_config_enhanced_m5.yaml \
  --store_id_encoded 0 \
  --item_id_encoded 0 \
  --forecast_months 12
```

---

## 23. Glossary & Acronyms

### Terms
- **SKU:** Stock Keeping Unit (item-store combination)
- **Sparsity:** Fraction of zero-sales days in a time series
- **CV²:** Coefficient of Variation squared (variance/mean²)
- **Dense:** Low sparsity (< 0.30) - regular demand
- **Intermittent:** High sparsity (>= 0.30) - irregular demand
- **Smooth:** Low CV² (< 0.5) - stable demand
- **Erratic:** High CV² (>= 0.5) - volatile demand
- **FEATURE_LAG:** Number of historical days used as input (28)
- **FORECAST_STEPS:** Number of days predicted ahead (30)
- **Q10/Q50/Q90:** 10th/50th/90th percentile quantiles
- **log1p:** log(1 + x) transformation
- **expm1:** exp(x) - 1 (inverse of log1p)

### Segments
- **Dense-Smooth:** Regular, stable demand (sparsity < 0.30, CV² < 0.5)
- **Dense-Erratic:** Regular, volatile demand (sparsity < 0.30, CV² >= 0.5)
- **Intermittent-Smooth:** Irregular, stable demand (sparsity >= 0.30, CV² < 0.5)
- **Intermittent-Erratic:** Irregular, volatile demand (sparsity >= 0.30, CV² >= 0.5)

---

## 24. Appendix

### References
- **M5 Competition:** https://www.kaggle.com/c/m5-forecasting-accuracy
- **Transformer Architecture:** "Attention Is All You Need" (Vaswani et al., 2017)
- **Quantile Regression:** Koenker & Bassett (1978)

### Related Documents
- `ai_docs/preprocessor_analysis_summary.md`: Preprocessor compatibility analysis
- `ai_docs/preprocessor_enhancement_summary.md`: Enhancement implementation details
- `config/config_m5.yaml`: Dataset configuration
- `config/model_config_enhanced_m5.yaml`: Model configuration

### File Structure
```
m5_forecast_dataset/
├── ai_docs/                    # Documentation & task templates
│   ├── ai_project_template.md  # This file
│   ├── ai_task_template_skeleton.md
│   ├── sku_segmentation_task.md
│   ├── segment_filtered_preprocessing_task.md
│   ├── preprocessor_enhancement_task.md
│   └── preprocessor_enhancement_summary.md
├── config/                     # Configuration files
│   ├── config_m5.yaml
│   └── model_config_enhanced_m5.yaml
├── data/                       # Input data & processed outputs
│   ├── calendar.csv
│   ├── sales_train_validation.csv
│   ├── sell_prices.csv
│   ├── item_segmentation.csv
│   └── m5_daily_processed.pkl
├── eda_output/                 # EDA visualizations
├── model/                      # Model architecture
│   └── time_transformer.py
├── pre_processing/             # Data preprocessing
│   ├── preprocessor.py
│   ├── sku_segmentation.py
│   └── segment_eda.py
├── model_paths/                # Saved models
├── predictions_m5_enhanced/    # Prediction outputs
├── train.py                    # Training script
├── predict.py                  # Prediction script
├── main.py                     # Entry point
└── pyproject.toml              # Dependencies
```

---

## Quick Fill Checklist
- [x] Metadata  
- [x] Data inventory  
- [x] Model card  
- [x] E2E pipelines  
- [x] Monitoring  
- [ ] Security review (N/A for local dev)
- [x] Acceptance criteria  
- [x] Task template references
- [x] Change log with task references

---

**Last Updated:** 2024
**Version:** 0.1.0
**Status:** Active Development
