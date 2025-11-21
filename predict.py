# predict.py
"""
Enhanced prediction script with:
- Correct multi-month forecasting via autoregressive iteration
- Actual future data comparison
- Confidence intervals from quantile predictions
- Plotting Q50 (median) as the main forecast
- REUSABLE CORE for MCP Server
"""

import os
import yaml
import pickle
import argparse
import numpy as np
import pandas as pd
import torch
import matplotlib
# Use Agg backend to prevent display errors on servers
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
from datetime import timedelta
from typing import List, Tuple, Dict, Any, Union

# Import project modules
from pre_processing.preprocessor import apply_cyclical_encoding
from model.time_transformer import EnhancedForecastingModel, compute_metrics
from pre_processing.preprocessor import create_sequences_daily, normalize_data


# --- Utility Functions (Preserved from original) ---

def get_norm_stats(norm_meta: Union[pd.DataFrame, Dict], series_id: str, col_name: str) -> Tuple[float, float]:
    """Gets normalization statistics for a specific series and column."""
    if isinstance(norm_meta, pd.DataFrame):
        row = norm_meta[norm_meta['id'] == series_id]
        if len(row) == 0:
            # Try robust lookup for validation/evaluation mismatch
            if '_validation' in series_id:
                alt_id = series_id.replace('_validation', '_evaluation')
                row = norm_meta[norm_meta['id'] == alt_id]
            elif '_evaluation' in series_id:
                alt_id = series_id.replace('_evaluation', '_validation')
                row = norm_meta[norm_meta['id'] == alt_id]

        if len(row) == 0:
            return 0.0, 1.0
            
        mean = row[f'{col_name}_mean'].iloc[0]
        std = row[f'{col_name}_std'].iloc[0]
        return float(mean), float(std)
    else:
        return norm_meta[col_name]['mean'], norm_meta[col_name]['std']


def denorm(x, mean, std):
    """Denormalizes data."""
    return x * (std + 1e-8) + mean


def autoregressive_forecast(
        model,
        initial_seq: torch.Tensor,
        initial_static: torch.Tensor,
        future_template_tensor: torch.Tensor,
        seq_cols: List[str],
        norm_meta: Union[pd.DataFrame, Dict[str, Any]],
        series_id: str,
        forecast_months: int,
        forecast_steps: int,
        feature_lag: int,
        device,
        quantile_mode=False
) -> List[np.ndarray]:
    """
    Generates multi-month forecast using autoregressive iteration.
    """
    model.eval()
    all_forecasts = [] 

    sales_idx = seq_cols.index('sales')
    derived_indices = {
        col: seq_cols.index(col)
        for col in seq_cols
        if 'lag_' in col or 'rolling_' in col
    }
    
    sales_mean, sales_std = get_norm_stats(norm_meta, series_id, 'sales')
    
    # Check for bad stats (debug)
    if sales_mean == 0.0 and sales_std == 1.0:
        print(f"⚠️ [Predict Core] Using default stats for {series_id}. This might cause issues.")

    initial_sales_norm = initial_seq[0, :, sales_idx].cpu().numpy()
    sales_history_log1p = denorm(initial_sales_norm, sales_mean, sales_std).tolist()
    
    current_seq = initial_seq.clone()
    total_iterations = (forecast_months * 30) // forecast_steps

    with torch.no_grad():
        for i in range(total_iterations):
            # Predict next window
            output = model(current_seq, initial_static)

            if quantile_mode:
                pred_norm_for_lags = output[:, :, 1]  # Use Q50
                all_forecasts.append(output.cpu().numpy())
            else:
                pred_norm_for_lags = output
                all_forecasts.append(output.unsqueeze(-1).cpu().numpy())

            # Denormalize to log1p space
            pred_log1p_flat = denorm(
                pred_norm_for_lags.cpu().numpy().flatten(),
                sales_mean,
                sales_std
            )

            new_seq_segment = torch.zeros(1, forecast_steps, current_seq.size(2)).to(device)

            # Build sequence day-by-day
            for j in range(forecast_steps):
                day_to_fill_idx = i * forecast_steps + j
                new_sale_log1p = pred_log1p_flat[j]
                sales_history_log1p.append(new_sale_log1p)
                hist_len = len(sales_history_log1p)

                new_day_slice = future_template_tensor[0, day_to_fill_idx, :].clone()
                val = pred_norm_for_lags[0, j].item() if isinstance(pred_norm_for_lags, torch.Tensor) else pred_norm_for_lags[0, j]
                new_day_slice[sales_idx] = val

                # Recalculate lags
                for col_name, col_idx in derived_indices.items():
                    col_mean, col_std = get_norm_stats(norm_meta, series_id, col_name)
                    value_log1p = 0.0
                    if 'lag_' in col_name:
                        lag_num = int(col_name.split('_')[-1])
                        if hist_len >= lag_num:
                            value_log1p = sales_history_log1p[hist_len - lag_num]
                        else:
                            value_log1p = sales_history_log1p[0]
                    elif 'rolling_' in col_name:
                        window = int(col_name.split('_')[-1])
                        if hist_len > window:
                            value_log1p = np.mean(sales_history_log1p[hist_len - window - 1: hist_len - 1])
                        elif hist_len > 1:
                            value_log1p = np.mean(sales_history_log1p[0: hist_len - 1])
                        else:
                            value_log1p = sales_history_log1p[0]

                    value_norm = (value_log1p - col_mean) / (col_std + 1e-8)
                    new_day_slice[col_idx] = float(value_norm)
                new_seq_segment[0, j, :] = new_day_slice

            # Update sequence
            full_seq = torch.cat([current_seq, new_seq_segment], dim=1)
            current_seq = full_seq[:, -feature_lag:, :]

    return all_forecasts


def plot_enhanced_forecast(
        historical_sales, historical_dates, historical_preds_all_q,
        future_forecast, future_dates, actual_future=None, actual_future_dates=None,
        quantile_bounds=None, store_id=None, item_id=None, save_path=None,
        loss_type="mse", return_base64=False
):
    """
    Creates enhanced visualization. Can return base64 string for MCP server.
    OPTIMIZED: Default size reduced to (15, 7) and DPI 100 to prevent 1MB+ payloads.
    """
    # Reduced from (24, 10) to (15, 7) for manageable file size
    fig = plt.figure(figsize=(15, 7))

    # 1. Historical Actuals
    plt.plot(historical_dates, historical_sales, label='Historical Actual Sales', color='blue', linewidth=1.5, alpha=0.8)

    # 2. Historical Predictions
    sample_rate = max(1, len(historical_preds_all_q) // 50)
    has_hist_quantiles = historical_preds_all_q.ndim == 3 and historical_preds_all_q.shape[2] == 3

    for i in range(0, len(historical_preds_all_q), sample_rate):
        start_idx = i + 28  # FEATURE_LAG
        
        if has_hist_quantiles:
            hist_q10 = historical_preds_all_q[i, :, 0]
            hist_q50 = historical_preds_all_q[i, :, 1]
            hist_q90 = historical_preds_all_q[i, :, 2]
            end_idx = start_idx + len(hist_q50)
        else:
            hist_q50 = historical_preds_all_q[i, :] if historical_preds_all_q.ndim == 2 else historical_preds_all_q[i]
            end_idx = start_idx + len(hist_q50) if hasattr(hist_q50, '__len__') else start_idx + 1

        if end_idx <= len(historical_dates):
            dates_to_plot = historical_dates[start_idx:end_idx]
            plt.plot(dates_to_plot, hist_q50, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
            if has_hist_quantiles:
                plt.fill_between(dates_to_plot, hist_q10, hist_q90, color='red', alpha=0.3)

    plt.plot([], [], color='red', linestyle='--', label='Historical Predictions (Q50)', linewidth=1.5)
    if has_hist_quantiles:
        plt.fill_between([], [], [], color='red', alpha=0.1, label='Historical 90% C.I.')

    # 3. Future Forecast
    forecast_label = f'{len(future_dates)}-Day Forecast (Q50)'
    plt.plot(future_dates, future_forecast, label=forecast_label, color='green', linestyle='--', linewidth=2, marker='o', markersize=3)

    if quantile_bounds is not None:
        lower, upper = quantile_bounds
        plt.fill_between(future_dates, lower, upper, color='green', alpha=0.2, label='90% Confidence Interval')

    # 4. Actual Future
    if actual_future is not None and actual_future_dates is not None:
        plt.plot(actual_future_dates, actual_future, label='Actual Future Sales', color='purple', linewidth=1.5, alpha=0.8)

    last_history_date = historical_dates[-1]
    plt.axvline(last_history_date, color='gray', linestyle=':', linewidth=2, label='Forecast Start')

    title = f"M5 Multi-Month Forecast ({'Q50' if loss_type=='quantile' else 'MSE'})"
    if store_id is not None: title += f" (Store: {store_id}, Item: {item_id})"
    
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Sales', fontsize=12)
    plt.legend(loc='upper left', fontsize=10)
    plt.grid(True, linestyle=':', alpha=0.5)
    plt.tight_layout()

    # --- RETURN LOGIC ---
    if return_base64:
        buffer = io.BytesIO()
        # Reduced DPI from 150 to 100
        plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
        buffer.seek(0)
        image_base64 = base64.b64encode(buffer.read()).decode('utf-8')
        plt.close(fig)
        return image_base64
    elif save_path:
        plt.savefig(save_path, dpi=100)
        print(f"\n✓ Plot saved to {save_path}")
        plt.close(fig)
        return None
    else:
        plt.show()
        plt.close(fig)
        return None


# --- REUSABLE CORE FUNCTION FOR SERVER ---
def generate_forecast_core(
    model: EnhancedForecastingModel,
    df: pd.DataFrame,
    meta: Dict[str, Any],
    store_id: int,
    item_id: int,
    forecast_months: int = 12
) -> Dict[str, Any]:
    """
    Reusable core logic for forecasting. 
    Can be called by predict.py (cli) or tools.py (server).
    """
    device = torch.device("cpu")
    
    # 1. Filter Data
    one_series_df = df[
        (df['store_id_encoded'] == store_id) &
        (df['item_id_encoded'] == item_id)
    ].copy()

    if one_series_df.empty:
        return {"status": "NO_DATA", "error": f"No data for Store {store_id}, Item {item_id}"}
        
    series_id = one_series_df['id'].iloc[0]
    
    # 2. Extract Configs
    norm_meta = meta['normalization']
    model_config_data = meta.get('model_config', {}) # Should be passed or in meta
    
    # Fallback if specific config keys missing (Robustness)
    seq_cols = model_config_data.get('SEQUENTIAL_FEATURES', [
        'sales', 'sell_price', 'event_name_1_encoded', 'event_type_1_encoded',
        'event_name_2_encoded', 'event_type_2_encoded', 'day_of_week_sin',
        'day_of_week_cos', 'month_sin', 'month_cos', 'year', 'snap',
        'lag_1', 'lag_2', 'lag_3', 'lag_7', 'lag_28', 'rolling_7', 'rolling_28'
    ])
    static_cols = model_config_data.get('STATIC_FEATURES', ['item_id_encoded', 'dept_id_encoded', 'cat_id_encoded', 'store_id_encoded', 'state_id_encoded'])
    target_col = 'sales'
    feature_lag = 28
    forecast_steps = 30
    
    loss_type = meta.get('loss_type', 'mse')
    use_quantile = (loss_type == 'quantile')

    # 3. Data Splits (Test/Future)
    test_months = 3
    test_days = test_months * 30
    
    if len(one_series_df) > test_days:
        history_df = one_series_df.iloc[:-test_days].copy()
        actual_future_df = one_series_df.iloc[-test_days:].copy()
    else:
        history_df = one_series_df.copy()
        actual_future_df = None
        
    total_forecast_days = forecast_months * 30
    last_history_date = history_df['date'].max()
    last_known_price = history_df.iloc[-1]['sell_price']

    # 4. Prepare Future Template (Calendar/Price)
    try:
        # Try finding calendar relative to current execution
        calendar_path = "data/calendar.csv"
        if not os.path.exists(calendar_path):
             # Try getting from config
             calendar_path = meta.get('data_config', {}).get('dataset', {}).get('calendar_path', 'data/calendar.csv')
             
        calendar_df = pd.read_csv(calendar_path)
        calendar_df['date'] = pd.to_datetime(calendar_df['date'])
    except Exception as e:
        return {"status": "ERROR", "error": f"Calendar load failed: {str(e)}"}

    event_cols = [c for c in seq_cols if 'event' in c]
    if all(col in df.columns for col in event_cols):
        processed_events_df = df[['date'] + event_cols].drop_duplicates()
        calendar_df = pd.merge(calendar_df, processed_events_df, on='date', how='left')
    else:
        for col in event_cols: calendar_df[col] = 0

    future_dates = pd.date_range(start=last_history_date + pd.Timedelta(days=1), periods=total_forecast_days)
    df_future = pd.DataFrame({'date': future_dates})
    df_future = pd.merge(df_future, calendar_df, on='date', how='left')
    
    df_future['sell_price'] = last_known_price
    df_future['id'] = series_id
    for col in static_cols: df_future[col] = history_df[col].iloc[0]
    
    # Cyclical Encoding
    df_future['day_of_week'] = df_future['date'].dt.dayofweek
    df_future['month'] = df_future['date'].dt.month
    df_future = apply_cyclical_encoding(df_future, 'day_of_week', max_val=7)
    df_future = apply_cyclical_encoding(df_future, 'month', max_val=12)
    df_future['year'] = df_future['date'].dt.year
    
    # Snap
    df_future['snap'] = 0
    state_id = history_df['state_id_encoded'].iloc[0]
    snap_map = {0: 'snap_CA', 1: 'snap_TX', 2: 'snap_WI'}
    snap_col = snap_map.get(state_id)
    if snap_col and snap_col in df_future.columns:
        df_future['snap'] = df_future[snap_col]
        
    df_future['sales'] = 0.0
    for col in seq_cols:
        if col not in df_future.columns: df_future[col] = 0.0

    # 5. Normalization
    # Filter norm cols
    non_norm = ['day_of_week_sin', 'day_of_week_cos', 'month_sin', 'month_cos', 'year', 'snap'] + event_cols
    norm_cols = [c for c in seq_cols if c not in non_norm]
    
    history_norm, _ = normalize_data(history_df, norm_cols, norm_meta)
    future_norm, _ = normalize_data(df_future, norm_cols, norm_meta)
    future_norm = future_norm[seq_cols + static_cols] # Align cols

    # 6. Create Sequences
    X_seq, X_static, Y_norm = create_sequences_daily(
        history_norm, seq_cols, static_cols, target_col, feature_lag, forecast_steps
    )
    
    X_seq_t = torch.tensor(X_seq, dtype=torch.float32).to(device)
    X_static_t = torch.tensor(X_static, dtype=torch.float32).to(device)
    
    # 7. Historical Predictions
    with torch.no_grad():
        hist_preds_norm = model(X_seq_t, X_static_t).cpu().numpy()
        
    sales_mean, sales_std = get_norm_stats(norm_meta, series_id, 'sales')
    
    # Denorm Historical
    if use_quantile:
        hist_preds_log1p = denorm(hist_preds_norm, sales_mean, sales_std)
        hist_preds_denorm = np.expm1(hist_preds_log1p)
    else:
        hist_preds_norm = hist_preds_norm.reshape(-1, 1) if hist_preds_norm.ndim == 1 else hist_preds_norm
        hist_preds_log1p = denorm(hist_preds_norm, sales_mean, sales_std)
        hist_preds_denorm = np.expm1(hist_preds_log1p)
        
    orig_sales = np.expm1(history_df['sales'].values)
    hist_dates = history_df['date'].values

    # 8. Future Forecast Loop
    init_seq = torch.tensor(X_seq[-1:, :, :], dtype=torch.float32).to(device)
    init_static = torch.tensor(X_static[-1:, :], dtype=torch.float32).to(device)
    future_tmpl = torch.tensor(future_norm[seq_cols].values, dtype=torch.float32).unsqueeze(0).to(device)
    
    future_out = autoregressive_forecast(
        model, init_seq, init_static, future_tmpl, seq_cols, norm_meta, 
        series_id, forecast_months, forecast_steps, feature_lag, device, use_quantile
    )
    
    # Denorm Future
    fut_norm = np.concatenate(future_out, axis=1)
    fut_log1p = denorm(fut_norm, sales_mean, sales_std).squeeze(0)
    fut_denorm = np.expm1(fut_log1p)
    
    if use_quantile:
        q50 = fut_denorm[:, 1][:total_forecast_days]
        q10 = fut_denorm[:, 0][:total_forecast_days]
        q90 = fut_denorm[:, 2][:total_forecast_days]
        bounds = (q10, q90)
    else:
        q50 = fut_denorm.flatten()[:total_forecast_days]
        bounds = None
        
    future_dates_plot = future_dates[:len(q50)]
    
    # Actuals for comparison
    act_fut_sales = None
    act_fut_dates = None
    mae = 0.0
    if actual_future_df is not None:
        act_fut_sales = np.expm1(actual_future_df['sales'].values)
        act_fut_dates = actual_future_df['date'].values
        # Calc MAE
        common_len = min(len(q50), len(act_fut_sales))
        mae = np.abs(q50[:common_len] - act_fut_sales[:common_len]).mean()

    # 9. Plotting
    img_base64 = plot_enhanced_forecast(
        orig_sales, hist_dates, hist_preds_denorm,
        q50, future_dates_plot, act_fut_sales, act_fut_dates,
        bounds, store_id, item_id, loss_type=loss_type, return_base64=True
    )
    
    return {
        "status": "SUCCESS",
        "image": img_base64,
        "metrics": {
            "mae": float(mae),
            "series_id": series_id
        }
    }


# --- CLI ENTRY POINT ---
def main(store_id_encoded=None, item_id_encoded=None, forecast_months=12,
         model_config='config/model_config_enhanced_m5.yaml'):
         
    # Load configs
    with open(model_config, "r") as f:
        conf = yaml.safe_load(f)
        
    meta_path = conf["METADATA_PATH"]
    ckpt_path = conf["CHECKPOINT_PATH"]
    
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
        
    # Inject model config into meta if missing (shim)
    if 'model_config' not in meta:
        meta['model_config'] = conf
        
    # Load Model
    device = torch.device("cpu")
    model_params = meta["model_params"]
    model_params["device"] = "cpu"
    model = EnhancedForecastingModel(**model_params).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    
    # Load Data
    data_path = meta['data_config']['output']['processed_data_path']
    print(f"Loading data from {data_path}...")
    df = pd.read_pickle(data_path)
    
    # Auto-select if None
    if store_id_encoded is None:
        print("Auto-selecting max sales item...")
        best = df.groupby(['store_id_encoded', 'item_id_encoded'])['sales'].sum().idxmax()
        store_id_encoded, item_id_encoded = best
        print(f"Selected Store {store_id_encoded}, Item {item_id_encoded}")
        
    # Call Core
    result = generate_forecast_core(
        model, df, meta, int(store_id_encoded), int(item_id_encoded), forecast_months
    )
    
    if result.get('status') == 'SUCCESS':
        print(f"Success! MAE: {result['metrics']['mae']:.2f}")
        # Core returns base64, but for CLI we want to show/save
        # (The core function created the plot in memory and closed it)
        # To show it locally, we'd need to modify core or decode base64.
        # For this script's purpose (usually running on server), base64 return is fine.
        print("Image generated successfully (base64).")
    else:
        print(f"Error: {result.get('error')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_config', default='config/model_config_enhanced_m5.yaml')
    parser.add_argument('--store_id_encoded', type=int, default=None)
    parser.add_argument('--item_id_encoded', type=int, default=None)
    parser.add_argument('--forecast_months', type=int, default=12)
    args = parser.parse_args()

    main(args.store_id_encoded, args.item_id_encoded, args.forecast_months, args.model_config)