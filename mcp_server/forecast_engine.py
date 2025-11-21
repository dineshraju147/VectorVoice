"""
Forecast generation engine.
Extracts and reuses logic from predict.py for MCP server.
"""

import os
import numpy as np
import pandas as pd
import torch
from typing import List, Tuple, Dict, Any, Optional

from pre_processing.preprocessor import (
    apply_cyclical_encoding,
    create_sequences_daily,
    normalize_data
)
from model.time_transformer import compute_metrics
from .utils import get_norm_stats, denorm, ensure_norm_stats


def autoregressive_forecast(
    model,
    initial_seq: torch.Tensor,
    initial_static: torch.Tensor,
    future_template_tensor: torch.Tensor,
    seq_cols: List[str],
    norm_meta: Any,
    series_id: str,
    forecast_months: int,
    forecast_steps: int,
    feature_lag: int,
    device: torch.device,
    quantile_mode: bool = False
) -> List[np.ndarray]:
    """
    Generates multi-month forecast using autoregressive iteration.
    """
    model.eval()
    all_forecasts = []

    # --- 1. Initialization ---
    sales_idx = seq_cols.index('sales')
    derived_indices = {
        col: seq_cols.index(col)
        for col in seq_cols
        if 'lag_' in col or 'rolling_' in col
    }
    
    # Get stats (Robust lookup via utils.py)
    sales_mean, sales_std = get_norm_stats(norm_meta, series_id, 'sales')

    # DEBUG LOG: Verify we are using real stats
    if sales_mean == 0.0 and sales_std == 1.0:
        print(f"⚠️ [Forecast Engine] CRITICAL: Using default (0,1) stats for {series_id}. Expect explosion.")
    else:
        # This confirms it found the stats (e.g., Mean: 4.5, Std: 0.8)
        pass 

    initial_sales_norm = initial_seq[0, :, sales_idx].cpu().numpy()
    
    # Keep sales history in log1p space (matching training)
    sales_history_log1p = denorm(initial_sales_norm, sales_mean, sales_std).tolist()
    
    current_seq = initial_seq.clone()
    total_iterations = (forecast_months * 30) // forecast_steps

    with torch.no_grad():
        for i in range(total_iterations):
            # --- 2. Predict next window ---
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

            new_seq_segment = torch.zeros(
                1, forecast_steps, current_seq.size(2)
            ).to(device)

            # --- 3. Build the new sequence day-by-day ---
            for j in range(forecast_steps):
                day_to_fill_idx = i * forecast_steps + j
                new_sale_log1p = pred_log1p_flat[j]
                sales_history_log1p.append(new_sale_log1p)
                hist_len = len(sales_history_log1p)

                new_day_slice = future_template_tensor[0, day_to_fill_idx, :].clone()
                new_day_slice[sales_idx] = pred_norm_for_lags[0, j].item() if isinstance(pred_norm_for_lags, torch.Tensor) else pred_norm_for_lags[0, j]

                # Calculate lags/rollings from log1p space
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

            # --- 4. Update sequence for next iteration ---
            full_seq = torch.cat([current_seq, new_seq_segment], dim=1)
            current_seq = full_seq[:, -feature_lag:, :]

    return all_forecasts


def prepare_future_template(
    history_df: pd.DataFrame,
    series_id: str,
    forecast_months: int,
    model_config: Dict[str, Any],
    data_config: Dict[str, Any],
    norm_meta: Any,
    full_processed_df: Optional[pd.DataFrame] = None
) -> Tuple[torch.Tensor, pd.DataFrame]:
    """
    Prepare future data template for forecasting.
    """
    seq_cols = model_config['SEQUENTIAL_FEATURES']
    static_cols = model_config['STATIC_FEATURES']
    
    # Identify normalization columns
    all_seq_cols = model_config['SEQUENTIAL_FEATURES']
    non_norm_cols = [
        'day_of_week_sin', 'day_of_week_cos', 'month_sin', 'month_cos',
        'event_name_1_encoded', 'event_type_1_encoded', 'event_name_2_encoded',
        'event_type_2_encoded', 'snap', 'year'
    ]
    norm_cols = [c for c in all_seq_cols if c not in non_norm_cols]
    
    derived_indices = {
        col: i for i, col in enumerate(seq_cols) if 'lag_' in col or 'rolling_' in col
    }
    
    total_forecast_days = forecast_months * 30
    last_history_date = history_df['date'].max()
    last_known_price = history_df.iloc[-1]['sell_price']
    
    # Load calendar
    calendar_path = data_config['dataset']['calendar_path']
    if not os.path.exists(calendar_path):
        if os.path.exists("data/calendar.csv"):
            calendar_path = "data/calendar.csv"
        else:
            raise FileNotFoundError(f"Calendar file not found at {calendar_path}")
    
    calendar_df = pd.read_csv(calendar_path)
    calendar_df['date'] = pd.to_datetime(calendar_df['date'])
    
    event_cols_encoded = [
        'event_name_1_encoded', 'event_type_1_encoded',
        'event_name_2_encoded', 'event_type_2_encoded'
    ]
    
    # Use existing processed df to get encoded events if possible
    if full_processed_df is not None:
        if all(col in full_processed_df.columns for col in event_cols_encoded):
            processed_events_df = full_processed_df[['date'] + event_cols_encoded].drop_duplicates()
            calendar_df = pd.merge(calendar_df, processed_events_df, on='date', how='left')
        else:
            for col in event_cols_encoded:
                if col not in calendar_df.columns: calendar_df[col] = 0
    else:
         for col in event_cols_encoded:
                if col not in calendar_df.columns: calendar_df[col] = 0

    # Create future date range
    future_dates_full_range = pd.date_range(
        start=last_history_date + pd.Timedelta(days=1),
        periods=total_forecast_days
    )
    
    df_future_template = pd.DataFrame({'date': future_dates_full_range})
    df_future_template['date'] = pd.to_datetime(df_future_template['date'])
    df_future_template = pd.merge(df_future_template, calendar_df, on='date', how='left')
    
    df_future_template['sell_price'] = last_known_price
    df_future_template['id'] = series_id
    for col in static_cols:
        df_future_template[col] = history_df[col].iloc[0]
    
    # Apply cyclical encoding
    df_future_template['day_of_week'] = df_future_template['date'].dt.dayofweek
    df_future_template['month'] = df_future_template['date'].dt.month
    df_future_template = apply_cyclical_encoding(df_future_template, 'day_of_week', max_val=7)
    df_future_template = apply_cyclical_encoding(df_future_template, 'month', max_val=12)
    df_future_template['year'] = df_future_template['date'].dt.year
    
    # Fix SNAP
    df_future_template['snap'] = 0
    if 'snap_CA' in df_future_template.columns:
        df_future_template.loc[df_future_template['state_id_encoded'] == 0, 'snap'] = df_future_template['snap_CA']
    if 'snap_TX' in df_future_template.columns:
        df_future_template.loc[df_future_template['state_id_encoded'] == 1, 'snap'] = df_future_template['snap_TX']
    if 'snap_WI' in df_future_template.columns:
        df_future_template.loc[df_future_template['state_id_encoded'] == 2, 'snap'] = df_future_template['snap_WI']
    df_future_template = df_future_template.drop(columns=['snap_CA', 'snap_TX', 'snap_WI'], errors='ignore')
    
    for col in event_cols_encoded:
        df_future_template[col] = df_future_template[col].fillna(0)
    df_future_template['sales'] = 0.0
    for col in derived_indices.keys():
        df_future_template[col] = 0.0
    
    # Normalize
    df_future_template_norm, _ = normalize_data(df_future_template, norm_cols, norm_meta)
    
    df_future_template_norm = df_future_template_norm[seq_cols + static_cols]
    
    future_template_tensor = torch.tensor(
        df_future_template_norm[seq_cols].values, dtype=torch.float32
    ).unsqueeze(0)
    
    return future_template_tensor, df_future_template_norm


def generate_forecast(
    model,
    history_df: pd.DataFrame,
    model_config: Dict[str, Any],
    data_config: Dict[str, Any],
    norm_meta: Any,
    device: torch.device,
    forecast_months: int = 12,
    quantile_mode: bool = False,
    full_processed_df: Optional[pd.DataFrame] = None
) -> Dict[str, Any]:
    """
    Generate complete forecast including historical predictions and future forecast.
    """
    seq_cols = model_config['SEQUENTIAL_FEATURES']
    static_cols = model_config['STATIC_FEATURES']
    target_col = model_config['TARGET_FEATURE_COLUMN']
    feature_lag = model_config['FEATURE_LAG']
    forecast_steps = model_config['FORECAST_STEPS']
    
    # Identify normalization columns
    all_seq_cols = model_config['SEQUENTIAL_FEATURES']
    non_norm_cols = [
        'day_of_week_sin', 'day_of_week_cos', 'month_sin', 'month_cos',
        'event_name_1_encoded', 'event_type_1_encoded', 'event_name_2_encoded',
        'event_type_2_encoded', 'snap', 'year'
    ]
    norm_cols = [c for c in all_seq_cols if c not in non_norm_cols]
    
    series_id = history_df['id'].iloc[0]
    
    # --- CRITICAL FIX START ---
    # Ensure stats exist for this ID (or suffix variant) before normalization
    norm_meta = ensure_norm_stats(norm_meta, history_df, norm_cols)
    # --- CRITICAL FIX END ---
    
    # Normalize history
    history_df_norm, _ = normalize_data(history_df, norm_cols, norm_meta)
    
    # Create sequences
    X_seq, X_static, Y_norm = create_sequences_daily(
        history_df_norm,
        seq_cols=seq_cols,
        static_cols=static_cols,
        target_col=target_col,
        feature_lag=feature_lag,
        forecast_steps=forecast_steps
    )
    
    if X_seq.shape[0] == 0:
        raise ValueError("Series too short to create sequences")
    
    X_seq_tensor = torch.tensor(X_seq, dtype=torch.float32).to(device)
    X_static_tensor = torch.tensor(X_static, dtype=torch.float32).to(device)
    
    # Historical predictions
    with torch.no_grad():
        hist_preds_norm = model(X_seq_tensor, X_static_tensor).cpu().numpy()
    
    # Calculate metrics
    hist_preds_tensor = torch.tensor(hist_preds_norm)
    y_actual_tensor = torch.tensor(Y_norm)
    hist_metrics = compute_metrics(hist_preds_tensor, y_actual_tensor, quantile_mode)
    
    # Denormalize historical predictions
    sales_mean, sales_std = get_norm_stats(norm_meta, series_id, 'sales')
    
    if quantile_mode:
        hist_preds_log1p = denorm(hist_preds_norm, sales_mean, sales_std)
        hist_preds_all_q_denorm = np.expm1(hist_preds_log1p)
    else:
        if hist_preds_norm.ndim == 1:
            hist_preds_norm = hist_preds_norm.reshape(-1, 1)
        hist_preds_log1p = denorm(hist_preds_norm, sales_mean, sales_std)
        hist_preds_all_q_denorm = np.expm1(hist_preds_log1p)
    
    original_sales = np.expm1(history_df['sales'].values)
    historical_dates = history_df['date'].values
    
    # Prepare future template
    future_template_tensor, _ = prepare_future_template(
        history_df, series_id, forecast_months, model_config, data_config, norm_meta, full_processed_df
    )
    future_template_tensor = future_template_tensor.to(device)
    
    # Generate future forecast
    initial_seq_tensor = torch.tensor(X_seq[-1:, :, :], dtype=torch.float32).to(device)
    initial_static_tensor = torch.tensor(X_static[-1:, :], dtype=torch.float32).to(device)
    
    all_future_forecasts = autoregressive_forecast(
        model, initial_seq_tensor, initial_static_tensor, future_template_tensor,
        seq_cols, norm_meta, series_id, forecast_months, forecast_steps, feature_lag,
        device, quantile_mode=quantile_mode
    )
    
    # Concatenate forecasts
    future_forecast_norm = np.concatenate(all_future_forecasts, axis=1)
    future_forecast_log1p = denorm(future_forecast_norm, sales_mean, sales_std)
    future_forecast_log1p = future_forecast_log1p.squeeze(0)
    future_forecast_all_q_denorm = np.expm1(future_forecast_log1p)
    
    # Create future dates
    last_history_date = history_df['date'].max()
    total_forecast_days = forecast_months * 30
    future_dates = pd.date_range(
        start=last_history_date + pd.Timedelta(days=1),
        periods=min(total_forecast_days, len(future_forecast_all_q_denorm))
    )
    
    return {
        'historical_data': {
            'dates': historical_dates,
            'sales': original_sales,
            'predictions': hist_preds_all_q_denorm
        },
        'forecast_data': {
            'dates': future_dates,
            'forecasts': future_forecast_all_q_denorm
        },
        'metrics': hist_metrics,
        'series_info': {
            'series_id': series_id,
            'store_id_encoded': int(history_df['store_id_encoded'].iloc[0]),
            'item_id_encoded': int(history_df['item_id_encoded'].iloc[0])
        },
        'quantile_mode': quantile_mode
    }