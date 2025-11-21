# predict_m5_enhanced.py
"""
Enhanced prediction script with:
- Correct multi-month forecasting via autoregressive iteration
- Actual future data comparison
- Confidence intervals from quantile predictions
- Plotting Q50 (median) as the main forecast
- **NEW: Plotting historical Q10-Q90 confidence bands**

MODIFIED:
- main() is refactored to accept args directly and return metrics dictionary.
- plot_enhanced_forecast() colors are RESTORED to the original scheme (Blue/Red/Green/Purple).
- AUTOREGRESSIVE_FORECAST: FIXED NameError by returning 'all_forecasts'.
"""

import os
import yaml
import pickle
import argparse
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from datetime import timedelta
from typing import List, Tuple, Dict, Any, Union
from pre_processing.preprocessor import apply_cyclical_encoding
from model.time_transformer import EnhancedForecastingModel, compute_metrics
from pre_processing.preprocessor import create_sequences_daily, normalize_data


def get_norm_stats(norm_meta: Union[pd.DataFrame, Dict], series_id: str, col_name: str) -> Tuple[float, float]:
    """
    Gets normalization statistics for a specific series and column.
    Handles both old Dict format and new DataFrame format.
    """
    if isinstance(norm_meta, pd.DataFrame):
        # New format: DataFrame with columns like 'id', 'sales_mean', 'sales_std'
        row = norm_meta[norm_meta['id'] == series_id]
        if len(row) == 0:
            # Fallback: use 0 mean, 1 std if series not found
            return 0.0, 1.0
        mean = row[f'{col_name}_mean'].iloc[0]
        std = row[f'{col_name}_std'].iloc[0]
        return float(mean), float(std)
    else:
        # Old format: Dict
        return norm_meta[col_name]['mean'], norm_meta[col_name]['std']


def denorm(x, mean, std):
    """Denormalizes data."""
    return x * (std + 1e-8) + mean


# --- (autoregressive_forecast function with bug fix) ---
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
    Generates multi-month forecast using autoregressive iteration, correctly
    handling known future covariates and re-calculating derived lag features.
    """
    model.eval()
    all_forecasts = [] # Variable name used to store forecasts

    # --- 1. Initialization ---
    sales_idx = seq_cols.index('sales')
    derived_indices = {
        col: seq_cols.index(col)
        for col in seq_cols
        if 'lag_' in col or 'rolling_' in col
    }
    sales_mean, sales_std = get_norm_stats(norm_meta, series_id, 'sales')
    initial_sales_norm = initial_seq[0, :, sales_idx].cpu().numpy()
    # CRITICAL FIX: Keep sales history in log1p space (not original sales space)
    # This matches training data where lags are computed from log1p(sales)
    # denorm() converts from normalized log1p to log1p (not to original sales)
    sales_history_log1p = denorm(initial_sales_norm, sales_mean, sales_std).tolist()
    current_seq = initial_seq.clone()
    total_iterations = (forecast_months * 30) // forecast_steps

    with torch.no_grad():
        for i in range(total_iterations):

            # --- 2. Predict next window ---
            output = model(current_seq, initial_static)

            if quantile_mode:
                # Output shape: [batch, output_dim, 3] (q10, q50, q90)
                pred_norm_for_lags = output[:, :, 1]  # Use Q50 (median) for lags
                all_forecasts.append(output.cpu().numpy())  # [batch, output_dim, 3]
            else:
                # Output shape: [batch, output_dim] (single prediction)
                pred_norm_for_lags = output  # [batch, output_dim]
                # Store as [batch, output_dim, 1] for consistent concatenation
                all_forecasts.append(output.unsqueeze(-1).cpu().numpy())

            # CRITICAL FIX: Denormalize to log1p space (not original sales)
            # pred_norm_for_lags is in normalized log1p space
            # denorm() converts to log1p space (matching training data)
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
                # Add to history in log1p space (matching training)
                sales_history_log1p.append(new_sale_log1p)
                hist_len = len(sales_history_log1p)

                new_day_slice = future_template_tensor[0, day_to_fill_idx, :].clone()
                # pred_norm_for_lags is [batch, output_dim] for both modes
                new_day_slice[sales_idx] = pred_norm_for_lags[0, j].item() if isinstance(pred_norm_for_lags,
                                                                                         torch.Tensor) else \
                    pred_norm_for_lags[0, j]

                # CRITICAL FIX: Calculate lags/rollings from log1p space
                # This matches training where lags are computed from log1p(sales)
                for col_name, col_idx in derived_indices.items():
                    col_mean, col_std = get_norm_stats(norm_meta, series_id, col_name)
                    value_log1p = 0.0
                    if 'lag_' in col_name:
                        lag_num = int(col_name.split('_')[-1])
                        if hist_len >= lag_num:
                            # Use log1p value from history
                            value_log1p = sales_history_log1p[hist_len - lag_num]
                        else:
                            # This handles the very beginning of the history where lags are 0
                            value_log1p = sales_history_log1p[0]  # Using a proxy or better, just 0.0 if not enough data

                    elif 'rolling_' in col_name:
                        window = int(col_name.split('_')[-1])
                        if hist_len > window:
                            # Calculate rolling mean from log1p values (shift(1) applied in training means we look back `window` days *before* the current day)
                            value_log1p = np.mean(sales_history_log1p[hist_len - window - 1: hist_len - 1])
                        elif hist_len > 1:
                            # For the very beginning, roll over available data
                            value_log1p = np.mean(sales_history_log1p[0: hist_len - 1])
                        else:
                            value_log1p = sales_history_log1p[0]

                    # Normalize using lag/rolling stats (which should be from log1p space)
                    value_norm = (value_log1p - col_mean) / (col_std + 1e-8)
                    new_day_slice[col_idx] = float(value_norm)
                new_seq_segment[0, j, :] = new_day_slice

            # --- 4. Update sequence for next iteration ---
            full_seq = torch.cat([current_seq, new_seq_segment], dim=1)
            current_seq = full_seq[:, -feature_lag:, :]

    # FIX: Return the correctly defined variable
    return all_forecasts


# --- (plot_enhanced_forecast function with original colors) ---
def plot_enhanced_forecast(
        historical_sales,
        historical_dates,
        historical_preds_all_q,  # <-- CHANGED: Now expects all quantiles
        future_forecast,
        future_dates,
        actual_future=None,
        actual_future_dates=None,
        quantile_bounds=None,
        store_id=None,
        item_id=None,
        save_path=None,
        loss_type="mse"  # New parameter to determine title
):
    """
    Creates enhanced visualization with historical confidence bands,
    using the original color scheme (Blue/Red/Green/Purple).
    """
    plt.figure(figsize=(24, 10))

    # 1. Plot historical actuals - ORIGINAL BLUE
    plt.plot(
        historical_dates,
        historical_sales,
        label='Historical Actual Sales',
        color='blue',
        linewidth=2,
        alpha=0.8
    )

    # 2. Plot historical predictions (Q50) and confidence band (Q10-Q90)
    #    This now expects historical_preds_all_q [N, steps, 3]
    # Sample rate controls how dense the historical prediction lines are.
    sample_rate = max(1, len(historical_preds_all_q) // 50)

    # Check if we have quantile data for history
    has_hist_quantiles = historical_preds_all_q.ndim == 3 and historical_preds_all_q.shape[2] == 3

    # Flatten historical predictions to plot as a single line for Q50, and bands
    # We plot this iteratively to show the sequence-to-sequence nature of the Transformer.
    for i in range(0, len(historical_preds_all_q), sample_rate):
        start_idx = i + 28  # FEATURE_LAG

        if has_hist_quantiles:
            # Get all quantiles for this slice
            # Shape: [N, steps, 3]
            hist_q10 = historical_preds_all_q[i, :, 0]
            hist_q50 = historical_preds_all_q[i, :, 1]
            hist_q90 = historical_preds_all_q[i, :, 2]
            end_idx = start_idx + len(hist_q50)
        else:
            # Non-quantile model: shape is [N, steps]
            hist_q50 = historical_preds_all_q[i, :] if historical_preds_all_q.ndim == 2 else historical_preds_all_q[i]
            end_idx = start_idx + len(hist_q50) if hasattr(hist_q50, '__len__') else start_idx + 1

        if end_idx <= len(historical_dates):
            dates_to_plot = historical_dates[start_idx:end_idx]

            # Plot the median (Q50) red line - ORIGINAL RED
            plt.plot(
                dates_to_plot,
                hist_q50,
                color='red',
                linestyle='--',
                linewidth=2,
                alpha=0.7
            )

            # ** NEW: Plot the historical confidence band - ORIGINAL RED FILL **
            if has_hist_quantiles:
                plt.fill_between(
                    dates_to_plot,
                    hist_q10,
                    hist_q90,
                    color='red',
                    alpha=0.3  # Very light alpha
                )

    # Add legend entries - ORIGINAL RED
    plt.plot([], [], color='red', linestyle='--', label='Historical Predictions (Q50)', linewidth=2)
    if has_hist_quantiles:
        plt.fill_between([], [], [], color='red', alpha=0.1, label='Historical 90% C.I.')

    # 3. Plot future forecast - ORIGINAL GREEN
    forecast_label = f'{len(future_dates)}-Day Forecast (Q50)' if quantile_bounds is not None else f'{len(future_dates)}-Day Forecast'
    plt.plot(
        future_dates,
        future_forecast,
        label=forecast_label,
        color='green',
        linestyle='--',
        linewidth=2.5,
        marker='o',
        markersize=3
    )

    # 4. Plot future confidence intervals (Q10-Q90) - ORIGINAL GREEN FILL
    if quantile_bounds is not None:
        lower, upper = quantile_bounds
        plt.fill_between(
            future_dates,
            lower,
            upper,
            color='green',
            alpha=0.2,
            label='90% Confidence Interval (Q10-Q90)'
        )

    # 5. Plot actual future data - ORIGINAL PURPLE
    if actual_future is not None and actual_future_dates is not None:
        plt.plot(
            actual_future_dates,
            actual_future,
            label='Actual Future Sales',
            color='purple',
            linewidth=2,
            alpha=0.8
        )

    # Formatting
    last_history_date = historical_dates[-1]
    plt.axvline(
        last_history_date,
        color='gray',
        linestyle=':',
        linewidth=2,
        label='Forecast Start'
    )

    # Determine title based on loss type
    if loss_type == 'quantile':
        forecast_type_title = "Q50"
    elif loss_type == 'tweedie':
        forecast_type_title = "Tweedie"
    else:
        forecast_type_title = "MSE"
    title = f"M5 Multi-Month Forecast ({forecast_type_title})"
    if store_id is not None and item_id is not None:
        title += f" (Store: {store_id}, Item: {item_id})"

    plt.title(title, fontsize=16, fontweight='bold')
    plt.xlabel('Date', fontsize=14)
    plt.ylabel('Sales', fontsize=14)
    plt.legend(loc='upper left', fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.5)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"\n✓ Plot saved to {save_path}")
    else:
        plt.show()


# --- MODIFIED main function: Accepts arguments directly and RETURNS metrics ---
def main(store_id_encoded=None, item_id_encoded=None, forecast_months=12,
         model_config='config/model_config_enhanced_m5.yaml'):
    # 1. Use passed arguments directly
    store_id = store_id_encoded
    item_id = item_id_encoded

    # Check if a model config path was provided in case the calling script only passes IDs
    if not model_config:
        model_config = 'config/model_config_enhanced_m5.yaml'

    with open(model_config, "r") as f:
        model_config_data = yaml.safe_load(f)

    metadata_path = model_config_data["METADATA_PATH"]
    checkpoint_path = model_config_data["CHECKPOINT_PATH"]

    # This print is kept for console visibility in the calling script
    print(f"Loading metadata from {metadata_path}...")
    try:
        with open(metadata_path, "rb") as f:
            meta = pickle.load(f)
    except FileNotFoundError:
        print(f"Error: Metadata not found at {metadata_path}")
        return {}  # Return empty dict on error

    norm_meta = meta['normalization']
    train_config = meta['data_config']

    # Determine loss type
    loss_type = meta.get('loss_type', None)
    if loss_type is None:
        use_quantile_legacy = meta.get('use_quantile', False)
        loss_type = 'quantile' if use_quantile_legacy else 'mse'

    loss_type = loss_type.lower() if isinstance(loss_type, str) else 'mse'
    use_quantile = (loss_type == 'quantile')

    print(f"[INFO] Model loss type: {loss_type.upper()}")

    device = torch.device("cpu")
    model_params = meta["model_params"]
    model_params["device"] = "cpu"
    model = EnhancedForecastingModel(**model_params).to(device)

    try:
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    except FileNotFoundError:
        print(f"Error: Model checkpoint not found at {checkpoint_path}")
        return {}  # Return empty dict on error
    model.eval()
    print("[INFO] Model loaded successfully.")

    processed_path = train_config['output']['processed_data_path']
    if not os.path.exists(processed_path):
        print(f"Error: Processed data not found at {processed_path}")
        return {}  # Return empty dict on error
    print(f"Loading data from {processed_path}...")
    df = pd.read_pickle(processed_path)

    # === CRITICAL FIX: Explicitly cast arguments to Python int ===
    # This block is required when calling from the command line,
    # but the automation script passes ints directly. We keep it
    # here to handle explicit command-line calls.
    if store_id is not None:
        store_id = int(store_id)
    if item_id is not None:
        item_id = int(item_id)
    # ==========================================================

    if store_id is None or item_id is None:
        auto_select = True
        print("No store/item ID provided. Auto-selecting series...")
    else:
        one_series_df = df[
            (df['store_id_encoded'] == store_id) &
            (df['item_id_encoded'] == item_id)
            ].copy()
        if one_series_df.empty:
            auto_select = True
            print(f"⚠️  WARNING: No data found for store_id_encoded={store_id}, item_id_encoded={item_id}")
            print("   Auto-selecting series with most sales...")
        else:
            auto_select = False
            print(f"✓ Found series: store_id_encoded={store_id}, item_id_encoded={item_id}")

    if auto_select:
        series_stats = df.groupby(['store_id_encoded', 'item_id_encoded']).agg({
            'sales': ['sum']
        }).reset_index()
        series_stats.columns = ['store', 'item', 'total_sales']
        series_stats = series_stats.sort_values('total_sales', ascending=False)
        best = series_stats.iloc[0]
        # Use the auto-selected IDs for the rest of the run
        store_id = int(best['store'])
        item_id = int(best['item'])
        print(f"Auto-selected: Store ID: {store_id}, Item ID: {item_id}")
        one_series_df = df[
            (df['store_id_encoded'] == store_id) &
            (df['item_id_encoded'] == item_id)
            ].copy()

    final_metrics = {
        'store_id': store_id,
        'item_id': item_id,
        'status': 'SUCCESS'
    }

    if one_series_df.empty:
        final_metrics['status'] = 'NO_DATA'
        print("Error: Selected series resulted in empty dataframe, skipping.")
        return final_metrics

    print(f"\n✓ Found {len(one_series_df)} days of data for this series.")

    series_id = one_series_df['id'].iloc[0]

    # --- 1. Define feature lists ---
    seq_cols = model_config_data['SEQUENTIAL_FEATURES']
    static_cols = model_config_data['STATIC_FEATURES']
    target_col = model_config_data['TARGET_FEATURE_COLUMN']
    feature_lag = model_config_data['FEATURE_LAG']
    forecast_steps = model_config_data['FORECAST_STEPS']

    # --- 2. FIX: Replicate column filtering for normalization ---
    all_seq_cols = model_config_data['SEQUENTIAL_FEATURES']

    non_norm_cols = [
        'day_of_week_sin', 'day_of_week_cos', 'month_sin', 'month_cos',
        'event_name_1_encoded', 'event_type_1_encoded', 'event_name_2_encoded',
        'event_type_2_encoded', 'snap', 'year'
    ]

    norm_cols = [c for c in all_seq_cols if c not in non_norm_cols]

    derived_indices = {
        col: i for i, col in enumerate(seq_cols) if 'lag_' in col or 'rolling_' in col
    }

    test_months = 3
    test_days = test_months * 30

    if len(one_series_df) > test_days:
        history_df = one_series_df.iloc[:-test_days].copy()
        actual_future_df = one_series_df.iloc[-test_days:].copy()
    else:
        history_df = one_series_df.copy()
        actual_future_df = None

    # Use the passed argument here
    total_forecast_days = (forecast_months * 30)
    last_history_date = history_df['date'].max()
    last_known_price = history_df.iloc[-1]['sell_price']

    try:
        calendar_path = meta['data_config']['dataset']['calendar_path']
        calendar_df = pd.read_csv(calendar_path)
        calendar_df['date'] = pd.to_datetime(calendar_df['date'])
    except FileNotFoundError:
        print(f"Error: Could not find calendar.csv at {calendar_path}")
        final_metrics['status'] = 'CALENDAR_ERROR'
        return final_metrics

    event_cols_encoded = [
        'event_name_1_encoded', 'event_type_1_encoded',
        'event_name_2_encoded', 'event_type_2_encoded'
    ]

    if all(col in df.columns for col in event_cols_encoded):
        processed_events_df = df[['date'] + event_cols_encoded].drop_duplicates()
        calendar_df = pd.merge(calendar_df, processed_events_df, on='date', how='left')
    else:
        for col in event_cols_encoded: calendar_df[col] = 0

    future_dates_full_range = pd.date_range(
        start=last_history_date + pd.Timedelta(days=1),
        periods=total_forecast_days
    )

    df_future_template = pd.DataFrame({'date': future_dates_full_range})
    df_future_template['date'] = pd.to_datetime(df_future_template['date'])
    df_future_template = pd.merge(df_future_template, calendar_df, on='date', how='left')

    df_future_template['sell_price'] = last_known_price
    df_future_template['id'] = series_id
    for col in static_cols: df_future_template[col] = history_df[col].iloc[0]

    df_future_template['day_of_week'] = df_future_template['date'].dt.dayofweek
    df_future_template['month'] = df_future_template['date'].dt.month
    df_future_template = apply_cyclical_encoding(df_future_template, 'day_of_week', max_val=7)
    df_future_template = apply_cyclical_encoding(df_future_template, 'month', max_val=12)
    df_future_template['year'] = df_future_template['date'].dt.year

    df_future_template['snap'] = 0
    if 'snap_CA' in df_future_template.columns:
        df_future_template.loc[df_future_template['state_id_encoded'] == 0, 'snap'] = df_future_template['snap_CA']
    if 'snap_TX' in df_future_template.columns:
        df_future_template.loc[df_future_template['state_id_encoded'] == 1, 'snap'] = df_future_template['snap_TX']
    if 'snap_WI' in df_future_template.columns:
        df_future_template.loc[df_future_template['state_id_encoded'] == 2, 'snap'] = df_future_template['snap_WI']
    df_future_template = df_future_template.drop(columns=['snap_CA', 'snap_TX', 'snap_WI'], errors='ignore')

    for col in event_cols_encoded: df_future_template[col] = df_future_template[col].fillna(0)
    df_future_template['sales'] = 0.0
    for col in derived_indices.keys(): df_future_template[col] = 0.0

    history_df_norm, _ = normalize_data(history_df, norm_cols, norm_meta)
    df_future_template_norm, _ = normalize_data(df_future_template, norm_cols, norm_meta)

    df_future_template_norm = df_future_template_norm[seq_cols + static_cols]

    X_seq, X_static, Y_norm = create_sequences_daily(
        history_df_norm,
        seq_cols=seq_cols, static_cols=static_cols, target_col=target_col,
        feature_lag=feature_lag, forecast_steps=forecast_steps
    )

    if X_seq.shape[0] == 0:
        print("Error: Series too short to create sequences.")
        final_metrics['status'] = 'SHORT_SERIES'
        return final_metrics

    X_seq_tensor = torch.tensor(X_seq, dtype=torch.float32).to(device)
    X_static_tensor = torch.tensor(X_static, dtype=torch.float32).to(device)

    with torch.no_grad():
        hist_preds_norm = model(X_seq_tensor, X_static_tensor).cpu().numpy()

    print("\n[INFO] Calculating metrics for historical predictions (backtest)...")
    hist_preds_tensor = torch.tensor(hist_preds_norm)
    y_actual_tensor = torch.tensor(Y_norm)
    hist_metrics = compute_metrics(hist_preds_tensor, y_actual_tensor, use_quantile)

    # Store Historical Metrics
    metric_label = "Q50" if loss_type == 'quantile' else "MSE"
    final_metrics[f'Hist_MAE_{metric_label}'] = hist_metrics['mae']
    final_metrics[f'Hist_RMSE_{metric_label}'] = hist_metrics['rmse']
    final_metrics[f'Hist_MAPE_{metric_label}'] = hist_metrics['mape']
    final_metrics[f'Hist_BIAS_{metric_label}'] = hist_metrics['bias']

    sales_mean, sales_std = get_norm_stats(norm_meta, series_id, 'sales')

    # Denormalize predictions
    if use_quantile:
        hist_preds_log1p = denorm(hist_preds_norm, sales_mean, sales_std)
        hist_preds_all_q_denorm = np.expm1(hist_preds_log1p)
    else:
        if hist_preds_norm.ndim == 1:
            hist_preds_norm = hist_preds_norm.reshape(-1, 1)
        hist_preds_log1p = denorm(hist_preds_norm, sales_mean, sales_std)
        hist_preds_all_q_denorm = np.expm1(hist_preds_log1p)

    original_sales = np.expm1(history_df['sales'].values)
    historical_dates = history_df['date'].values

    # --- Multi-month forecast ---
    print(f"\n[INFO] Generating {forecast_months}-month forecast...")
    initial_seq_tensor = torch.tensor(X_seq[-1:, :, :], dtype=torch.float32).to(device)
    initial_static_tensor = torch.tensor(X_static[-1:, :], dtype=torch.float32).to(device)
    future_template_tensor = torch.tensor(
        df_future_template_norm[seq_cols].values, dtype=torch.float32
    ).unsqueeze(0).to(device)

    all_future_forecasts = autoregressive_forecast(
        model, initial_seq_tensor, initial_static_tensor, future_template_tensor,
        seq_cols, norm_meta, series_id, forecast_months, forecast_steps, feature_lag,
        device, quantile_mode=use_quantile
    )

    future_forecast_norm = np.concatenate(all_future_forecasts, axis=1)
    future_forecast_log1p = denorm(future_forecast_norm, sales_mean, sales_std)
    future_forecast_log1p = future_forecast_log1p.squeeze(0)
    future_forecast_all_q_denorm = np.expm1(future_forecast_log1p)

    if use_quantile:
        future_forecast_denorm = future_forecast_all_q_denorm[:, 1]
        q10_denorm = future_forecast_all_q_denorm[:, 0]
        q90_denorm = future_forecast_all_q_denorm[:, 2]
        quantile_bounds = (q10_denorm, q90_denorm)
    else:
        future_forecast_denorm = future_forecast_all_q_denorm.flatten()
        quantile_bounds = None

    future_forecast_denorm = future_forecast_denorm[:total_forecast_days]
    if quantile_bounds:
        quantile_bounds = (
            quantile_bounds[0][:total_forecast_days],
            quantile_bounds[1][:total_forecast_days]
        )

    future_dates = pd.date_range(
        start=last_history_date + pd.Timedelta(days=1),
        periods=len(future_forecast_denorm)
    )

    actual_future_sales = None
    actual_future_dates = None
    if actual_future_df is not None:
        actual_future_sales = np.expm1(actual_future_df['sales'].values)
        actual_future_dates = actual_future_df['date'].values

    # --- PLOT ---
    print("[INFO] Generating visualization...")
    plot_dir = model_config_data.get('PREDICT_OUTPUT_DIR', 'predictions_m5_enhanced')
    os.makedirs(plot_dir, exist_ok=True)
    forecast_type = "Q50" if loss_type == 'quantile' else "MSE"
    plot_path = os.path.join(
        plot_dir,
        f"enhanced_forecast_store{store_id}_item{item_id}_{forecast_type}_hist.png"
    )

    plot_enhanced_forecast(
        historical_sales=original_sales,
        historical_dates=historical_dates,
        historical_preds_all_q=hist_preds_all_q_denorm,
        future_forecast=future_forecast_denorm,
        future_dates=future_dates,
        actual_future=actual_future_sales if actual_future_sales is not None else None,
        actual_future_dates=actual_future_dates,
        quantile_bounds=quantile_bounds,
        store_id=store_id,
        item_id=item_id,
        save_path=plot_path,
        loss_type=loss_type
    )

    # --- Final Metrics Computation and Storage ---
    if actual_future_sales is not None:
        num_forecast_days = len(future_forecast_denorm)
        if len(actual_future_sales) >= num_forecast_days:
            comparison_actuals = actual_future_sales[:num_forecast_days]
            mae_forecast = np.abs(future_forecast_denorm - comparison_actuals).mean()

            # Store Future MAE (Q50/MSE)
            final_metrics[f'Future_MAE_{metric_label}'] = mae_forecast

            print(f"  MAE ({metric_label}) vs actual future ({num_forecast_days} days): {mae_forecast:.2f}")

            if use_quantile:
                q90_forecast = future_forecast_all_q_denorm[:, 2][:total_forecast_days]
                mae_q90 = np.abs(q90_forecast - comparison_actuals).mean()
                # Store Future MAE (Q90)
                final_metrics['Future_MAE_Q90'] = mae_q90
                print(f"  MAE (Q90) vs actual future ({num_forecast_days} days): {mae_q90:.2f}")
        else:
            print(f"  Not enough actual future data to compute MAE.")
            final_metrics['Future_MAE_Q50/MSE'] = np.nan
            if use_quantile: final_metrics['Future_MAE_Q90'] = np.nan

    # RETURN the collected metrics
    return final_metrics


if __name__ == "__main__":
    # This block allows command-line running to still work
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_config', default='config/model_config_enhanced_m5.yaml')
    parser.add_argument('--store_id_encoded', type=int, default=None)
    parser.add_argument('--item_id_encoded', type=int, default=None)
    parser.add_argument('--forecast_months', type=int, default=12)
    args = parser.parse_args()

    metrics = main(
        store_id_encoded=args.store_id_encoded,
        item_id_encoded=args.item_id_encoded,
        forecast_months=args.forecast_months,
        model_config=args.model_config
    )
    # The command line interface will not store the CSV, that's done by the automation script.
    print(f"\n[INFO] Command-line run complete. Metrics collected: {metrics}")