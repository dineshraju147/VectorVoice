# preprocessor.py
"""
M5 Dataset Preprocessor (Daily)

Loads raw M5 data (sales, calendar, prices) and performs 
feature engineering to create a daily-level DataFrame.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm
from torch.utils.data import TensorDataset
import torch
from typing import List, Tuple, Dict, Any, Union


def normalize_data(
        df: pd.DataFrame,
        columns: List[str],
        norm_meta: Union[pd.DataFrame, None] = None
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Normalizes specified columns in the dataframe using group-wise statistics (by 'id').

    Args:
        df: Input DataFrame.
        columns: List of columns to normalize.
        norm_meta: A DataFrame containing 'mean' and 'std' for each 'id'.
                   If None, it will be computed from df (training mode).

    Returns:
        Tuple of (normalized_df, norm_meta_df)
    """

    if norm_meta is None:
        # --- Training Mode: Calculate and store stats ---
        print("Calculating group-wise normalization stats (training)...")

        # Create a dictionary of aggregations
        # e.g., {'sales': ['mean', 'std'], 'sell_price': ['mean', 'std']}
        agg_dict = {col: ['mean', 'std'] for col in columns}

        # Calculate stats grouped by 'id'
        # We must set group_keys=False to avoid issues in future pandas versions
        norm_meta = df.groupby('id', group_keys=False).agg(agg_dict).reset_index()

        # Flatten MultiIndex columns
        # From ('sales', 'mean') to 'sales_mean'
        norm_meta.columns = ['_'.join(col).strip('_') if isinstance(col, tuple) else col
                             for col in norm_meta.columns.values]

        # Add epsilon to std to prevent division by zero
        for col in columns:
            std_col = f'{col}_std'
            # Ensure std is 1.0 if it's 0 to avoid division by zero
            norm_meta[std_col] = norm_meta[std_col].replace(0.0, 1.0)
            norm_meta[std_col] += 1e-8

    # --- Apply Normalization (Training or Validation/Test) ---

    # Merge stats into the main dataframe
    # 'id' is the column name for the series ID (e.g., 'FOODS_1_001_CA_1_validation')
    df_norm = df.merge(norm_meta, on='id', how='left')

    # Handle any IDs in val/test that were not in train (fill with 0s)
    # This makes them 0-centered, which is a reasonable fallback.
    df_norm = df_norm.fillna(0)

    # Filter columns to only normalize those that exist in both df and norm_meta
    valid_columns = []
    for col in columns:
        if col not in df_norm.columns:
            continue  # Skip if column doesn't exist in dataframe
        mean_col = f'{col}_mean'
        std_col = f'{col}_std'
        if mean_col not in df_norm.columns or std_col not in df_norm.columns:
            continue  # Skip if normalization stats don't exist
        valid_columns.append(col)
    
    for col in valid_columns:
        mean_col = f'{col}_mean'
        std_col = f'{col}_std'
        df_norm[col] = (df_norm[col] - df_norm[mean_col]) / df_norm[std_col]

    # Drop the temporary stat columns
    stat_cols_to_drop = [c for c in norm_meta.columns if c != 'id']
    df_norm = df_norm.drop(columns=stat_cols_to_drop)

    return df_norm, norm_meta


def create_sequences_daily(
        df_series: pd.DataFrame,
        seq_cols: List[str],
        static_cols: List[str],
        target_col: str,
        feature_lag: int,
        forecast_steps: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Creates sequences (X_seq, X_static, Y) for a SINGLE time series DataFrame.
    This is applied to each group (e.g., one item-store combination).
    """
    # Get the raw values
    data_seq = df_series[seq_cols].values
    data_static = df_series[static_cols].iloc[0].values  # Static features are constant
    data_target = df_series[target_col].values

    num_samples = len(data_target) - feature_lag - forecast_steps + 1

    X_seq_list, X_static_list, Y_list = [], [], []

    for i in range(num_samples):
        X_seq_list.append(data_seq[i: i + feature_lag])
        X_static_list.append(data_static)
        Y_list.append(data_target[i + feature_lag: i + feature_lag + forecast_steps])

    if not X_seq_list:
        empty_seq = np.empty((0, feature_lag, len(seq_cols)), dtype=np.float32)
        empty_static = np.empty((0, len(static_cols)), dtype=np.float32)
        empty_y = np.empty((0, forecast_steps), dtype=np.float32)
        return empty_seq, empty_static, empty_y

    return np.array(X_seq_list, dtype=np.float32), \
        np.array(X_static_list, dtype=np.float32), \
        np.array(Y_list, dtype=np.float32)


def apply_cyclical_encoding(df: pd.DataFrame, date_col: str, max_val: int) -> pd.DataFrame:
    """
    Applies cyclical encoding to a date column using sin/cos transformation.

    Args:
        df: Input DataFrame
        date_col: Name of the date column to encode
        max_val: Maximum value for the cyclical feature (e.g., 7 for day_of_week, 12 for month)

    Returns:
        DataFrame with original column replaced by sin/cos columns
    """
    df = df.copy()

    # For day_of_week: values are 0-6, so max_val = 7
    # For month: values are 1-12, so we subtract 1 to make them 0-11, max_val = 12
    if date_col == 'month':
        # Adjust month to 0-11 range
        values = df[date_col].values - 1
    else:
        values = df[date_col].values

    # Cyclical encoding: sin(2π * value / max_val) and cos(2π * value / max_val)
    df[f'{date_col}_sin'] = np.sin(2 * np.pi * values / max_val)
    df[f'{date_col}_cos'] = np.cos(2 * np.pi * values / max_val)

    # Drop original column
    df = df.drop(columns=[date_col])

    return df


def add_lags_rollings(g, lags, windows):
    """
    Applies lags and rollings from notebook (Cell 5)
    Note: shift(1) is used for rollings to prevent leakage
    """
    g = g.copy()
    for lag in lags:
        g[f'lag_{lag}'] = g['sales'].shift(lag)

    for window in windows:
        g[f'rolling_{window}'] = g['sales'].shift(1).rolling(window).mean()

    return g


def load_and_preprocess_daily(config):
    """
    Loads raw M5 data and processes it into a daily feature DataFrame.
    """

    print("=" * 70)
    print("🚀 M5 PREPROCESSOR (Daily Mode)")
    print("=" * 70)

    config_dataset = config['dataset']
    DATA_DIR = config_dataset['calendar_path'].rsplit('/', 1)[0]
    sample_items = config_dataset.get('sample_items')

    print("Loading raw files...")
    calendar = pd.read_csv(config_dataset['calendar_path'])
    # --- ADD THIS LINE ---
    calendar['date'] = pd.to_datetime(calendar['date'])

    prices = pd.read_csv(config_dataset['prices_path'])
    sales = pd.read_csv(config_dataset['sales_path'])

    # --- 0.5. Handle Segment Filtering (if segmentation file provided) ---
    segmentation_path = config_dataset.get('segmentation_path', None)
    target_segments = config_dataset.get('target_segments', ['Dense-Smooth', 'Dense-Erratic'])

    if segmentation_path:
        print("=" * 70)
        print("📊 SEGMENT FILTERING")
        print("=" * 70)
        print(f"Loading segmentation file: {segmentation_path}")
        try:
            segmentation_df = pd.read_csv(segmentation_path)
            print(f"✓ Loaded {len(segmentation_df):,} items from segmentation file")

            # Filter to target segments
            if target_segments:
                print(f"Filtering for segments: {target_segments}")
                filtered_segmentation = segmentation_df[
                    segmentation_df['segment'].isin(target_segments)
                ]
                print(f"✓ Found {len(filtered_segmentation):,} items in target segments")

                # Get segment distribution
                segment_counts = filtered_segmentation['segment'].value_counts()
                print("Segment distribution:")
                for seg, count in segment_counts.items():
                    print(f"  - {seg}: {count:,} items")

                # Extract IDs to filter sales data
                filtered_ids = set(filtered_segmentation['id'].values)
                original_count = len(sales)
                sales = sales[sales['id'].isin(filtered_ids)].copy()
                filtered_count = len(sales)

                print(f"✓ Filtered sales data: {original_count:,} → {filtered_count:,} items")
                print(f"  Removed: {original_count - filtered_count:,} items")

                if filtered_count == 0:
                    raise ValueError(
                        f"No items found in sales data matching target segments {target_segments}. "
                        f"Please check that 'id' columns match between sales and segmentation files."
                    )
            else:
                print("⚠️  No target segments specified, skipping filtering")
        except FileNotFoundError:
            print(f"⚠️  Segmentation file not found at {segmentation_path}, skipping filtering")
        except Exception as e:
            print(f"⚠️  Error loading segmentation file: {e}")
            print("⚠️  Continuing without filtering...")
    else:
        print("ℹ️  No segmentation file specified, processing all items")

    # --- 1. Handle Sampling ---
    if sample_items and sample_items is not None:
        print(f"Sampling {sample_items} items...")
        item_ids = sales['item_id'].unique()
        sampled_ids = np.random.choice(item_ids, sample_items, replace=False)
        sales = sales[sales['item_id'].isin(sampled_ids)]

    print(f"Processing {len(sales)} time series...")

    # --- 2. Melt Sales Data (Wide to Long) ---
    print("Melting sales data from wide to long format...")
    # Get day columns (d_1 to d_1913)
    day_cols = [c for c in sales.columns if c.startswith('d_')]

    df = sales.melt(
        id_vars=['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id'],
        value_vars=day_cols,
        var_name='d',
        value_name='sales'
    )

    # --- 3. Merge with Calendar ---
    print("Merging with calendar...")
    # Drop unnecessary calendar cols
    calendar = calendar.drop(['weekday', 'wday', 'month', 'year'], axis=1)
    df = df.merge(calendar, on='d', how='left')

    # --- 4. Merge with Prices ---
    print("Merging with prices...")
    df = df.merge(
        prices,
        on=['store_id', 'item_id', 'wm_yr_wk'],
        how='left'
    )

    # Fill missing prices
    df['sell_price'] = df.groupby('id')['sell_price'].ffill()
    df['sell_price'] = df['sell_price'].fillna(df['sell_price'].mean())

    # --- 5. Label Encoding ---
    print("Label encoding categorical features...")
    cat_cols = [
        'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id',
        'event_name_1', 'event_type_1', 'event_name_2', 'event_type_2'
    ]
    # Handle NaNs in events (fill with 'None')
    for col in cat_cols:
        if col.startswith('event_'):
            df[col] = df[col].fillna('None')

    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[f'{col}_encoded'] = le.fit_transform(df[col])
        encoders[col] = le
        # Drop original string column
        df = df.drop(col, axis=1)

    # --- 6. Date & SNAP Features ---
    print("Creating date & SNAP features...")
    df['day_of_week'] = df['date'].dt.dayofweek
    df['month'] = df['date'].dt.month
    df['year'] = df['date'].dt.year
    # df = df.drop(['date', 'd', 'wm_yr_wk'], axis=1)
    df = df.drop(['d', 'wm_yr_wk'], axis=1)  # <-- NEW: Keep the 'date' column

    # Apply cyclical encoding to date features (better for time series models)
    print("Applying cyclical encoding to date features...")
    df = apply_cyclical_encoding(df, 'day_of_week', max_val=7)
    df = apply_cyclical_encoding(df, 'month', max_val=12)
    # Note: year is kept as normalized value (will be normalized later)

    # SNAP features
    df['snap'] = 0
    df.loc[df['state_id_encoded'] == 0, 'snap'] = df['snap_CA']
    df.loc[df['state_id_encoded'] == 1, 'snap'] = df['snap_TX']
    df.loc[df['state_id_encoded'] == 2, 'snap'] = df['snap_WI']
    df = df.drop(['snap_CA', 'snap_TX', 'snap_WI'], axis=1)

    # --- 7. Create Lags & Rollings ---
    # This is VERY slow. For a real project, use polars or numba.
    lags = [1, 2, 3, 7, 28]  # <-- NEW: Add short-term lags
    windows = [7, 28]
    print(f"Creating lags {lags} and rollings {windows}. This will take a while...")

    # Group by the unique series ID
    df = df.groupby('id', group_keys=False).apply(
        lambda g: add_lags_rollings(g, lags, windows)
    )

    # --- 8. Final Cleanup ---
    # Fill lag/rolling NaNs (with 0, as they represent no past data)
    lag_cols = [col for col in df.columns if 'lag_' in col or 'rolling_' in col]
    print(f"Filling NaNs in {len(lag_cols)} lagged columns with 0...")
    df[lag_cols] = df[lag_cols].fillna(0)

    # Drop rows with NaNs (e.g., from start of series)
    df = df.dropna().reset_index(drop=True)

    # --- 9. NEW: Apply log1p Transform to Target ---
    # Capture sales before log transformation for analysis
    sales_before_log = df['sales'].copy()

    print("Applying log1p transform to 'sales' column...")
    df['sales'] = np.log1p(df['sales'])

    print(f"Preprocessor complete. Final data shape: {df.shape}")

    # Save processed data
    output_path = config['output']['processed_data_path']
    print(f"Saving processed data to {output_path}")
    df.to_pickle(output_path)

    return df, encoders, sales_before_log


def analyze_log_transformation(df_before_log: pd.DataFrame, df_after_log: pd.DataFrame, sales_col: str = 'sales'):
    """
    Analyzes the impact of log1p transformation on sales data.

    Args:
        df_before_log: DataFrame before log transformation
        df_after_log: DataFrame after log transformation
        sales_col: Name of the sales column

    Returns:
        Dictionary with transformation statistics
    """
    print("\n" + "=" * 70)
    print("📊 LOG TRANSFORMATION ANALYSIS")
    print("=" * 70)

    sales_before = df_before_log[sales_col].values
    sales_after = df_after_log[sales_col].values

    stats = {
        'before': {
            'mean': np.mean(sales_before),
            'std': np.std(sales_before),
            'min': np.min(sales_before),
            'max': np.max(sales_before),
            'median': np.median(sales_before),
            'skewness': pd.Series(sales_before).skew(),
            'zeros': np.sum(sales_before == 0),
            'zeros_pct': 100 * np.sum(sales_before == 0) / len(sales_before)
        },
        'after': {
            'mean': np.mean(sales_after),
            'std': np.std(sales_after),
            'min': np.min(sales_after),
            'max': np.max(sales_after),
            'median': np.median(sales_after),
            'skewness': pd.Series(sales_after).skew(),
            'zeros': np.sum(sales_after == 0),
            'zeros_pct': 100 * np.sum(sales_after == 0) / len(sales_after)
        }
    }

    print("\n📈 BEFORE LOG TRANSFORMATION:")
    print(f"  Mean: {stats['before']['mean']:.4f}")
    print(f"  Std:  {stats['before']['std']:.4f}")
    print(f"  Min:  {stats['before']['min']:.4f}")
    print(f"  Max:  {stats['before']['max']:.4f}")
    print(f"  Median: {stats['before']['median']:.4f}")
    print(f"  Skewness: {stats['before']['skewness']:.4f}")
    print(f"  Zeros: {stats['before']['zeros']:,} ({stats['before']['zeros_pct']:.2f}%)")

    print("\n📈 AFTER LOG TRANSFORMATION (log1p):")
    print(f"  Mean: {stats['after']['mean']:.4f}")
    print(f"  Std:  {stats['after']['std']:.4f}")
    print(f"  Min:  {stats['after']['min']:.4f}")
    print(f"  Max:  {stats['after']['max']:.4f}")
    print(f"  Median: {stats['after']['median']:.4f}")
    print(f"  Skewness: {stats['after']['skewness']:.4f}")
    print(f"  Zeros: {stats['after']['zeros']:,} ({stats['after']['zeros_pct']:.2f}%)")

    # Calculate improvement metrics
    skew_reduction = stats['before']['skewness'] - stats['after']['skewness']
    std_reduction_pct = 100 * (1 - stats['after']['std'] / stats['before']['std'])

    print("\n✅ TRANSFORMATION IMPACT:")
    print(
        f"  Skewness reduction: {skew_reduction:.4f} ({100 * skew_reduction / stats['before']['skewness']:.1f}% reduction)")
    print(f"  Std reduction: {std_reduction_pct:.2f}%")

    # Recommendation
    if stats['before']['skewness'] > 2.0:
        print("\n💡 RECOMMENDATION: Log transformation is HIGHLY BENEFICIAL")
        print("   Original data is highly skewed. Log1p helps normalize the distribution.")
    elif stats['before']['skewness'] > 1.0:
        print("\n💡 RECOMMENDATION: Log transformation is BENEFICIAL")
        print("   Original data is moderately skewed. Log1p provides moderate improvement.")
    else:
        print("\n💡 RECOMMENDATION: Log transformation may have MINIMAL impact")
        print("   Original data is not very skewed. Consider testing without log transform.")

    print("=" * 70 + "\n")

    return stats


def generate_comprehensive_report(df: pd.DataFrame, output_dir: str = 'data'):
    """
    Generates a comprehensive data quality report for the processed DataFrame.

    Args:
        df: Processed DataFrame
        output_dir: Directory to save reports
    """
    import os

    print("\n" + "=" * 70)
    print("📋 GENERATING COMPREHENSIVE DATA QUALITY REPORT")
    print("=" * 70)

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # 1. Basic Info
    print("\n1️⃣  BASIC INFORMATION")
    total_columns = df.shape[1]
    print(f"   Shape: {df.shape[0]:,} rows × {total_columns} columns")
    print(f"   Total columns: {total_columns}")
    print(f"   Memory usage: {df.memory_usage(deep=True).sum() / 1024 ** 2:.2f} MB")
    print(f"   Unique IDs: {df['id'].nunique():,}")

    # Separate numeric and non-numeric columns for breakdown
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    print(f"   Column breakdown:")
    print(f"      • Numeric columns: {len(numeric_cols)}")
    print(f"      • Categorical columns: {len(categorical_cols)}")

    # 2. Data Types
    print("\n2️⃣  DATA TYPES")
    dtype_counts = df.dtypes.value_counts()
    for dtype, count in dtype_counts.items():
        print(f"   {dtype}: {count} columns")

    # 2.5. All Available Columns
    print("\n2️⃣.5️⃣  ALL AVAILABLE COLUMNS")
    print(f"   Total columns: {total_columns}")
    print(f"   Column names:")
    # Group columns by type for better readability
    all_cols = df.columns.tolist()
    numeric_cols_list = [col for col in all_cols if col in numeric_cols]
    categorical_cols_list = [col for col in all_cols if col in categorical_cols]

    print(f"\n   Numeric columns ({len(numeric_cols_list)}):")
    for i, col in enumerate(numeric_cols_list, 1):
        dtype = str(df[col].dtype)
        print(f"      {i:3d}. {col:35s} ({dtype})")

    if categorical_cols_list:
        print(f"\n   Categorical columns ({len(categorical_cols_list)}):")
        for i, col in enumerate(categorical_cols_list, 1):
            dtype = str(df[col].dtype)
            print(f"      {i:3d}. {col:35s} ({dtype})")

    # 3. Null Values Analysis
    print("\n3️⃣  NULL VALUES ANALYSIS")
    null_counts = df.isnull().sum()
    null_counts = null_counts[null_counts > 0].sort_values(ascending=False)

    if len(null_counts) == 0:
        print("   ✅ No null values found!")
    else:
        print(f"   ⚠️  Found {len(null_counts)} columns with null values:")
        for col, count in null_counts.items():
            pct = 100 * count / len(df)
            print(f"      • {col:30s}: {count:8,} ({pct:6.2f}%)")

    # 4. Column-wise Statistics
    print("\n4️⃣  COLUMN-WISE STATISTICS")
    print(f"   Total columns analyzed: {len(numeric_cols) + len(categorical_cols)}")
    print(f"   Numeric columns: {len(numeric_cols)}")
    print(f"   Categorical columns: {len(categorical_cols)}")

    # Generate detailed statistics for numeric columns
    stats_df = df[numeric_cols].describe().T
    stats_df['null_count'] = df[numeric_cols].isnull().sum()
    stats_df['null_pct'] = 100 * stats_df['null_count'] / len(df)
    stats_df['dtype'] = df[numeric_cols].dtypes
    stats_df['zeros'] = (df[numeric_cols] == 0).sum()
    stats_df['zeros_pct'] = 100 * stats_df['zeros'] / len(df)

    # Add skewness and kurtosis
    stats_df['skewness'] = df[numeric_cols].skew()
    stats_df['kurtosis'] = df[numeric_cols].kurtosis()

    # Save detailed statistics
    stats_path = os.path.join(output_dir, 'processed_data_statistics.csv')
    stats_df.to_csv(stats_path)
    print(f"   ✅ Saved detailed statistics to: {stats_path}")

    # Print summary for key columns
    key_cols = ['sales', 'sell_price', 'year'] + [c for c in numeric_cols if 'lag_' in c or 'rolling_' in c][:5]
    key_cols = [c for c in key_cols if c in numeric_cols]

    print(f"\n   Key columns summary (showing first {len(key_cols)}):")
    for col in key_cols[:10]:  # Show first 10
        if col in stats_df.index:
            row = stats_df.loc[col]
            print(f"\n   📊 {col}:")
            print(f"      Type: {row['dtype']}")
            print(f"      Mean: {row['mean']:.4f}, Std: {row['std']:.4f}")
            print(f"      Min: {row['min']:.4f}, Max: {row['max']:.4f}")
            print(f"      Nulls: {row['null_count']:.0f} ({row['null_pct']:.2f}%)")
            print(f"      Zeros: {row['zeros']:.0f} ({row['zeros_pct']:.2f}%)")
            print(f"      Skewness: {row['skewness']:.4f}")

    # 5. Categorical columns analysis
    if categorical_cols:
        print("\n5️⃣  CATEGORICAL COLUMNS ANALYSIS")
        for col in categorical_cols:
            unique_count = df[col].nunique()
            null_count = df[col].isnull().sum()
            print(f"   • {col:30s}: {unique_count:6,} unique values, {null_count:6,} nulls")
            if unique_count <= 20:
                value_counts = df[col].value_counts().head(10)
                print(f"     Top values: {dict(value_counts)}")

    # 6. Data Quality Checks
    print("\n6️⃣  DATA QUALITY CHECKS")

    issues = []

    # Check for infinite values
    inf_cols = []
    for col in numeric_cols:
        if np.isinf(df[col]).any():
            inf_cols.append(col)
    if inf_cols:
        issues.append(f"Infinite values found in: {inf_cols}")
    else:
        print("   ✅ No infinite values")

    # Check for constant columns (zero variance)
    constant_cols = []
    for col in numeric_cols:
        if df[col].std() == 0:
            constant_cols.append(col)
    if constant_cols:
        issues.append(f"Constant columns (zero variance): {constant_cols}")
    else:
        print("   ✅ No constant columns")

    # Check for very high correlation (potential duplicates)
    if len(numeric_cols) > 1:
        corr_matrix = df[numeric_cols].corr().abs()
        high_corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i + 1, len(corr_matrix.columns)):
                if corr_matrix.iloc[i, j] > 0.99:
                    high_corr_pairs.append((corr_matrix.columns[i], corr_matrix.columns[j]))
        if high_corr_pairs:
            issues.append(f"Very high correlation (>0.99) pairs: {len(high_corr_pairs)}")
        else:
            print("   ✅ No highly correlated duplicate columns")

    if issues:
        print("   ⚠️  Issues found:")
        for issue in issues:
            print(f"      • {issue}")
    else:
        print("   ✅ All quality checks passed!")

    print("\n" + "=" * 70)
    print("✅ REPORT GENERATION COMPLETE")
    print("=" * 70 + "\n")

    return stats_df


def main():
    """
    Main function to test and validate the preprocessing pipeline.
    Generates comprehensive reports and saves processed data as CSV.
    """
    import yaml
    import os

    print("=" * 70)
    print("🧪 PREPROCESSOR TESTING & VALIDATION")
    print("=" * 70)

    # Load config
    config_path = 'config/config_m5.yaml'
    print(f"\n📁 Loading config from: {config_path}")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Run preprocessing
    print("\n🔄 Running preprocessing pipeline...")
    df_processed, encoders, sales_before_log = load_and_preprocess_daily(config)

    # Extract sales after log transformation
    sales_after_log = df_processed['sales'].values

    # Create temporary DataFrames for log analysis
    # sales_before_log is a pandas Series, convert to array if needed
    if isinstance(sales_before_log, pd.Series):
        sales_before_log_values = sales_before_log.values
    else:
        sales_before_log_values = sales_before_log

    df_before_log = pd.DataFrame({'sales': sales_before_log_values})
    df_after_log = pd.DataFrame({'sales': sales_after_log})

    # Analyze log transformation
    log_stats = analyze_log_transformation(df_before_log, df_after_log, 'sales')

    # Generate comprehensive report
    stats_df = generate_comprehensive_report(df_processed, output_dir='data')

    # Save processed data as CSV (sample for inspection)
    csv_path = os.path.join('data', 'processed_data_sample.csv')
    print(f"\n💾 Saving processed data sample to CSV: {csv_path}")

    # Save a sample (first 100k rows) to CSV for inspection
    sample_size = min(100000, len(df_processed))
    df_sample = df_processed.head(sample_size).copy()

    # Convert date to string for CSV compatibility
    if 'date' in df_sample.columns:
        df_sample['date'] = df_sample['date'].astype(str)

    df_sample.to_csv(csv_path, index=False)
    print(f"   ✅ Saved {sample_size:,} rows to CSV")

    # Save full processed data info
    info_path = os.path.join('data', 'processed_data_info.txt')
    total_cols = df_processed.shape[1]
    numeric_cols_info = df_processed.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols_info = df_processed.select_dtypes(exclude=[np.number]).columns.tolist()

    with open(info_path, 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("PROCESSED DATA INFORMATION\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Shape: {df_processed.shape[0]:,} rows × {total_cols} columns\n")
        f.write(f"Total columns: {total_cols}\n")
        f.write(f"Memory usage: {df_processed.memory_usage(deep=True).sum() / 1024 ** 2:.2f} MB\n")
        f.write(f"Unique IDs: {df_processed['id'].nunique():,}\n\n")
        f.write("COLUMN BREAKDOWN:\n")
        f.write(f"  • Numeric columns: {len(numeric_cols_info)}\n")
        f.write(f"  • Categorical columns: {len(categorical_cols_info)}\n\n")
        f.write("=" * 70 + "\n")
        f.write("ALL COLUMNS:\n")
        f.write("-" * 70 + "\n")
        for i, col in enumerate(df_processed.columns, 1):
            dtype = df_processed[col].dtype
            nulls = df_processed[col].isnull().sum()
            null_pct = 100 * nulls / len(df_processed)
            col_type = "numeric" if col in numeric_cols_info else "categorical"
            f.write(f"{i:3d}. {col:35s} | {str(dtype):15s} | {col_type:12s} | Nulls: {nulls:6,} ({null_pct:5.2f}%)\n")
        f.write("\n" + "=" * 70 + "\n")

    print(f"   ✅ Saved data info to: {info_path}")

    # Final summary
    print("\n" + "=" * 70)
    print("✅ PREPROCESSOR TESTING COMPLETE")
    print("=" * 70)
    print("\n📁 Generated Files:")
    print(f"   1. {csv_path} - Processed data sample (CSV)")
    print(f"   2. {os.path.join('data', 'processed_data_statistics.csv')} - Column statistics")
    print(f"   3. {info_path} - Data information")
    print(f"   4. {config['output']['processed_data_path']} - Full processed data (pickle)")
    print("\n" + "=" * 70 + "\n")


if __name__ == "__main__":
    main()
