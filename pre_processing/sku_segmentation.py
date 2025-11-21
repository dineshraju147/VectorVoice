"""
SKU Segmentation Analysis on M5 Forecasting Dataset

This script performs segmentation analysis on the M5 dataset by:
1. Loading sales_train_validation.csv
2. Calculating sparsity and CV² metrics for the last 52 weeks (365 days)
3. Classifying each item-store combination into one of four segments
4. Saving results to item_segmentation.csv
"""

import pandas as pd
import numpy as np
from pathlib import Path

# Define file paths
DATA_DIR = Path('data')
INPUT_FILE = DATA_DIR / 'sales_train_validation.csv'
OUTPUT_FILE = 'item_segmentation.csv'

# Define analysis window (last 52 weeks = 365 days)
# Columns d_1549 through d_1913 (inclusive)
START_COL = 'd_1549'
END_COL = 'd_1913'
ANALYSIS_DAYS = 365

# Segmentation thresholds
SPARSITY_THRESHOLD = 0.30
CV_SQUARED_THRESHOLD = 0.5


def calculate_sparsity(sales_data):
    """
    Calculate sparsity: percentage of days with zero sales.
    
    Args:
        sales_data: pandas Series or array of sales values for 365 days
        
    Returns:
        float: Sparsity value (0.0 to 1.0)
    """
    zero_days = (sales_data == 0).sum()
    return zero_days / ANALYSIS_DAYS


def calculate_cv_squared(sales_data):
    """
    Calculate squared coefficient of variation (CV²) for non-zero sales only.
    
    Args:
        sales_data: pandas Series or array of sales values for 365 days
        
    Returns:
        float: CV² value (>= 0.0)
    """
    # Filter out zero sales
    non_zero_sales = sales_data[sales_data > 0]
    
    # Handle edge case: if all days have zero sales
    if len(non_zero_sales) == 0:
        return 0.0
    
    # Calculate mean and standard deviation of non-zero sales
    mean_sales = non_zero_sales.mean()
    
    # Handle edge case: if mean is 0 (shouldn't happen with non-zero values, but safety check)
    if mean_sales == 0:
        return 0.0
    
    std_sales = non_zero_sales.std()
    
    # Calculate CV² = (std / mean)²
    cv_squared = (std_sales / mean_sales) ** 2
    
    return cv_squared


def classify_segment(sparsity, cv_squared):
    """
    Classify SKU into one of four segments based on sparsity and CV².
    
    Args:
        sparsity: float, sparsity value (0.0 to 1.0)
        cv_squared: float, CV² value (>= 0.0)
        
    Returns:
        str: Segment name
    """
    if sparsity < SPARSITY_THRESHOLD:
        if cv_squared < CV_SQUARED_THRESHOLD:
            return "Dense-Smooth"
        else:
            return "Dense-Erratic"
    else:
        if cv_squared < CV_SQUARED_THRESHOLD:
            return "Intermittent-Smooth"
        else:
            return "Intermittent-Erratic"


def main():
    """Main execution function."""
    print("=" * 80)
    print("SKU Segmentation Analysis - M5 Forecasting Dataset")
    print("=" * 80)
    print()
    
    # Step 1: Load input data
    print(f"Loading data from {INPUT_FILE}...")
    try:
        df = pd.read_csv(INPUT_FILE)
        print(f"✓ Loaded {len(df):,} rows")
    except FileNotFoundError:
        print(f"✗ Error: File not found at {INPUT_FILE}")
        return
    except Exception as e:
        print(f"✗ Error loading file: {e}")
        return
    
    # Step 2: Extract identifying columns
    id_columns = ['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id']
    
    # Verify all required columns exist
    missing_cols = [col for col in id_columns if col not in df.columns]
    if missing_cols:
        print(f"✗ Error: Missing required columns: {missing_cols}")
        return
    
    # Extract identifying information
    id_data = df[id_columns].copy()
    
    # Step 3: Extract analysis window (last 365 days)
    print(f"Extracting analysis window ({START_COL} to {END_COL})...")
    
    # Generate column names for the analysis window
    analysis_cols = [f'd_{i}' for i in range(1549, 1914)]  # d_1549 to d_1913 inclusive
    
    # Verify columns exist
    missing_analysis_cols = [col for col in analysis_cols if col not in df.columns]
    if missing_analysis_cols:
        print(f"✗ Error: Missing analysis window columns. First missing: {missing_analysis_cols[0] if missing_analysis_cols else 'None'}")
        print(f"Available columns: {[col for col in df.columns if col.startswith('d_')][:5]}...")
        return
    
    # Extract sales data for analysis window
    sales_data = df[analysis_cols].copy()
    print(f"✓ Extracted {len(analysis_cols)} days of sales data")
    
    # Step 4: Calculate metrics for each row
    print("Calculating metrics (sparsity and CV²) for each SKU...")
    
    # Calculate sparsity for each row
    sparsity_values = sales_data.apply(calculate_sparsity, axis=1)
    
    # Calculate CV² for each row
    cv_squared_values = sales_data.apply(calculate_cv_squared, axis=1)
    
    print(f"✓ Calculated metrics for {len(df):,} SKUs")
    
    # Step 5: Classify segments
    print("Classifying segments...")
    segments = [
        classify_segment(sparsity_values.iloc[i], cv_squared_values.iloc[i])
        for i in range(len(df))
    ]
    print(f"✓ Classified all SKUs into segments")
    
    # Step 6: Create output DataFrame
    print("Creating output DataFrame...")
    output_df = id_data.copy()
    output_df['sparsity'] = sparsity_values.values
    output_df['cv_squared'] = cv_squared_values.values
    output_df['segment'] = segments
    
    # Ensure column order matches requirements
    output_df = output_df[['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id', 
                           'sparsity', 'cv_squared', 'segment']]
    
    # Step 7: Save to CSV
    print(f"Saving results to {OUTPUT_FILE}...")
    output_df.to_csv(OUTPUT_FILE, index=False)
    print(f"✓ Saved {len(output_df):,} rows to {OUTPUT_FILE}")
    
    # Step 8: Display results
    print()
    print("=" * 80)
    print("RESULTS - First 20 Rows")
    print("=" * 80)
    print(output_df.head(20).to_string())
    
    print()
    print("=" * 80)
    print("SEGMENT DISTRIBUTION")
    print("=" * 80)
    segment_counts = output_df['segment'].value_counts().sort_index()
    for segment, count in segment_counts.items():
        percentage = (count / len(output_df)) * 100
        print(f"{segment:25s}: {count:6,} ({percentage:5.2f}%)")
    
    print()
    print("=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)
    print(f"Total SKUs analyzed: {len(output_df):,}")
    print(f"Sparsity - Mean: {output_df['sparsity'].mean():.4f}, "
          f"Min: {output_df['sparsity'].min():.4f}, "
          f"Max: {output_df['sparsity'].max():.4f}")
    print(f"CV² - Mean: {output_df['cv_squared'].mean():.4f}, "
          f"Min: {output_df['cv_squared'].min():.4f}, "
          f"Max: {output_df['cv_squared'].max():.4f}")
    print()
    print("=" * 80)
    print("Analysis complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()

