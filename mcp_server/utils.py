"""
Utility functions for MCP server.
Reused from predict.py to maintain consistency.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Union, Dict, Any, Optional

def ensure_norm_stats(
    norm_meta: Union[pd.DataFrame, Dict], 
    history_df: pd.DataFrame, 
    norm_cols: list
) -> pd.DataFrame:
    """
    Ensures that the series ID in history_df exists in norm_meta.
    If not, calculates the stats from history_df and appends them.
    """
    if not isinstance(norm_meta, pd.DataFrame):
        return norm_meta

    series_id = history_df['id'].iloc[0]
    
    # 1. Try Exact Match
    if series_id in norm_meta['id'].values:
        return norm_meta
        
    # 2. Try Suffix Swap (Validation <-> Evaluation)
    # This fixes the common mismatch between training metadata and prediction files
    alt_id = None
    if '_validation' in series_id:
        alt_id = series_id.replace('_validation', '_evaluation')
    elif '_evaluation' in series_id:
        alt_id = series_id.replace('_evaluation', '_validation')
        
    if alt_id and alt_id in norm_meta['id'].values:
        print(f"[Utils] Match found via suffix swap: {series_id} -> {alt_id}")
        # We don't need to add it, get_norm_stats handles the lookup
        return norm_meta

    print(f"[Dynamic Normalization] ID {series_id} (and alt {alt_id}) not found. Calculating stats on the fly...")
    
    # 3. Calculate stats for this series (Last Resort)
    new_row = {'id': series_id}
    
    for col in norm_cols:
        if col in history_df.columns:
            col_mean = history_df[col].mean()
            col_std = history_df[col].std()
            
            if pd.isna(col_std) or col_std == 0:
                col_std = 1.0
            if pd.isna(col_mean):
                col_mean = 0.0
                
            new_row[f'{col}_mean'] = col_mean
            new_row[f'{col}_std'] = col_std
        else:
            new_row[f'{col}_mean'] = 0.0
            new_row[f'{col}_std'] = 1.0
            
    # Append to norm_meta
    new_row_df = pd.DataFrame([new_row])
    updated_meta = pd.concat([norm_meta, new_row_df], ignore_index=True)
    
    return updated_meta


def get_norm_stats(norm_meta: Union[pd.DataFrame, Dict], series_id: str, col_name: str) -> Tuple[float, float]:
    """
    Gets normalization statistics for a specific series and column.
    Includes robust lookup for _validation/_evaluation suffix mismatches.
    """
    if isinstance(norm_meta, pd.DataFrame):
        # 1. Try Exact Match
        row = norm_meta[norm_meta['id'] == series_id]
        
        # 2. Try Suffix Swap if exact match fails
        if len(row) == 0:
            if '_validation' in series_id:
                alt_id = series_id.replace('_validation', '_evaluation')
                row = norm_meta[norm_meta['id'] == alt_id]
            elif '_evaluation' in series_id:
                alt_id = series_id.replace('_evaluation', '_validation')
                row = norm_meta[norm_meta['id'] == alt_id]
                
        if len(row) == 0:
            # Fallback
            return 0.0, 1.0
            
        mean_col = f'{col_name}_mean'
        std_col = f'{col_name}_std'
        
        if mean_col not in row.columns or std_col not in row.columns:
            return 0.0, 1.0
            
        mean = row[mean_col].iloc[0]
        std = row[std_col].iloc[0]
        return float(mean), float(std)
    else:
        # Old format: Dict
        if col_name not in norm_meta:
             return 0.0, 1.0
        return norm_meta[col_name]['mean'], norm_meta[col_name]['std']


def denorm(x, mean: float, std: float) -> np.ndarray:
    """Denormalizes data."""
    return x * (std + 1e-8) + mean