"""
MCP tool implementations for M5 forecasting model.
REFACTORED: Now reuses the exact logic from predict.py to ensure identical results.
"""
import os
import json
import pandas as pd
from typing import Dict, Any, List, Optional
from .model_loader import ModelLoader

# IMPORT CORE LOGIC FROM PREDICT.PY
from predict import generate_forecast_core

def get_available_items(
    processed_data_path: str = "data/m5_daily_processed.pkl",
    store_id_encoded: Optional[int] = None,
    item_id_encoded: Optional[int] = None,
    dept_id_encoded: Optional[int] = None,
    cat_id_encoded: Optional[int] = None,
    state_id_encoded: Optional[int] = None,
    sample_size: int = 10
) -> Dict[str, Any]:
    """
    Get summary of available forecasting targets with counts and sample items.
    """
    if not os.path.exists(processed_data_path):
        raise FileNotFoundError(f"Processed data not found at {processed_data_path}")
    
    df = pd.read_pickle(processed_data_path)
    
    if store_id_encoded is not None: df = df[df['store_id_encoded'] == store_id_encoded]
    if item_id_encoded is not None: df = df[df['item_id_encoded'] == item_id_encoded]
    if dept_id_encoded is not None: df = df[df['dept_id_encoded'] == dept_id_encoded]
    if cat_id_encoded is not None: df = df[df['cat_id_encoded'] == cat_id_encoded]
    if state_id_encoded is not None: df = df[df['state_id_encoded'] == state_id_encoded]
    
    if len(df) == 0:
        return {"summary": {}, "sample_items": [], "message": "No items found."}
    
    # Metadata aggregation
    grouped = df.groupby(['store_id_encoded', 'item_id_encoded', 'id']).agg({
        'sales': ['sum', 'count'], 'date': ['min', 'max']
    }).reset_index()
    
    grouped.columns = ['store_id_encoded', 'item_id_encoded', 'series_id', 'total_sales', 'num_days', 'date_start', 'date_end']
    result = grouped.sort_values('total_sales', ascending=False)
    
    sample_items = []
    for _, row in result.head(sample_size).iterrows():
        sample_items.append({
            "store_id_encoded": int(row['store_id_encoded']),
            "item_id_encoded": int(row['item_id_encoded']),
            "series_id": str(row['series_id']),
            "total_sales": float(row['total_sales'])
        })
    
    return {
        "summary": {"total_items": len(result)},
        "sample_items": sample_items
    }


def forecast_and_plot(
    store_id_encoded: int,
    item_id_encoded: int,
    forecast_months: int = 12,
    processed_data_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    Generate forecast using predict.py's exact logic.
    """
    try:
        # 1. Load Model/Data from Server Cache
        loader = ModelLoader()
        if loader.model is None:
            loader.load_model()
            
        model = loader.model
        meta = loader.metadata
        
        # Ensure model config is in meta (shim for predict.py compat)
        if 'model_config' not in meta:
            meta['model_config'] = loader.model_config
            
        # 2. Load DataFrame
        # Use path from arg, or config, or default
        if processed_data_path is None:
            processed_data_path = loader.data_config.get('output', {}).get('processed_data_path', "data/m5_daily_processed.pkl")
            
        if not os.path.exists(processed_data_path):
             # Fallback to hardcoded default if config path fails
             processed_data_path = "data/m5_daily_processed.pkl"

        df = pd.read_pickle(processed_data_path)
        
        # 3. CALL PREDICT.PY CORE LOGIC
        result = generate_forecast_core(
            model=model,
            df=df,
            meta=meta,
            store_id=store_id_encoded,
            item_id=item_id_encoded,
            forecast_months=forecast_months
        )
        
        if result.get("status") == "SUCCESS":
            return {
                "type": "image",
                "data": result["image"],
                "mimeType": "image/png",
                "metadata": {
                    "metrics": result["metrics"],
                    "note": "Generated using predict.py core logic"
                }
            }
        else:
            return {
                "type": "text",
                "text": f"Error in forecast: {result.get('error')}"
            }
            
    except Exception as e:
        import traceback
        return {
            "type": "text",
            "text": f"Server Error: {str(e)}\n{traceback.format_exc()}"
        }