"""
Model loading and caching for MCP server.
Loads model and metadata once at startup for efficient inference.
"""

import os
import pickle
import yaml
import torch
from typing import Dict, Any, Optional
from model.time_transformer import EnhancedForecastingModel


class ModelLoader:
    """Singleton model loader with caching."""
    
    _instance = None
    _model = None
    _metadata = None
    _model_config = None
    _data_config = None
    _device = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ModelLoader, cls).__new__(cls)
        return cls._instance
    
    def load_model(
        self,
        model_config_path: str = "config/model_config_enhanced_m5.yaml",
        checkpoint_path: Optional[str] = None,
        metadata_path: Optional[str] = None
    ) -> None:
        """
        Load model and metadata. Caches for subsequent use.
        
        Args:
            model_config_path: Path to model config YAML
            checkpoint_path: Path to model checkpoint (if None, uses config)
            metadata_path: Path to metadata pickle (if None, uses config)
        """
        if self._model is not None:
            # Already loaded
            return
        
        # Load config
        with open(model_config_path, "r") as f:
            self._model_config = yaml.safe_load(f)
        
        # Get paths from config if not provided
        if checkpoint_path is None:
            checkpoint_path = self._model_config["CHECKPOINT_PATH"]
        if metadata_path is None:
            metadata_path = self._model_config["METADATA_PATH"]
        
        # Load metadata
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Metadata not found at {metadata_path}")
        
        print(f"Loading metadata from {metadata_path}...")
        with open(metadata_path, "rb") as f:
            self._metadata = pickle.load(f)
        
        # Determine loss type
        loss_type = self._metadata.get('loss_type', None)
        if loss_type is None:
            use_quantile_legacy = self._metadata.get('use_quantile', False)
            loss_type = 'quantile' if use_quantile_legacy else 'mse'
        loss_type = loss_type.lower() if isinstance(loss_type, str) else 'mse'
        
        self._metadata['loss_type'] = loss_type
        self._data_config = self._metadata.get('data_config', {})
        
        # Load model
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Model checkpoint not found at {checkpoint_path}")
        
        print(f"Loading model from {checkpoint_path}...")
        self._device = torch.device("cpu")  # Always use CPU for MCP server
        model_params = self._metadata["model_params"].copy()
        model_params["device"] = "cpu"
        
        self._model = EnhancedForecastingModel(**model_params).to(self._device)
        self._model.load_state_dict(torch.load(checkpoint_path, map_location=self._device))
        self._model.eval()
        
        print(f"[INFO] Model loaded successfully. Loss type: {loss_type.upper()}")
    
    @property
    def model(self) -> EnhancedForecastingModel:
        """Get loaded model."""
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        return self._model
    
    @property
    def metadata(self) -> Dict[str, Any]:
        """Get model metadata."""
        if self._metadata is None:
            raise RuntimeError("Metadata not loaded. Call load_model() first.")
        return self._metadata
    
    @property
    def model_config(self) -> Dict[str, Any]:
        """Get model configuration."""
        if self._model_config is None:
            raise RuntimeError("Model config not loaded. Call load_model() first.")
        return self._model_config
    
    @property
    def data_config(self) -> Dict[str, Any]:
        """Get data configuration."""
        return self._data_config
    
    @property
    def device(self) -> torch.device:
        """Get device."""
        if self._device is None:
            self._device = torch.device("cpu")
        return self._device
    
    @property
    def loss_type(self) -> str:
        """Get loss type."""
        return self._metadata.get('loss_type', 'mse') if self._metadata else 'mse'
    
    @property
    def use_quantile(self) -> bool:
        """Check if model uses quantile loss."""
        return self.loss_type == 'quantile'


