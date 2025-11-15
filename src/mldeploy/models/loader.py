"""Model loading for multiple ML frameworks."""

import os
import pickle
import logging
from typing import Any, Dict, Optional, Union
from pathlib import Path
from enum import Enum

import numpy as np

logger = logging.getLogger(__name__)


class ModelFramework(str, Enum):
    """Supported ML frameworks."""
    TENSORFLOW = "tensorflow"
    PYTORCH = "pytorch"
    ONNX = "onnx"
    SKLEARN = "sklearn"
    PICKLE = "pickle"


class ModelLoader:
    """Load and manage models from different frameworks."""
    
    def __init__(self, cache_dir: str = "/tmp/models"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._loaded_models: Dict[str, Any] = {}
    
    def load_model(
        self,
        model_path: str,
        framework: ModelFramework,
        model_id: str,
        **kwargs
    ) -> Any:
        """Load a model from the specified framework.
        
        Args:
            model_path: Path to the model file
            framework: ML framework type
            model_id: Unique identifier for the model
            **kwargs: Additional framework-specific arguments
            
        Returns:
            Loaded model object
        """
        if model_id in self._loaded_models:
            logger.info(f"Model {model_id} already loaded, returning cached version")
            return self._loaded_models[model_id]
        
        logger.info(f"Loading model {model_id} from {model_path} using {framework}")
        
        if framework == ModelFramework.TENSORFLOW:
            model = self._load_tensorflow(model_path, **kwargs)
        elif framework == ModelFramework.PYTORCH:
            model = self._load_pytorch(model_path, **kwargs)
        elif framework == ModelFramework.ONNX:
            model = self._load_onnx(model_path, **kwargs)
        elif framework == ModelFramework.SKLEARN:
            model = self._load_sklearn(model_path, **kwargs)
        elif framework == ModelFramework.PICKLE:
            model = self._load_pickle(model_path, **kwargs)
        else:
            raise ValueError(f"Unsupported framework: {framework}")
        
        self._loaded_models[model_id] = model
        logger.info(f"Successfully loaded model {model_id}")
        return model
    
    def _load_tensorflow(self, model_path: str, **kwargs) -> Any:
        """Load TensorFlow model."""
        try:
            import tensorflow as tf
            model = tf.keras.models.load_model(model_path, **kwargs)
            return model
        except ImportError:
            raise ImportError(
                "TensorFlow is not installed. Install with: pip install tensorflow"
            )
    
    def _load_pytorch(self, model_path: str, **kwargs) -> Any:
        """Load PyTorch model."""
        try:
            import torch
            
            # Load model checkpoint
            checkpoint = torch.load(model_path, map_location='cpu', **kwargs)
            
            # If checkpoint contains model state dict
            if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
                # User needs to provide model class
                model_class = kwargs.get('model_class')
                if model_class is None:
                    raise ValueError(
                        "For PyTorch state_dict, provide 'model_class' argument"
                    )
                model = model_class()
                model.load_state_dict(checkpoint['state_dict'])
            else:
                # Assume full model was saved
                model = checkpoint
            
            model.eval()  # Set to evaluation mode
            return model
        except ImportError:
            raise ImportError(
                "PyTorch is not installed. Install with: pip install torch"
            )
    
    def _load_onnx(self, model_path: str, **kwargs) -> Any:
        """Load ONNX model."""
        try:
            import onnxruntime as ort
            
            providers = kwargs.get('providers', ['CPUExecutionProvider'])
            session = ort.InferenceSession(model_path, providers=providers)
            
            return session
        except ImportError:
            raise ImportError(
                "ONNX Runtime is not installed. Install with: pip install onnxruntime"
            )
    
    def _load_sklearn(self, model_path: str, **kwargs) -> Any:
        """Load scikit-learn model."""
        import joblib
        model = joblib.load(model_path)
        return model
    
    def _load_pickle(self, model_path: str, **kwargs) -> Any:
        """Load pickled model."""
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        return model
    
    def predict(
        self,
        model_id: str,
        input_data: Union[np.ndarray, Dict[str, np.ndarray]],
        framework: ModelFramework
    ) -> np.ndarray:
        """Run inference on a loaded model.
        
        Args:
            model_id: Unique identifier for the model
            input_data: Input data for prediction
            framework: ML framework type
            
        Returns:
            Model predictions
        """
        if model_id not in self._loaded_models:
            raise ValueError(f"Model {model_id} not loaded")
        
        model = self._loaded_models[model_id]
        
        if framework == ModelFramework.TENSORFLOW:
            return self._predict_tensorflow(model, input_data)
        elif framework == ModelFramework.PYTORCH:
            return self._predict_pytorch(model, input_data)
        elif framework == ModelFramework.ONNX:
            return self._predict_onnx(model, input_data)
        elif framework in [ModelFramework.SKLEARN, ModelFramework.PICKLE]:
            return self._predict_sklearn(model, input_data)
        else:
            raise ValueError(f"Unsupported framework: {framework}")
    
    def _predict_tensorflow(self, model: Any, input_data: np.ndarray) -> np.ndarray:
        """TensorFlow prediction."""
        predictions = model.predict(input_data)
        return np.array(predictions)
    
    def _predict_pytorch(self, model: Any, input_data: np.ndarray) -> np.ndarray:
        """PyTorch prediction."""
        import torch
        
        with torch.no_grad():
            tensor_input = torch.from_numpy(input_data).float()
            predictions = model(tensor_input)
            return predictions.numpy()
    
    def _predict_onnx(
        self,
        model: Any,
        input_data: Union[np.ndarray, Dict[str, np.ndarray]]
    ) -> np.ndarray:
        """ONNX prediction."""
        # Get input name
        input_name = model.get_inputs()[0].name
        
        # Prepare input
        if isinstance(input_data, dict):
            onnx_input = input_data
        else:
            onnx_input = {input_name: input_data.astype(np.float32)}
        
        # Run inference
        outputs = model.run(None, onnx_input)
        return outputs[0]
    
    def _predict_sklearn(self, model: Any, input_data: np.ndarray) -> np.ndarray:
        """Scikit-learn prediction."""
        predictions = model.predict(input_data)
        return np.array(predictions)
    
    def unload_model(self, model_id: str) -> None:
        """Unload a model from memory."""
        if model_id in self._loaded_models:
            del self._loaded_models[model_id]
            logger.info(f"Unloaded model {model_id}")
    
    def list_loaded_models(self) -> list:
        """List all loaded model IDs."""
        return list(self._loaded_models.keys())
