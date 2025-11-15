"""Unit tests for ModelLoader."""

import pytest
import numpy as np
import tempfile
import os
from pathlib import Path

from mldeploy.models.loader import ModelLoader, ModelFramework


class TestModelLoader:
    """Test cases for ModelLoader class."""
    
    @pytest.fixture
    def model_loader(self):
        """Create a ModelLoader instance for testing."""
        temp_dir = tempfile.mkdtemp()
        return ModelLoader(cache_dir=temp_dir)
    
    @pytest.fixture
    def sample_sklearn_model(self):
        """Create a sample scikit-learn model."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.datasets import load_iris
        import joblib
        
        # Train a simple model
        iris = load_iris()
        model = LogisticRegression(max_iter=200)
        model.fit(iris.data, iris.target)
        
        # Save to temp file
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.pkl')
        joblib.dump(model, temp_file.name)
        temp_file.close()
        
        yield temp_file.name, iris.data[:5]
        
        # Cleanup
        os.unlink(temp_file.name)
    
    def test_init(self, model_loader):
        """Test ModelLoader initialization."""
        assert model_loader is not None
        assert model_loader.cache_dir.exists()
        assert isinstance(model_loader._loaded_models, dict)
        assert len(model_loader._loaded_models) == 0
    
    def test_load_sklearn_model(self, model_loader, sample_sklearn_model):
        """Test loading a scikit-learn model."""
        model_path, sample_data = sample_sklearn_model
        
        # Load model
        model = model_loader.load_model(
            model_path=model_path,
            framework=ModelFramework.SKLEARN,
            model_id="test_model"
        )
        
        assert model is not None
        assert "test_model" in model_loader.list_loaded_models()
    
    def test_predict_sklearn(self, model_loader, sample_sklearn_model):
        """Test prediction with scikit-learn model."""
        model_path, sample_data = sample_sklearn_model
        
        # Load and predict
        model_loader.load_model(
            model_path=model_path,
            framework=ModelFramework.SKLEARN,
            model_id="test_model"
        )
        
        predictions = model_loader.predict(
            model_id="test_model",
            input_data=sample_data,
            framework=ModelFramework.SKLEARN
        )
        
        assert predictions is not None
        assert len(predictions) == len(sample_data)
        assert isinstance(predictions, np.ndarray)
    
    def test_model_caching(self, model_loader, sample_sklearn_model):
        """Test that models are cached in memory."""
        model_path, sample_data = sample_sklearn_model
        
        # Load model twice
        model1 = model_loader.load_model(
            model_path=model_path,
            framework=ModelFramework.SKLEARN,
            model_id="test_model"
        )
        
        model2 = model_loader.load_model(
            model_path=model_path,
            framework=ModelFramework.SKLEARN,
            model_id="test_model"
        )
        
        # Should return same instance
        assert model1 is model2
    
    def test_unload_model(self, model_loader, sample_sklearn_model):
        """Test unloading a model from memory."""
        model_path, sample_data = sample_sklearn_model
        
        # Load model
        model_loader.load_model(
            model_path=model_path,
            framework=ModelFramework.SKLEARN,
            model_id="test_model"
        )
        
        assert "test_model" in model_loader.list_loaded_models()
        
        # Unload model
        model_loader.unload_model("test_model")
        
        assert "test_model" not in model_loader.list_loaded_models()
    
    def test_list_loaded_models(self, model_loader, sample_sklearn_model):
        """Test listing loaded models."""
        model_path, sample_data = sample_sklearn_model
        
        # Initially empty
        assert len(model_loader.list_loaded_models()) == 0
        
        # Load a model
        model_loader.load_model(
            model_path=model_path,
            framework=ModelFramework.SKLEARN,
            model_id="model1"
        )
        
        assert len(model_loader.list_loaded_models()) == 1
        assert "model1" in model_loader.list_loaded_models()
    
    def test_predict_unloaded_model(self, model_loader):
        """Test that prediction fails for unloaded model."""
        with pytest.raises(ValueError, match="Model .* not loaded"):
            model_loader.predict(
                model_id="nonexistent_model",
                input_data=np.array([[1, 2, 3]]),
                framework=ModelFramework.SKLEARN
            )
    
    def test_unsupported_framework(self, model_loader):
        """Test handling of unsupported framework."""
        with pytest.raises(ValueError, match="Unsupported framework"):
            model_loader.load_model(
                model_path="/fake/path",
                framework="unsupported_framework",
                model_id="test"
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
