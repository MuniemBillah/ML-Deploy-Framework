"""Unit tests for ModelRegistry."""

import pytest
import tempfile
import os
from datetime import datetime

from mldeploy.models.registry import ModelRegistry, ModelMetadata


class TestModelRegistry:
    """Test cases for ModelRegistry class."""
    
    @pytest.fixture
    def registry(self):
        """Create a ModelRegistry instance for testing."""
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.json')
        temp_file.close()
        
        registry = ModelRegistry(registry_path=temp_file.name)
        
        yield registry
        
        # Cleanup
        if os.path.exists(temp_file.name):
            os.unlink(temp_file.name)
    
    def test_init(self, registry):
        """Test ModelRegistry initialization."""
        assert registry is not None
        assert isinstance(registry._registry, dict)
        assert len(registry._registry) == 0
    
    def test_register_model(self, registry):
        """Test registering a new model."""
        metadata = registry.register_model(
            name="test_model",
            version="v1.0",
            framework="sklearn",
            model_path="/tmp/model.pkl",
            metrics={"accuracy": 0.95},
            tags={"env": "dev"},
            description="Test model"
        )
        
        assert metadata is not None
        assert metadata.name == "test_model"
        assert metadata.version == "v1.0"
        assert metadata.framework == "sklearn"
        assert metadata.metrics["accuracy"] == 0.95
        assert metadata.tags["env"] == "dev"
    
    def test_get_model_latest(self, registry):
        """Test getting the latest model version."""
        # Register multiple versions
        registry.register_model(
            name="test_model",
            version="v1.0",
            framework="sklearn",
            model_path="/tmp/model_v1.pkl"
        )
        
        registry.register_model(
            name="test_model",
            version="v2.0",
            framework="sklearn",
            model_path="/tmp/model_v2.pkl"
        )
        
        # Get latest (should be v2.0)
        latest = registry.get_model("test_model")
        
        assert latest is not None
        assert latest.version == "v2.0"
    
    def test_get_model_specific_version(self, registry):
        """Test getting a specific model version."""
        # Register versions
        registry.register_model(
            name="test_model",
            version="v1.0",
            framework="sklearn",
            model_path="/tmp/model_v1.pkl"
        )
        
        registry.register_model(
            name="test_model",
            version="v2.0",
            framework="sklearn",
            model_path="/tmp/model_v2.pkl"
        )
        
        # Get specific version
        v1 = registry.get_model("test_model", version="v1.0")
        
        assert v1 is not None
        assert v1.version == "v1.0"
        assert v1.model_path == "/tmp/model_v1.pkl"
    
    def test_get_nonexistent_model(self, registry):
        """Test getting a model that doesn't exist."""
        result = registry.get_model("nonexistent_model")
        assert result is None
    
    def test_list_models(self, registry):
        """Test listing all models."""
        # Register models
        registry.register_model(
            name="model1",
            version="v1.0",
            framework="sklearn",
            model_path="/tmp/model1.pkl"
        )
        
        registry.register_model(
            name="model2",
            version="v1.0",
            framework="tensorflow",
            model_path="/tmp/model2"
        )
        
        # List all models
        models = registry.list_models()
        
        assert len(models) == 2
        model_names = [m.name for m in models]
        assert "model1" in model_names
        assert "model2" in model_names
    
    def test_list_models_by_name(self, registry):
        """Test listing models filtered by name."""
        # Register models
        registry.register_model(
            name="model1",
            version="v1.0",
            framework="sklearn",
            model_path="/tmp/model1_v1.pkl"
        )
        
        registry.register_model(
            name="model1",
            version="v2.0",
            framework="sklearn",
            model_path="/tmp/model1_v2.pkl"
        )
        
        registry.register_model(
            name="model2",
            version="v1.0",
            framework="tensorflow",
            model_path="/tmp/model2.pkl"
        )
        
        # List only model1
        models = registry.list_models(name="model1")
        
        assert len(models) == 2
        assert all(m.name == "model1" for m in models)
    
    def test_delete_specific_version(self, registry):
        """Test deleting a specific model version."""
        # Register versions
        registry.register_model(
            name="test_model",
            version="v1.0",
            framework="sklearn",
            model_path="/tmp/model_v1.pkl"
        )
        
        registry.register_model(
            name="test_model",
            version="v2.0",
            framework="sklearn",
            model_path="/tmp/model_v2.pkl"
        )
        
        # Delete v1.0
        result = registry.delete_model("test_model", version="v1.0")
        
        assert result is True
        assert registry.get_model("test_model", version="v1.0") is None
        assert registry.get_model("test_model", version="v2.0") is not None
    
    def test_delete_all_versions(self, registry):
        """Test deleting all versions of a model."""
        # Register versions
        registry.register_model(
            name="test_model",
            version="v1.0",
            framework="sklearn",
            model_path="/tmp/model_v1.pkl"
        )
        
        registry.register_model(
            name="test_model",
            version="v2.0",
            framework="sklearn",
            model_path="/tmp/model_v2.pkl"
        )
        
        # Delete all versions
        result = registry.delete_model("test_model")
        
        assert result is True
        assert registry.get_model("test_model") is None
    
    def test_update_metrics(self, registry):
        """Test updating metrics for a model."""
        # Register model
        registry.register_model(
            name="test_model",
            version="v1.0",
            framework="sklearn",
            model_path="/tmp/model.pkl",
            metrics={"accuracy": 0.90}
        )
        
        # Update metrics
        result = registry.update_metrics(
            name="test_model",
            version="v1.0",
            metrics={"accuracy": 0.95, "f1_score": 0.93}
        )
        
        assert result is True
        
        model = registry.get_model("test_model", version="v1.0")
        assert model.metrics["accuracy"] == 0.95
        assert model.metrics["f1_score"] == 0.93
    
    def test_search_by_framework(self, registry):
        """Test searching models by framework."""
        # Register models
        registry.register_model(
            name="model1",
            version="v1.0",
            framework="sklearn",
            model_path="/tmp/model1.pkl"
        )
        
        registry.register_model(
            name="model2",
            version="v1.0",
            framework="tensorflow",
            model_path="/tmp/model2"
        )
        
        # Search by framework
        sklearn_models = registry.search_models(framework="sklearn")
        
        assert len(sklearn_models) == 1
        assert sklearn_models[0].framework == "sklearn"
    
    def test_search_by_tags(self, registry):
        """Test searching models by tags."""
        # Register models
        registry.register_model(
            name="model1",
            version="v1.0",
            framework="sklearn",
            model_path="/tmp/model1.pkl",
            tags={"env": "prod", "team": "ml"}
        )
        
        registry.register_model(
            name="model2",
            version="v1.0",
            framework="sklearn",
            model_path="/tmp/model2.pkl",
            tags={"env": "dev", "team": "ml"}
        )
        
        # Search by tags
        prod_models = registry.search_models(tags={"env": "prod"})
        
        assert len(prod_models) == 1
        assert prod_models[0].name == "model1"
    
    def test_search_by_min_metrics(self, registry):
        """Test searching models by minimum metrics."""
        # Register models
        registry.register_model(
            name="model1",
            version="v1.0",
            framework="sklearn",
            model_path="/tmp/model1.pkl",
            metrics={"accuracy": 0.95}
        )
        
        registry.register_model(
            name="model2",
            version="v1.0",
            framework="sklearn",
            model_path="/tmp/model2.pkl",
            metrics={"accuracy": 0.85}
        )
        
        # Search by minimum accuracy
        high_acc_models = registry.search_models(min_metrics={"accuracy": 0.90})
        
        assert len(high_acc_models) == 1
        assert high_acc_models[0].name == "model1"
    
    def test_persistence(self):
        """Test that registry persists to disk."""
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.json')
        temp_file.close()
        
        try:
            # Create registry and add model
            registry1 = ModelRegistry(registry_path=temp_file.name)
            registry1.register_model(
                name="test_model",
                version="v1.0",
                framework="sklearn",
                model_path="/tmp/model.pkl"
            )
            
            # Create new registry instance with same path
            registry2 = ModelRegistry(registry_path=temp_file.name)
            
            # Should load from disk
            model = registry2.get_model("test_model", version="v1.0")
            assert model is not None
            assert model.name == "test_model"
        
        finally:
            if os.path.exists(temp_file.name):
                os.unlink(temp_file.name)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
