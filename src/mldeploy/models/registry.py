"""Model registry for version tracking and lineage."""

import json
import logging
from typing import Dict, List, Optional
from datetime import datetime
from dataclasses import dataclass, asdict
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class ModelMetadata:
    """Metadata for a registered model."""
    model_id: str
    name: str
    version: str
    framework: str
    created_at: str
    model_path: str
    metrics: Dict[str, float]
    tags: Dict[str, str]
    description: Optional[str] = None
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return asdict(self)


class ModelRegistry:
    """Registry for managing model versions and metadata."""
    
    def __init__(self, registry_path: str = "/tmp/model_registry.json"):
        self.registry_path = Path(registry_path)
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self._registry: Dict[str, List[ModelMetadata]] = {}
        self._load_registry()
    
    def _load_registry(self) -> None:
        """Load registry from disk."""
        if self.registry_path.exists():
            try:
                with open(self.registry_path, 'r') as f:
                    data = json.load(f)
                    # Convert dicts back to ModelMetadata objects
                    for name, versions in data.items():
                        self._registry[name] = [
                            ModelMetadata(**v) for v in versions
                        ]
                logger.info("Loaded model registry from disk")
            except Exception as e:
                logger.error(f"Failed to load registry: {e}")
                self._registry = {}
        else:
            logger.info("No existing registry found, starting fresh")
    
    def _save_registry(self) -> None:
        """Save registry to disk."""
        try:
            data = {
                name: [m.to_dict() for m in versions]
                for name, versions in self._registry.items()
            }
            with open(self.registry_path, 'w') as f:
                json.dump(data, f, indent=2)
            logger.info("Saved model registry to disk")
        except Exception as e:
            logger.error(f"Failed to save registry: {e}")
    
    def register_model(
        self,
        name: str,
        version: str,
        framework: str,
        model_path: str,
        metrics: Optional[Dict[str, float]] = None,
        tags: Optional[Dict[str, str]] = None,
        description: Optional[str] = None
    ) -> ModelMetadata:
        """Register a new model version.
        
        Args:
            name: Model name
            version: Model version
            framework: ML framework
            model_path: Path to model files
            metrics: Performance metrics
            tags: Additional tags
            description: Model description
            
        Returns:
            ModelMetadata object
        """
        model_id = f"{name}:{version}"
        
        metadata = ModelMetadata(
            model_id=model_id,
            name=name,
            version=version,
            framework=framework,
            created_at=datetime.utcnow().isoformat(),
            model_path=model_path,
            metrics=metrics or {},
            tags=tags or {},
            description=description
        )
        
        if name not in self._registry:
            self._registry[name] = []
        
        # Check if version already exists
        existing = [m for m in self._registry[name] if m.version == version]
        if existing:
            logger.warning(f"Version {version} already exists for {name}, overwriting")
            self._registry[name] = [
                m for m in self._registry[name] if m.version != version
            ]
        
        self._registry[name].append(metadata)
        self._save_registry()
        
        logger.info(f"Registered model {model_id}")
        return metadata
    
    def get_model(self, name: str, version: Optional[str] = None) -> Optional[ModelMetadata]:
        """Get model metadata.
        
        Args:
            name: Model name
            version: Model version (if None, returns latest)
            
        Returns:
            ModelMetadata or None if not found
        """
        if name not in self._registry:
            return None
        
        versions = self._registry[name]
        if not versions:
            return None
        
        if version is None:
            # Return latest version
            return sorted(versions, key=lambda x: x.created_at, reverse=True)[0]
        
        # Find specific version
        for model in versions:
            if model.version == version:
                return model
        
        return None
    
    def list_models(self, name: Optional[str] = None) -> List[ModelMetadata]:
        """List registered models.
        
        Args:
            name: Optional model name to filter by
            
        Returns:
            List of ModelMetadata
        """
        if name:
            return self._registry.get(name, [])
        
        # Return all models
        all_models = []
        for versions in self._registry.values():
            all_models.extend(versions)
        return all_models
    
    def delete_model(self, name: str, version: Optional[str] = None) -> bool:
        """Delete a model version or all versions.
        
        Args:
            name: Model name
            version: Model version (if None, deletes all versions)
            
        Returns:
            True if deleted, False if not found
        """
        if name not in self._registry:
            return False
        
        if version is None:
            # Delete all versions
            del self._registry[name]
            self._save_registry()
            logger.info(f"Deleted all versions of model {name}")
            return True
        
        # Delete specific version
        original_count = len(self._registry[name])
        self._registry[name] = [
            m for m in self._registry[name] if m.version != version
        ]
        
        if len(self._registry[name]) < original_count:
            if not self._registry[name]:
                del self._registry[name]
            self._save_registry()
            logger.info(f"Deleted model {name}:{version}")
            return True
        
        return False
    
    def update_metrics(
        self,
        name: str,
        version: str,
        metrics: Dict[str, float]
    ) -> bool:
        """Update metrics for a model version.
        
        Args:
            name: Model name
            version: Model version
            metrics: New metrics to add/update
            
        Returns:
            True if updated, False if not found
        """
        model = self.get_model(name, version)
        if not model:
            return False
        
        model.metrics.update(metrics)
        self._save_registry()
        logger.info(f"Updated metrics for {name}:{version}")
        return True
    
    def search_models(
        self,
        framework: Optional[str] = None,
        tags: Optional[Dict[str, str]] = None,
        min_metrics: Optional[Dict[str, float]] = None
    ) -> List[ModelMetadata]:
        """Search models by criteria.
        
        Args:
            framework: Filter by framework
            tags: Filter by tags (all must match)
            min_metrics: Minimum metric values
            
        Returns:
            List of matching ModelMetadata
        """
        all_models = self.list_models()
        results = []
        
        for model in all_models:
            # Filter by framework
            if framework and model.framework != framework:
                continue
            
            # Filter by tags
            if tags:
                if not all(
                    model.tags.get(k) == v for k, v in tags.items()
                ):
                    continue
            
            # Filter by metrics
            if min_metrics:
                if not all(
                    model.metrics.get(k, float('-inf')) >= v
                    for k, v in min_metrics.items()
                ):
                    continue
            
            results.append(model)
        
        return results
