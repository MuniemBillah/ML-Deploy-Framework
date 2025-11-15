"""A/B testing framework for model experimentation."""

import logging
import hashlib
import random
from typing import Dict, List, Optional
from dataclasses import dataclass
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class ABExperiment:
    """A/B test experiment configuration."""
    experiment_id: str
    name: str
    variants: Dict[str, float]  # variant_name -> traffic_percentage
    model_mapping: Dict[str, str]  # variant_name -> model_id
    created_at: str
    enabled: bool = True
    
    def __post_init__(self):
        """Validate experiment configuration."""
        # Check that traffic percentages sum to 100
        total = sum(self.variants.values())
        if not (99.9 <= total <= 100.1):  # Allow for floating point errors
            raise ValueError(f"Traffic percentages must sum to 100, got {total}")


class ABTestSplitter:
    """Traffic splitter for A/B testing."""
    
    def __init__(self):
        self._experiments: Dict[str, ABExperiment] = {}
        logger.info("A/B test splitter initialized")
    
    def create_experiment(
        self,
        name: str,
        variants: Dict[str, float],
        model_mapping: Dict[str, str]
    ) -> ABExperiment:
        """Create a new A/B test experiment.
        
        Args:
            name: Experiment name
            variants: Variant names and their traffic percentages
            model_mapping: Mapping of variant names to model IDs
            
        Returns:
            ABExperiment object
        """
        experiment_id = hashlib.md5(
            f"{name}_{datetime.utcnow().isoformat()}".encode()
        ).hexdigest()[:8]
        
        experiment = ABExperiment(
            experiment_id=experiment_id,
            name=name,
            variants=variants,
            model_mapping=model_mapping,
            created_at=datetime.utcnow().isoformat()
        )
        
        self._experiments[experiment_id] = experiment
        logger.info(f"Created experiment {experiment_id}: {name}")
        
        return experiment
    
    def get_variant(
        self,
        experiment_id: str,
        user_id: Optional[str] = None,
        random_split: bool = False
    ) -> str:
        """Get variant for a user in an experiment.
        
        Args:
            experiment_id: Experiment identifier
            user_id: User identifier (for consistent assignment)
            random_split: Use random assignment instead of hash-based
            
        Returns:
            Variant name
        """
        experiment = self._experiments.get(experiment_id)
        if not experiment:
            raise ValueError(f"Experiment {experiment_id} not found")
        
        if not experiment.enabled:
            # Return default variant (first one)
            return list(experiment.variants.keys())[0]
        
        # Determine assignment value (0-100)
        if random_split or user_id is None:
            assignment_value = random.random() * 100
        else:
            # Use hash for consistent assignment
            hash_value = hashlib.md5(
                f"{experiment_id}_{user_id}".encode()
            ).hexdigest()
            assignment_value = int(hash_value[:8], 16) % 100
        
        # Assign to variant based on traffic split
        cumulative = 0
        for variant, percentage in experiment.variants.items():
            cumulative += percentage
            if assignment_value < cumulative:
                return variant
        
        # Fallback to last variant
        return list(experiment.variants.keys())[-1]
    
    def get_model_for_user(
        self,
        experiment_id: str,
        user_id: Optional[str] = None
    ) -> str:
        """Get model ID for a user based on experiment assignment.
        
        Args:
            experiment_id: Experiment identifier
            user_id: User identifier
            
        Returns:
            Model ID to use
        """
        variant = self.get_variant(experiment_id, user_id)
        experiment = self._experiments[experiment_id]
        return experiment.model_mapping[variant]
    
    def enable_experiment(self, experiment_id: str) -> None:
        """Enable an experiment."""
        if experiment_id not in self._experiments:
            raise ValueError(f"Experiment {experiment_id} not found")
        
        self._experiments[experiment_id].enabled = True
        logger.info(f"Enabled experiment {experiment_id}")
    
    def disable_experiment(self, experiment_id: str) -> None:
        """Disable an experiment."""
        if experiment_id not in self._experiments:
            raise ValueError(f"Experiment {experiment_id} not found")
        
        self._experiments[experiment_id].enabled = False
        logger.info(f"Disabled experiment {experiment_id}")
    
    def update_traffic_split(
        self,
        experiment_id: str,
        variants: Dict[str, float]
    ) -> None:
        """Update traffic split for an experiment.
        
        Args:
            experiment_id: Experiment identifier
            variants: New traffic percentages
        """
        if experiment_id not in self._experiments:
            raise ValueError(f"Experiment {experiment_id} not found")
        
        # Validate percentages
        total = sum(variants.values())
        if not (99.9 <= total <= 100.1):
            raise ValueError(f"Traffic percentages must sum to 100, got {total}")
        
        self._experiments[experiment_id].variants = variants
        logger.info(f"Updated traffic split for experiment {experiment_id}")
    
    def list_experiments(self) -> List[ABExperiment]:
        """List all experiments."""
        return list(self._experiments.values())
    
    def get_experiment(self, experiment_id: str) -> Optional[ABExperiment]:
        """Get experiment by ID."""
        return self._experiments.get(experiment_id)
    
    def delete_experiment(self, experiment_id: str) -> None:
        """Delete an experiment."""
        if experiment_id in self._experiments:
            del self._experiments[experiment_id]
            logger.info(f"Deleted experiment {experiment_id}")


class ExperimentMetrics:
    """Track metrics for A/B test experiments."""
    
    def __init__(self):
        self._variant_stats: Dict[str, Dict[str, List[float]]] = {}
    
    def record_prediction(
        self,
        experiment_id: str,
        variant: str,
        latency: float,
        success: bool = True
    ):
        """Record prediction metrics for a variant.
        
        Args:
            experiment_id: Experiment identifier
            variant: Variant name
            latency: Prediction latency in milliseconds
            success: Whether prediction was successful
        """
        key = f"{experiment_id}_{variant}"
        
        if key not in self._variant_stats:
            self._variant_stats[key] = {
                'latencies': [],
                'successes': [],
                'errors': []
            }
        
        self._variant_stats[key]['latencies'].append(latency)
        if success:
            self._variant_stats[key]['successes'].append(1)
        else:
            self._variant_stats[key]['errors'].append(1)
    
    def get_variant_stats(self, experiment_id: str, variant: str) -> dict:
        """Get statistics for a variant.
        
        Args:
            experiment_id: Experiment identifier
            variant: Variant name
            
        Returns:
            Dictionary with variant statistics
        """
        key = f"{experiment_id}_{variant}"
        
        if key not in self._variant_stats:
            return {
                'total_requests': 0,
                'success_rate': 0.0,
                'avg_latency_ms': 0.0,
                'p95_latency_ms': 0.0,
                'p99_latency_ms': 0.0
            }
        
        import numpy as np
        stats = self._variant_stats[key]
        
        total_requests = len(stats['successes']) + len(stats['errors'])
        success_rate = len(stats['successes']) / total_requests if total_requests > 0 else 0
        
        latencies = np.array(stats['latencies'])
        
        return {
            'total_requests': total_requests,
            'success_rate': success_rate,
            'avg_latency_ms': float(np.mean(latencies)) if len(latencies) > 0 else 0.0,
            'p95_latency_ms': float(np.percentile(latencies, 95)) if len(latencies) > 0 else 0.0,
            'p99_latency_ms': float(np.percentile(latencies, 99)) if len(latencies) > 0 else 0.0
        }
    
    def compare_variants(self, experiment_id: str, variants: List[str]) -> dict:
        """Compare statistics across variants.
        
        Args:
            experiment_id: Experiment identifier
            variants: List of variant names to compare
            
        Returns:
            Dictionary with comparison results
        """
        comparison = {}
        for variant in variants:
            comparison[variant] = self.get_variant_stats(experiment_id, variant)
        
        return comparison
