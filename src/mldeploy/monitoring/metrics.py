"""Prometheus metrics for monitoring."""

import logging
import time
from typing import Optional
from prometheus_client import Counter, Histogram, Gauge, Info

logger = logging.getLogger(__name__)

# Define metrics
REQUEST_COUNT = Counter(
    'mldeploy_requests_total',
    'Total number of requests',
    ['method', 'endpoint', 'status']
)

REQUEST_LATENCY = Histogram(
    'mldeploy_request_latency_seconds',
    'Request latency in seconds',
    ['method', 'endpoint']
)

PREDICTION_COUNT = Counter(
    'mldeploy_predictions_total',
    'Total number of predictions',
    ['model_id', 'status']
)

PREDICTION_LATENCY = Histogram(
    'mldeploy_prediction_latency_seconds',
    'Prediction latency in seconds',
    ['model_id'],
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0]
)

MODELS_LOADED = Gauge(
    'mldeploy_models_loaded',
    'Number of models currently loaded in memory'
)

MODEL_MEMORY_USAGE = Gauge(
    'mldeploy_model_memory_mb',
    'Memory usage per model in MB',
    ['model_id']
)

ACTIVE_REQUESTS = Gauge(
    'mldeploy_active_requests',
    'Number of requests currently being processed'
)

APP_INFO = Info(
    'mldeploy_app',
    'Application information'
)


class MetricsManager:
    """Manager for application metrics."""
    
    def __init__(self):
        """Initialize metrics manager."""
        APP_INFO.info({
            'version': '0.1.0',
            'framework': 'fastapi'
        })
        logger.info("Metrics manager initialized")
    
    def record_request(
        self,
        method: str,
        endpoint: str,
        status: int,
        latency: float
    ):
        """Record HTTP request metrics.
        
        Args:
            method: HTTP method
            endpoint: API endpoint
            status: HTTP status code
            latency: Request latency in seconds
        """
        REQUEST_COUNT.labels(
            method=method,
            endpoint=endpoint,
            status=status
        ).inc()
        
        REQUEST_LATENCY.labels(
            method=method,
            endpoint=endpoint
        ).observe(latency)
    
    def record_prediction(
        self,
        model_id: str,
        latency: float,
        success: bool = True
    ):
        """Record prediction metrics.
        
        Args:
            model_id: Model identifier
            latency: Prediction latency in milliseconds
            success: Whether prediction was successful
        """
        status = "success" if success else "error"
        
        PREDICTION_COUNT.labels(
            model_id=model_id,
            status=status
        ).inc()
        
        # Convert latency from ms to seconds
        PREDICTION_LATENCY.labels(
            model_id=model_id
        ).observe(latency / 1000.0)
    
    def update_models_loaded(self, count: int):
        """Update the number of loaded models.
        
        Args:
            count: Number of models loaded
        """
        MODELS_LOADED.set(count)
    
    def update_model_memory(self, model_id: str, memory_mb: float):
        """Update memory usage for a model.
        
        Args:
            model_id: Model identifier
            memory_mb: Memory usage in MB
        """
        MODEL_MEMORY_USAGE.labels(model_id=model_id).set(memory_mb)
    
    def increment_active_requests(self):
        """Increment active request counter."""
        ACTIVE_REQUESTS.inc()
    
    def decrement_active_requests(self):
        """Decrement active request counter."""
        ACTIVE_REQUESTS.dec()


# Middleware for automatic metrics collection
async def metrics_middleware(request, call_next):
    """Middleware to collect request metrics automatically."""
    start_time = time.perf_counter()
    
    # Increment active requests
    ACTIVE_REQUESTS.inc()
    
    try:
        response = await call_next(request)
        
        # Calculate latency
        latency = time.perf_counter() - start_time
        
        # Record metrics
        REQUEST_COUNT.labels(
            method=request.method,
            endpoint=request.url.path,
            status=response.status_code
        ).inc()
        
        REQUEST_LATENCY.labels(
            method=request.method,
            endpoint=request.url.path
        ).observe(latency)
        
        return response
    
    finally:
        # Decrement active requests
        ACTIVE_REQUESTS.dec()
