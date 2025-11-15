"""FastAPI server for ML model serving."""

import logging
from contextlib import asynccontextmanager
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException, Depends, File, UploadFile, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import uvicorn

from mldeploy.config import settings
from mldeploy.models import ModelLoader, ModelRegistry, ModelFramework
from mldeploy.monitoring.metrics import MetricsManager, metrics_middleware
from mldeploy.ab_testing.splitter import ABTestSplitter

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global instances
model_loader: Optional[ModelLoader] = None
model_registry: Optional[ModelRegistry] = None
metrics_manager: Optional[MetricsManager] = None
ab_splitter: Optional[ABTestSplitter] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    global model_loader, model_registry, metrics_manager, ab_splitter
    
    logger.info("Starting ML-Deploy server...")
    
    # Initialize components
    model_loader = ModelLoader(cache_dir=settings.model_cache_dir)
    model_registry = ModelRegistry()
    
    if settings.enable_metrics:
        metrics_manager = MetricsManager()
    
    ab_splitter = ABTestSplitter()
    
    logger.info("ML-Deploy server started successfully")
    
    yield
    
    logger.info("Shutting down ML-Deploy server...")


# Create FastAPI app
app = FastAPI(
    title="ML-Deploy",
    description="Production-grade ML deployment framework",
    version="0.1.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Add metrics middleware
if settings.enable_metrics:
    app.middleware("http")(metrics_middleware)


# Pydantic models
class PredictRequest(BaseModel):
    """Request model for predictions."""
    model_name: str
    model_version: Optional[str] = None
    inputs: List[List[float]]
    
    class Config:
        json_schema_extra = {
            "example": {
                "model_name": "my_model",
                "model_version": "v1",
                "inputs": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
            }
        }


class PredictResponse(BaseModel):
    """Response model for predictions."""
    predictions: List[List[float]]
    model_id: str
    latency_ms: float


class ModelInfo(BaseModel):
    """Model information."""
    model_id: str
    name: str
    version: str
    framework: str
    created_at: str
    metrics: Dict[str, float]
    tags: Dict[str, str]


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    version: str
    models_loaded: int


# Dependency for API key validation
async def verify_api_key(x_api_key: Optional[str] = Header(None)):
    """Verify API key if required."""
    if settings.require_api_key:
        if not x_api_key:
            raise HTTPException(status_code=401, detail="API key required")
        # In production, validate against a database or secret manager
        # For now, we just check if it's provided
    return x_api_key


# Health check endpoint
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        version="0.1.0",
        models_loaded=len(model_loader.list_loaded_models())
    )


# Model endpoints
@app.post("/models/register")
async def register_model(
    name: str,
    version: str,
    framework: str,
    model_path: str,
    description: Optional[str] = None,
    api_key: str = Depends(verify_api_key)
):
    """Register a new model version."""
    try:
        metadata = model_registry.register_model(
            name=name,
            version=version,
            framework=framework,
            model_path=model_path,
            description=description
        )
        return {
            "message": "Model registered successfully",
            "model_id": metadata.model_id
        }
    except Exception as e:
        logger.error(f"Failed to register model: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/models/load")
async def load_model(
    name: str,
    version: Optional[str] = None,
    api_key: str = Depends(verify_api_key)
):
    """Load a model into memory."""
    try:
        # Get model metadata
        metadata = model_registry.get_model(name, version)
        if not metadata:
            raise HTTPException(
                status_code=404,
                detail=f"Model {name}:{version} not found"
            )
        
        # Load the model
        framework = ModelFramework(metadata.framework)
        model_loader.load_model(
            model_path=metadata.model_path,
            framework=framework,
            model_id=metadata.model_id
        )
        
        return {
            "message": "Model loaded successfully",
            "model_id": metadata.model_id
        }
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/models/unload")
async def unload_model(
    model_id: str,
    api_key: str = Depends(verify_api_key)
):
    """Unload a model from memory."""
    try:
        model_loader.unload_model(model_id)
        return {"message": "Model unloaded successfully"}
    except Exception as e:
        logger.error(f"Failed to unload model: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/models", response_model=List[ModelInfo])
async def list_models(
    name: Optional[str] = None,
    framework: Optional[str] = None
):
    """List registered models."""
    try:
        if framework:
            models = model_registry.search_models(framework=framework)
        else:
            models = model_registry.list_models(name=name)
        
        return [
            ModelInfo(
                model_id=m.model_id,
                name=m.name,
                version=m.version,
                framework=m.framework,
                created_at=m.created_at,
                metrics=m.metrics,
                tags=m.tags
            )
            for m in models
        ]
    except Exception as e:
        logger.error(f"Failed to list models: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/models/{name}/{version}", response_model=ModelInfo)
async def get_model_info(name: str, version: str):
    """Get information about a specific model version."""
    metadata = model_registry.get_model(name, version)
    if not metadata:
        raise HTTPException(
            status_code=404,
            detail=f"Model {name}:{version} not found"
        )
    
    return ModelInfo(
        model_id=metadata.model_id,
        name=metadata.name,
        version=metadata.version,
        framework=metadata.framework,
        created_at=metadata.created_at,
        metrics=metadata.metrics,
        tags=metadata.tags
    )


# Prediction endpoint
@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """Run inference on a model."""
    import time
    
    try:
        start_time = time.perf_counter()
        
        # Get model metadata
        metadata = model_registry.get_model(
            request.model_name,
            request.model_version
        )
        if not metadata:
            raise HTTPException(
                status_code=404,
                detail=f"Model {request.model_name}:{request.model_version} not found"
            )
        
        # Load model if not already loaded
        if metadata.model_id not in model_loader.list_loaded_models():
            framework = ModelFramework(metadata.framework)
            model_loader.load_model(
                model_path=metadata.model_path,
                framework=framework,
                model_id=metadata.model_id
            )
        
        # Convert input to numpy array
        input_array = np.array(request.inputs, dtype=np.float32)
        
        # Run prediction
        framework = ModelFramework(metadata.framework)
        predictions = model_loader.predict(
            model_id=metadata.model_id,
            input_data=input_array,
            framework=framework
        )
        
        # Calculate latency
        latency_ms = (time.perf_counter() - start_time) * 1000
        
        # Record metrics
        if metrics_manager:
            metrics_manager.record_prediction(
                model_id=metadata.model_id,
                latency=latency_ms
            )
        
        return PredictResponse(
            predictions=predictions.tolist(),
            model_id=metadata.model_id,
            latency_ms=latency_ms
        )
    
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Metrics endpoint
@app.get("/metrics")
async def get_metrics():
    """Get Prometheus metrics."""
    if not metrics_manager:
        raise HTTPException(status_code=503, detail="Metrics not enabled")
    
    from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
    from fastapi.responses import Response
    
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )


def main():
    """Main entry point."""
    uvicorn.run(
        "mldeploy.server.api:app",
        host=settings.api_host,
        port=settings.api_port,
        workers=settings.api_workers,
        reload=False
    )


if __name__ == "__main__":
    main()
