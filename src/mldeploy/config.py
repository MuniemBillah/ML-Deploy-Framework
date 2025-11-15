"""Configuration management for ML-Deploy."""

from typing import Optional
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings."""
    
    # API Configuration
    api_host: str = Field(default="0.0.0.0", env="API_HOST")
    api_port: int = Field(default=8000, env="API_PORT")
    api_workers: int = Field(default=4, env="API_WORKERS")
    
    # Database Configuration
    database_url: str = Field(
        default="postgresql://mldeploy:mldeploy@localhost:5432/mldeploy",
        env="DATABASE_URL"
    )
    
    # Redis Configuration
    redis_url: str = Field(default="redis://localhost:6379/0", env="REDIS_URL")
    
    # Celery Configuration
    celery_broker_url: str = Field(
        default="amqp://guest:guest@localhost:5672//",
        env="CELERY_BROKER_URL"
    )
    celery_result_backend: str = Field(
        default="redis://localhost:6379/1",
        env="CELERY_RESULT_BACKEND"
    )
    
    # Storage Configuration (S3-compatible)
    s3_endpoint_url: Optional[str] = Field(default=None, env="S3_ENDPOINT_URL")
    s3_access_key: Optional[str] = Field(default=None, env="S3_ACCESS_KEY")
    s3_secret_key: Optional[str] = Field(default=None, env="S3_SECRET_KEY")
    s3_bucket: str = Field(default="ml-models", env="S3_BUCKET")
    
    # Model Configuration
    model_cache_dir: str = Field(default="/tmp/models", env="MODEL_CACHE_DIR")
    max_model_size_mb: int = Field(default=1000, env="MAX_MODEL_SIZE_MB")
    
    # Performance Configuration
    enable_batching: bool = Field(default=True, env="ENABLE_BATCHING")
    batch_max_size: int = Field(default=32, env="BATCH_MAX_SIZE")
    batch_timeout_ms: int = Field(default=100, env="BATCH_TIMEOUT_MS")
    
    # Monitoring Configuration
    enable_metrics: bool = Field(default=True, env="ENABLE_METRICS")
    enable_tracing: bool = Field(default=True, env="ENABLE_TRACING")
    jaeger_endpoint: Optional[str] = Field(default=None, env="JAEGER_ENDPOINT")
    
    # Security
    api_key_header: str = Field(default="X-API-Key", env="API_KEY_HEADER")
    require_api_key: bool = Field(default=False, env="REQUIRE_API_KEY")
    
    # Deployment
    deployment_strategy: str = Field(default="rolling", env="DEPLOYMENT_STRATEGY")
    canary_percentage: int = Field(default=10, env="CANARY_PERCENTAGE")
    
    class Config:
        env_file = ".env"
        case_sensitive = False


# Global settings instance
settings = Settings()
