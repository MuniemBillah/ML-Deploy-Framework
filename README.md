# ML-Deploy Framework 🚀

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Production-grade ML deployment framework with Kubernetes support, multi-framework compatibility, and zero-downtime deployments.

## Features

### 🎯 Core Capabilities
- **Multi-Framework Support**: TensorFlow, PyTorch, ONNX, scikit-learn
- **Kubernetes Native**: Helm charts, operators, auto-scaling
- **Zero-Downtime Deployments**: Rolling, blue-green, and canary strategies
- **A/B Testing**: Built-in experimentation framework
- **Model Versioning**: Complete lineage tracking
- **Monitoring**: Prometheus metrics, distributed tracing
- **Performance**: Model optimization, batching, caching

### 📦 Technical Stack
- **Core**: Python 3.9+, FastAPI, Celery
- **ML Frameworks**: TensorFlow, PyTorch, ONNX Runtime
- **Orchestration**: Kubernetes, Helm, Docker
- **Storage**: PostgreSQL, MinIO (S3-compatible)
- **Queue**: RabbitMQ, Redis
- **Monitoring**: Prometheus, Jaeger
- **Testing**: pytest, locust

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/ml-deploy.git
cd ml-deploy

# Install dependencies
pip install -e .

# Or install with all ML frameworks
pip install -e ".[all]"
```

### Docker Compose (Recommended for Development)

```bash
# Start all services
docker-compose up -d

# Check service status
docker-compose ps

# View logs
docker-compose logs -f api

# Stop services
docker-compose down
```

Services will be available at:
- API Server: http://localhost:8000
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000
- RabbitMQ Management: http://localhost:15672
- MinIO Console: http://localhost:9001

### Basic Usage

#### 1. Register a Model

```python
import requests

response = requests.post(
    "http://localhost:8000/models/register",
    params={
        "name": "my_model",
        "version": "v1.0",
        "framework": "sklearn",
        "model_path": "/path/to/model.pkl",
        "description": "My first model"
    }
)
print(response.json())
```

#### 2. Load Model into Memory

```python
response = requests.post(
    "http://localhost:8000/models/load",
    params={
        "name": "my_model",
        "version": "v1.0"
    }
)
print(response.json())
```

#### 3. Make Predictions

```python
response = requests.post(
    "http://localhost:8000/predict",
    json={
        "model_name": "my_model",
        "model_version": "v1.0",
        "inputs": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    }
)
print(response.json())
```

## Deployment Strategies

### Rolling Update

```python
from mldeploy.deployment.strategies import DeploymentManager, DeploymentStrategy

manager = DeploymentManager()

deployment = manager.rolling_update(
    model_id="my_model:v2.0",
    replicas=3,
    max_surge=1,
    max_unavailable=0
)
```

### Blue-Green Deployment

```python
# Deploy to green environment (0% traffic)
deployment = manager.blue_green_deployment(
    model_id="my_model:v2.0",
    replicas=3
)

# After validation, promote to production
manager.promote_blue_green(deployment.deployment_id)
```

### Canary Deployment

```python
# Start with 10% traffic
deployment = manager.canary_deployment(
    model_id="my_model:v2.0",
    replicas=3,
    canary_percentage=10
)

# Gradually increase traffic
manager.increment_canary_traffic(deployment.deployment_id, increment=20)

# Or promote fully
manager.promote_canary(deployment.deployment_id)
```

## A/B Testing

```python
from mldeploy.ab_testing.splitter import ABTestSplitter

splitter = ABTestSplitter()

# Create experiment
experiment = splitter.create_experiment(
    name="model_improvement_test",
    variants={
        "control": 70.0,    # 70% traffic
        "treatment": 30.0   # 30% traffic
    },
    model_mapping={
        "control": "my_model:v1.0",
        "treatment": "my_model:v2.0"
    }
)

# Get model for user
model_id = splitter.get_model_for_user(
    experiment_id=experiment.experiment_id,
    user_id="user123"
)
```

## Kubernetes Deployment

### Using Helm

```bash
# Install chart
helm install mldeploy ./kubernetes/helm/mldeploy \
  --namespace ml-deploy \
  --create-namespace

# Upgrade
helm upgrade mldeploy ./kubernetes/helm/mldeploy \
  --namespace ml-deploy

# Uninstall
helm uninstall mldeploy --namespace ml-deploy
```

### Configuration

Edit `kubernetes/helm/mldeploy/values.yaml`:

```yaml
replicaCount: 3

autoscaling:
  enabled: true
  minReplicas: 2
  maxReplicas: 10
  targetCPUUtilizationPercentage: 70

resources:
  limits:
    cpu: 2000m
    memory: 4Gi
  requests:
    cpu: 500m
    memory: 1Gi
```

## Model Optimization

### Convert to ONNX

```python
from mldeploy.models.optimizer import ModelOptimizer

optimizer = ModelOptimizer()

# Convert PyTorch to ONNX
onnx_path = optimizer.convert_to_onnx(
    model=pytorch_model,
    framework="pytorch",
    output_path="/tmp/model",
    example_input=sample_input
)
```

### Quantization

```python
# Quantize TensorFlow model
optimized_path = optimizer.optimize_tensorflow(
    model=tf_model,
    output_path="/tmp/optimized_model",
    quantization=True
)
```

### Benchmarking

```python
# Benchmark model performance
metrics = optimizer.benchmark_model(
    model=model,
    framework="onnx",
    input_data=sample_data,
    num_iterations=100
)

print(f"Mean latency: {metrics['mean_latency_ms']:.2f}ms")
print(f"P99 latency: {metrics['p99_latency_ms']:.2f}ms")
print(f"Throughput: {metrics['throughput_qps']:.2f} QPS")
```

## Monitoring

### Prometheus Metrics

Available at `http://localhost:8000/metrics`:

- `mldeploy_requests_total`: Total HTTP requests
- `mldeploy_request_latency_seconds`: Request latency
- `mldeploy_predictions_total`: Total predictions
- `mldeploy_prediction_latency_seconds`: Prediction latency
- `mldeploy_models_loaded`: Number of loaded models
- `mldeploy_active_requests`: Active requests

### Grafana Dashboards

Access Grafana at `http://localhost:3000` (admin/admin):

1. Add Prometheus data source: `http://prometheus:9090`
2. Import provided dashboard from `docs/grafana-dashboard.json`

## Examples

Check the `examples/` directory for complete examples:

- `deploy_tensorflow.py`: Deploy TensorFlow models
- `deploy_pytorch.py`: Deploy PyTorch models
- `ab_test_setup.py`: Set up A/B tests

Run an example:

```bash
# Make sure the API is running
docker-compose up -d api

# Run example
python examples/deploy_tensorflow.py
```

## Testing

### Unit Tests

```bash
# Run all tests
pytest tests/unit/ -v

# Run specific test file
pytest tests/unit/test_model_loader.py -v

# Run with coverage
pytest tests/unit/ --cov=mldeploy --cov-report=html
```

### Integration Tests

```bash
# Start test environment
docker-compose up -d

# Run integration tests
pytest tests/integration/ -v
```

### Load Testing

```bash
# Install locust
pip install locust

# Run load test
cd tests/load
locust -f load_test.py --host=http://localhost:8000
```

Access Locust UI at `http://localhost:8089`

## API Reference

### Health Check
```
GET /health
```

### Register Model
```
POST /models/register
```

### Load Model
```
POST /models/load
```

### List Models
```
GET /models
```

### Get Model Info
```
GET /models/{name}/{version}
```

### Predict
```
POST /predict
```

### Metrics
```
GET /metrics
```

## Configuration

Environment variables (see `.env.example`):

```bash
# API Configuration
API_HOST=0.0.0.0
API_PORT=8000
API_WORKERS=4

# Database
DATABASE_URL=postgresql://user:pass@localhost:5432/mldeploy

# Redis
REDIS_URL=redis://localhost:6379/0

# Celery
CELERY_BROKER_URL=amqp://guest:guest@localhost:5672//
CELERY_RESULT_BACKEND=redis://localhost:6379/1

# S3 Storage
S3_ENDPOINT_URL=http://minio:9000
S3_ACCESS_KEY=minioadmin
S3_SECRET_KEY=minioadmin
S3_BUCKET=ml-models

# Monitoring
ENABLE_METRICS=true
ENABLE_TRACING=true
```

## Performance Tips

1. **Use Model Optimization**: Convert models to ONNX for faster inference
2. **Enable Batching**: Process multiple requests together
3. **Configure Auto-scaling**: Scale based on CPU/memory usage
4. **Use Caching**: Cache frequently accessed models in memory
5. **Monitor Metrics**: Track latency and throughput

## Architecture

```
┌─────────────────┐
│   Load Balancer │
└────────┬────────┘
         │
    ┌────┴────┐
    │ Ingress │
    └────┬────┘
         │
┌────────┴────────┐
│  API Servers    │ (Auto-scaled)
│  (FastAPI)      │
└────────┬────────┘
         │
    ┌────┴────┐
    │  Redis  │ (Cache)
    └─────────┘
         │
┌────────┴────────┐
│   PostgreSQL    │ (Metadata)
└─────────────────┘
         │
┌────────┴────────┐
│     MinIO       │ (Model Storage)
└─────────────────┘
         │
┌────────┴────────┐
│   Prometheus    │ (Metrics)
└─────────────────┘
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

MIT License - see LICENSE file for details

## Support

- Documentation: [https://ml-deploy.readthedocs.io](https://ml-deploy.readthedocs.io)
- Issues: [https://github.com/yourusername/ml-deploy/issues](https://github.com/yourusername/ml-deploy/issues)
- Discussions: [https://github.com/yourusername/ml-deploy/discussions](https://github.com/yourusername/ml-deploy/discussions)

## Roadmap

- [ ] Support for additional ML frameworks (XGBoost, LightGBM)
- [ ] Model serving with TensorRT for GPU acceleration
- [ ] Advanced monitoring with Jaeger tracing
- [ ] Model drift detection
- [ ] Automated model retraining pipelines
- [ ] Multi-cloud deployment support

---

Built with ❤️ for production ML deployments
