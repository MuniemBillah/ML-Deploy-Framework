# ML-Deploy Quick Start Guide

Get up and running with ML-Deploy in 5 minutes!

## Prerequisites

- Docker and Docker Compose
- Python 3.9+
- Git

## Step 1: Clone and Setup (1 minute)

```bash
# Navigate to the project directory
cd ml-deploy

# Install the package
pip install -e .

# Optional: Install with ML frameworks
pip install -e ".[all]"
```

## Step 2: Start Services (2 minutes)

```bash
# Start all services
docker-compose up -d

# Wait for services to initialize
sleep 10

# Check health
curl http://localhost:8000/health
```

You should see:
```json
{
  "status": "healthy",
  "version": "0.1.0",
  "models_loaded": 0
}
```

## Step 3: Deploy Your First Model (2 minutes)

### Option A: Use Example Script

```bash
# Run TensorFlow example (auto-creates and deploys model)
python examples/deploy_tensorflow.py
```

### Option B: Manual Steps

```bash
# 1. Register a model
curl -X POST "http://localhost:8000/models/register?name=my_model&version=v1.0&framework=sklearn&model_path=/tmp/model.pkl"

# 2. Load the model
curl -X POST "http://localhost:8000/models/load?name=my_model&version=v1.0"

# 3. Make a prediction
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "model_name": "my_model",
    "model_version": "v1.0",
    "inputs": [[1.0, 2.0, 3.0]]
  }'
```

## Services Running

After `docker-compose up -d`, you'll have:

- **API Server**: http://localhost:8000
  - Docs: http://localhost:8000/docs
  - Health: http://localhost:8000/health
  - Metrics: http://localhost:8000/metrics

- **Prometheus**: http://localhost:9090
  - Query metrics and create dashboards

- **Grafana**: http://localhost:3000
  - Username: admin
  - Password: admin

- **RabbitMQ**: http://localhost:15672
  - Username: guest
  - Password: guest

- **MinIO**: http://localhost:9001
  - Username: minioadmin
  - Password: minioadmin

## Next Steps

### 1. Explore Examples

```bash
# TensorFlow deployment
python examples/deploy_tensorflow.py

# PyTorch deployment
python examples/deploy_pytorch.py

# A/B testing setup
python examples/ab_test_setup.py
```

### 2. Try Different Deployment Strategies

```python
from mldeploy.deployment.strategies import DeploymentManager

manager = DeploymentManager()

# Canary deployment (10% traffic)
deployment = manager.canary_deployment(
    model_id="my_model:v2.0",
    canary_percentage=10
)

# Gradually increase
manager.increment_canary_traffic(deployment.deployment_id, increment=20)
```

### 3. Set Up A/B Testing

```python
from mldeploy.ab_testing.splitter import ABTestSplitter

splitter = ABTestSplitter()

experiment = splitter.create_experiment(
    name="model_test",
    variants={"control": 50.0, "treatment": 50.0},
    model_mapping={
        "control": "my_model:v1.0",
        "treatment": "my_model:v2.0"
    }
)
```

### 4. Monitor Performance

Visit Prometheus at http://localhost:9090 and query:

```promql
# Request rate
rate(mldeploy_requests_total[5m])

# Average latency
rate(mldeploy_prediction_latency_seconds_sum[5m]) / rate(mldeploy_prediction_latency_seconds_count[5m])

# P99 latency
histogram_quantile(0.99, rate(mldeploy_prediction_latency_seconds_bucket[5m]))
```

## Testing

```bash
# Run unit tests
make test

# Run with coverage
make coverage

# Run load test
make load-test
```

## Kubernetes Deployment

```bash
# Deploy to Kubernetes
helm install mldeploy ./kubernetes/helm/mldeploy \
  --namespace ml-deploy \
  --create-namespace

# Check status
kubectl get pods -n ml-deploy

# Port forward to access
kubectl port-forward -n ml-deploy svc/mldeploy 8000:80
```

## Common Commands

```bash
# View logs
docker-compose logs -f api

# Stop services
docker-compose down

# Restart a service
docker-compose restart api

# Scale API servers
docker-compose up -d --scale api=3

# Clean everything
docker-compose down -v
make clean
```

## Troubleshooting

### Services won't start
```bash
# Check Docker is running
docker ps

# Check ports aren't in use
lsof -i :8000
lsof -i :5432
```

### Import errors
```bash
# Reinstall package
pip install -e .
```

### Can't connect to API
```bash
# Check API is running
curl http://localhost:8000/health

# Check logs
docker-compose logs api
```

## Getting Help

- **Documentation**: See [README.md](README.md) for full documentation
- **Testing Guide**: See [TESTING.md](TESTING.md) for testing details
- **Issues**: Open an issue on GitHub
- **Examples**: Check the `examples/` directory

## What's Next?

1. Read the full [README.md](README.md)
2. Check out the [TESTING.md](TESTING.md) guide
3. Explore the `examples/` directory
4. Try deploying to Kubernetes
5. Set up monitoring dashboards
6. Experiment with A/B testing

Happy deploying! 🚀
