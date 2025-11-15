# ML-Deploy Testing Guide

This guide covers all testing procedures for the ML-Deploy framework.

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Quick Start](#quick-start)
3. [Unit Tests](#unit-tests)
4. [Integration Tests](#integration-tests)
5. [Load Testing](#load-testing)
6. [Manual Testing](#manual-testing)
7. [CI/CD Integration](#cicd-integration)

## Prerequisites

### Install Dependencies

```bash
# Install core dependencies
pip install -e .

# Install development dependencies
pip install -e ".[dev]"

# Or install everything including ML frameworks
pip install -e ".[all,dev]"
```

### Start Test Environment

```bash
# Start all services with Docker Compose
docker-compose up -d

# Wait for services to be healthy
docker-compose ps

# Check API health
curl http://localhost:8000/health
```

## Quick Start

### Run All Tests

```bash
# Run all unit tests
pytest tests/unit/ -v

# Run with coverage report
pytest tests/unit/ --cov=mldeploy --cov-report=html

# View coverage report
open htmlcov/index.html  # macOS
xdg-open htmlcov/index.html  # Linux
```

### Run Specific Tests

```bash
# Run specific test file
pytest tests/unit/test_model_loader.py -v

# Run specific test class
pytest tests/unit/test_model_loader.py::TestModelLoader -v

# Run specific test method
pytest tests/unit/test_model_loader.py::TestModelLoader::test_init -v
```

## Unit Tests

Unit tests focus on individual components in isolation.

### Model Loader Tests

```bash
pytest tests/unit/test_model_loader.py -v
```

**Coverage:**
- Model loading for different frameworks
- Prediction functionality
- Model caching
- Error handling

### Registry Tests

```bash
pytest tests/unit/test_registry.py -v
```

**Coverage:**
- Model registration
- Version management
- Metadata storage
- Search functionality

### Running Unit Tests with Markers

```bash
# Run only unit tests
pytest -m unit -v

# Run except slow tests
pytest -m "not slow" -v
```

## Integration Tests

Integration tests verify components working together.

### Setup

```bash
# Ensure services are running
docker-compose up -d

# Wait for initialization
sleep 10

# Check service health
curl http://localhost:8000/health
```

### API Integration Tests

```bash
pytest tests/integration/test_api.py -v
```

**Test Scenarios:**
1. Model registration via API
2. Model loading via API
3. Prediction via API
4. Error handling
5. Concurrent requests

### End-to-End Workflow Test

```bash
# Run complete workflow test
pytest tests/integration/test_workflow.py -v
```

**Workflow:**
1. Register model
2. Load model
3. Make predictions
4. Update metrics
5. Deploy new version
6. Rollback if needed

## Load Testing

Load testing uses Locust to simulate high traffic.

### Install Locust

```bash
pip install locust
```

### Run Load Test

```bash
# Navigate to load test directory
cd tests/load

# Start Locust
locust -f load_test.py --host=http://localhost:8000
```

### Access Locust UI

Open http://localhost:8089 in your browser.

**Recommended Settings:**
- Number of users: 100
- Spawn rate: 10 users/second
- Host: http://localhost:8000

### Load Test Scenarios

1. **Prediction Load Test**
   - Simulates concurrent prediction requests
   - Tests model inference under load
   - Measures latency distribution

2. **Model Management Load Test**
   - Tests model loading/unloading
   - Validates concurrent model operations
   - Checks resource management

### Interpreting Results

Key metrics to monitor:
- **RPS (Requests per second)**: Target > 100 RPS
- **Median latency**: Target < 50ms
- **P95 latency**: Target < 100ms
- **P99 latency**: Target < 200ms
- **Failure rate**: Target < 0.1%

## Manual Testing

### 1. Test Model Registration

```bash
# Register a scikit-learn model
curl -X POST "http://localhost:8000/models/register" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "test_model",
    "version": "v1.0",
    "framework": "sklearn",
    "model_path": "/tmp/model.pkl",
    "description": "Test model"
  }'
```

Expected response:
```json
{
  "message": "Model registered successfully",
  "model_id": "test_model:v1.0"
}
```

### 2. Test Model Loading

```bash
curl -X POST "http://localhost:8000/models/load?name=test_model&version=v1.0"
```

Expected response:
```json
{
  "message": "Model loaded successfully",
  "model_id": "test_model:v1.0"
}
```

### 3. Test Prediction

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "model_name": "test_model",
    "model_version": "v1.0",
    "inputs": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
  }'
```

Expected response:
```json
{
  "predictions": [[...], [...]],
  "model_id": "test_model:v1.0",
  "latency_ms": 12.34
}
```

### 4. Test Metrics

```bash
curl http://localhost:8000/metrics
```

Should return Prometheus-formatted metrics.

### 5. Test Health Check

```bash
curl http://localhost:8000/health
```

Expected response:
```json
{
  "status": "healthy",
  "version": "0.1.0",
  "models_loaded": 1
}
```

## Example Workflows

### Complete TensorFlow Workflow

```bash
# 1. Start services
docker-compose up -d

# 2. Run TensorFlow example
python examples/deploy_tensorflow.py

# 3. Verify deployment
curl http://localhost:8000/models

# 4. Check metrics
curl http://localhost:8000/metrics
```

### Complete PyTorch Workflow

```bash
# 1. Start services
docker-compose up -d

# 2. Run PyTorch example
python examples/deploy_pytorch.py

# 3. Run predictions
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "model_name": "mnist_classifier",
    "model_version": "v1",
    "inputs": [[0.1, 0.2, ...]]
  }'
```

### A/B Testing Workflow

```bash
# 1. Run A/B test setup example
python examples/ab_test_setup.py

# 2. Monitor metrics for both variants
curl http://localhost:8000/metrics | grep mldeploy_predictions

# 3. Analyze results and make decision
```

## CI/CD Integration

### GitHub Actions Example

```yaml
name: Tests

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    
    steps:
    - uses: actions/checkout@v2
    
    - name: Set up Python
      uses: actions/setup-python@v2
      with:
        python-version: '3.9'
    
    - name: Install dependencies
      run: |
        pip install -e ".[dev]"
    
    - name: Run unit tests
      run: |
        pytest tests/unit/ -v --cov=mldeploy --cov-report=xml
    
    - name: Upload coverage
      uses: codecov/codecov-action@v2
```

### Pre-commit Hooks

```yaml
# .pre-commit-config.yaml
repos:
  - repo: https://github.com/psf/black
    rev: 23.12.0
    hooks:
      - id: black
  
  - repo: https://github.com/pycqa/flake8
    rev: 6.1.0
    hooks:
      - id: flake8
  
  - repo: local
    hooks:
      - id: pytest
        name: pytest
        entry: pytest tests/unit/
        language: system
        pass_filenames: false
```

## Troubleshooting

### Common Issues

#### 1. Tests Fail with "Connection Refused"

**Problem:** Services not running

**Solution:**
```bash
docker-compose up -d
sleep 10  # Wait for services to start
pytest tests/
```

#### 2. Import Errors

**Problem:** Package not installed

**Solution:**
```bash
pip install -e .
```

#### 3. ML Framework Not Found

**Problem:** ML framework not installed

**Solution:**
```bash
# For TensorFlow
pip install tensorflow

# For PyTorch
pip install torch

# For ONNX
pip install onnxruntime
```

#### 4. Port Already in Use

**Problem:** Port 8000 already bound

**Solution:**
```bash
# Stop conflicting service
docker-compose down

# Or use different port
docker-compose up -d --scale api=0
API_PORT=8001 uvicorn mldeploy.server.api:app
```

## Best Practices

### Writing Tests

1. **Use fixtures** for common setup
2. **Test edge cases** and error conditions
3. **Keep tests independent** - no shared state
4. **Use descriptive names** - test_should_do_x_when_y
5. **Add docstrings** to explain complex tests

### Test Organization

```
tests/
├── unit/               # Fast, isolated tests
├── integration/        # Component interaction tests
├── load/               # Performance tests
└── conftest.py         # Shared fixtures
```

### Coverage Goals

- **Overall coverage**: > 80%
- **Critical paths**: 100%
- **New code**: > 90%

### Performance Benchmarks

Run benchmarks before and after changes:

```bash
pytest tests/unit/ --benchmark-only
```

## Continuous Improvement

### Adding New Tests

1. Identify untested code paths
2. Write test case
3. Verify it fails initially
4. Implement fix
5. Verify test passes
6. Check coverage improved

### Reviewing Test Quality

```bash
# Check test coverage
pytest --cov=mldeploy --cov-report=term-missing

# Identify slow tests
pytest --durations=10

# Check test dependencies
pytest --collect-only
```

## Resources

- [pytest Documentation](https://docs.pytest.org/)
- [Locust Documentation](https://docs.locust.io/)
- [FastAPI Testing](https://fastapi.tiangolo.com/tutorial/testing/)
- [Coverage.py](https://coverage.readthedocs.io/)

## Support

For testing issues:
1. Check this guide
2. Review test logs
3. Check Docker logs: `docker-compose logs`
4. Open an issue on GitHub

---

Happy Testing! 🧪
