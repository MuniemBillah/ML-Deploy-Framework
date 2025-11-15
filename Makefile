.PHONY: help install dev-install test coverage lint format clean docker-up docker-down deploy

help:
	@echo "ML-Deploy - Available commands:"
	@echo ""
	@echo "  make install        Install package"
	@echo "  make dev-install    Install with dev dependencies"
	@echo "  make test           Run tests"
	@echo "  make coverage       Run tests with coverage"
	@echo "  make lint           Run linters"
	@echo "  make format         Format code"
	@echo "  make clean          Clean build artifacts"
	@echo "  make docker-up      Start Docker services"
	@echo "  make docker-down    Stop Docker services"
	@echo "  make deploy         Deploy to Kubernetes"

install:
	pip install -e .

dev-install:
	pip install -e ".[dev]"

test:
	pytest tests/unit/ -v

coverage:
	pytest tests/unit/ --cov=mldeploy --cov-report=html --cov-report=term
	@echo "Coverage report generated in htmlcov/index.html"

lint:
	flake8 src/mldeploy tests
	mypy src/mldeploy --ignore-missing-imports

format:
	black src/mldeploy tests examples
	@echo "Code formatted with black"

clean:
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info
	rm -rf .pytest_cache
	rm -rf .coverage
	rm -rf htmlcov/
	rm -rf .mypy_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

docker-up:
	docker-compose up -d
	@echo "Waiting for services to be ready..."
	@sleep 10
	@docker-compose ps
	@echo ""
	@echo "Services available at:"
	@echo "  API:       http://localhost:8000"
	@echo "  Prometheus: http://localhost:9090"
	@echo "  Grafana:    http://localhost:3000"
	@echo "  RabbitMQ:   http://localhost:15672"

docker-down:
	docker-compose down -v

docker-logs:
	docker-compose logs -f

deploy:
	helm upgrade --install mldeploy ./kubernetes/helm/mldeploy \
		--namespace ml-deploy \
		--create-namespace \
		--wait

deploy-dev:
	helm upgrade --install mldeploy ./kubernetes/helm/mldeploy \
		--namespace ml-deploy-dev \
		--create-namespace \
		--set replicaCount=1 \
		--set autoscaling.enabled=false \
		--wait

examples:
	@echo "Running examples..."
	python examples/deploy_tensorflow.py
	python examples/deploy_pytorch.py

load-test:
	cd tests/load && locust -f load_test.py --host=http://localhost:8000 --headless -u 100 -r 10 --run-time 60s
