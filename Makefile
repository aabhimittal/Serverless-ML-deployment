.PHONY: help install train test test-edge lint serve smoke docker-build docker-run deploy-sls deploy-sam clean

# Invoke tools via `python -m` so they always run under the same interpreter that
# has the dependencies installed. A bare `pytest`/`ruff` on PATH can belong to a
# different Python, which produces confusing ModuleNotFoundError failures.
PYTHON ?= python3

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install:  ## Install dev + runtime dependencies
	$(PYTHON) -m pip install -r requirements.txt

train:  ## Train the model and write the artifact
	$(PYTHON) -m src.train

test:  ## Run the test suite
	$(PYTHON) -m pytest

test-edge:  ## Run only the industrial edge-case suites
	$(PYTHON) -m pytest -q tests/test_edge_cases_numeric.py tests/test_edge_cases_payload.py \
		tests/test_drift_and_confidence.py tests/test_registry_concurrency.py \
		tests/test_operations.py tests/test_stress_and_resilience.py

lint:  ## Lint with ruff
	$(PYTHON) -m ruff check src tests scripts

serve:  ## Run the local FastAPI server on :8000
	$(PYTHON) -m uvicorn src.api:app --reload --port 8000

smoke:  ## Run the offline end-to-end smoke test
	$(PYTHON) scripts/smoke_test.py

docker-build:  ## Build the Lambda container image
	docker build -t serverless-ml .

docker-run:  ## Run the Lambda container locally (port 9000)
	docker run --rm -p 9000:8080 serverless-ml

deploy-sls:  ## Deploy with the Serverless Framework
	npx serverless deploy

deploy-sam:  ## Build and deploy with AWS SAM
	sam build && sam deploy --guided

clean:  ## Remove caches and build artifacts
	rm -rf .pytest_cache .ruff_cache .serverless .aws-sam **/__pycache__ model/*.joblib
