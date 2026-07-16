.PHONY: help install train test lint serve smoke docker-build docker-run deploy-sls deploy-sam clean

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install:  ## Install dev + runtime dependencies
	pip install -r requirements.txt

train:  ## Train the model and write the artifact
	python -m src.train

test:  ## Run the test suite
	pytest

lint:  ## Lint with ruff
	ruff check src tests

serve:  ## Run the local FastAPI server on :8000
	uvicorn src.api:app --reload --port 8000

smoke:  ## Run the offline end-to-end smoke test
	python scripts/smoke_test.py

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
