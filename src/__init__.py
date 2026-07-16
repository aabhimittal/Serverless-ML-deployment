"""Serverless ML deployment package.

Core modules:
    config     - paths and shared constants
    model      - training, persistence, and metadata for the classifier
    inference  - cached model loading + payload validation/prediction
    handler    - AWS Lambda entry point (API Gateway proxy integration)
    api        - FastAPI app for running the same logic locally
    train      - CLI entry point that trains and saves the model artifact
"""

__version__ = "1.0.0"
