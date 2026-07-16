# Container-image Lambda (recommended for scikit-learn: the deps exceed the
# 250 MB unzipped limit of zip-based deploys, and images give up to 10 GB).
#
# Build:   docker build -t serverless-ml .
# Test:    docker run --rm -p 9000:8080 serverless-ml
#          curl -s "http://localhost:9000/2015-03-31/functions/function/invocations" \
#            -d '{"body": "{\"instances\": [{\"sepal_length\":5.1,\"sepal_width\":3.5,\"petal_length\":1.4,\"petal_width\":0.2}]}"}'
#
# Base image note: use the AL2023-based image (python:3.12, glibc 2.34). The
# older AL2-based python:3.11 image ships glibc 2.26, but current numpy /
# scikit-learn only publish manylinux_2_28 wheels (glibc >= 2.28). On glibc 2.26
# pip would fall back to building numpy from source — and the Lambda base image
# has no C compiler — so the build fails. AL2023 has prebuilt wheels available.
FROM public.ecr.aws/lambda/python:3.12

# 1. Install runtime dependencies first so Docker can cache this layer.
COPY requirements-lambda.txt .
RUN pip install --no-cache-dir -r requirements-lambda.txt

# 2. Copy the application code.
COPY src/ ${LAMBDA_TASK_ROOT}/src/

# 3. Bake the trained model artifact into the image so the container is
#    self-contained (no S3 round-trip on cold start). MODEL_PATH points the
#    runtime at this baked-in location.
ENV MODEL_PATH=${LAMBDA_TASK_ROOT}/model/model.joblib
RUN python -m src.train --out ${LAMBDA_TASK_ROOT}/model/model.joblib

# 4. The CMD is the fully-qualified handler. lambda_handler routes /health and
#    /predict; swap for src.handler.predict_handler for a single-route function.
CMD ["src.handler.lambda_handler"]
