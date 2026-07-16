"""Shared configuration and constants.

Centralising these values keeps the training script, the inference layer, the
Lambda handler, and the tests in agreement about where the model lives and what
its inputs/outputs look like.
"""

from __future__ import annotations

import os
from pathlib import Path

# Repository root (two levels up from this file: src/config.py -> repo root).
ROOT_DIR = Path(__file__).resolve().parent.parent

# Where the serialised model artifact is written and read from.
# Overridable via the MODEL_PATH env var so the Lambda runtime (which unpacks
# the artifact next to the code) and CI can point at a different location.
MODEL_PATH = Path(os.environ.get("MODEL_PATH", ROOT_DIR / "model" / "model.joblib"))

# The Iris feature schema. Order matters: incoming feature vectors are assembled
# in exactly this order before being passed to the model.
FEATURE_NAMES: tuple[str, ...] = (
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
)

# Human-readable class labels, indexed by the model's integer output.
TARGET_NAMES: tuple[str, ...] = ("setosa", "versicolor", "virginica")
