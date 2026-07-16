"""CLI entry point: train the model and write the artifact.

Usage:
    python -m src.train                 # train and save to the default path
    python -m src.train --out model/m.joblib
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import MODEL_PATH
from .model import save, train


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Iris classifier.")
    parser.add_argument(
        "--out",
        type=Path,
        default=MODEL_PATH,
        help=f"Output path for the model artifact (default: {MODEL_PATH}).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data held out for evaluation (default: 0.2).",
    )
    args = parser.parse_args()

    result = train(test_size=args.test_size)
    path = save(result.pipeline, args.out)

    print(
        f"Trained on {result.n_train} samples, evaluated on {result.n_test}.\n"
        f"Hold-out accuracy: {result.accuracy:.3f}\n"
        f"Saved model artifact to: {path}"
    )


if __name__ == "__main__":
    main()
