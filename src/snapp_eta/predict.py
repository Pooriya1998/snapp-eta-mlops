"""Batch ETA prediction with the model that train.py saved.

    python -m snapp_eta.predict --config configs/config.yaml --input data/new_rides.csv --output predictions.csv
"""
from __future__ import annotations

import argparse

import pandas as pd
import joblib
from pathlib import Path

from snapp_eta.preprocess import build_features

from snapp_eta.config import load_config


def load_model(path: str):
    """The fitted model saved by train.py."""
    return joblib.load(path)


def predict_eta(model, raw: pd.DataFrame, feature_cfg: dict) -> pd.DataFrame:
    """Return ride_id and predicted eta_minutes for every input row."""

    features = build_features(raw, feature_cfg)

    predictions = model.predict(features)

    result = pd.DataFrame({
        "ride_id": raw["ride_id"].to_numpy(),
        "eta_minutes": predictions.round(2),
    })

    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Predict driver ETAs for a CSV of rides.")
    parser.add_argument("--config", required=True, help="path of the YAML config")
    parser.add_argument("--input", required=True, help="CSV of raw rides")
    parser.add_argument("--output", required=True, help="where to write ride_id,eta_minutes")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    model = load_model(config["artifacts"]["model_path"])

    raw = pd.read_csv(args.input)

    predictions = predict_eta(
        model=model,
        raw=raw,
        feature_cfg=config["features"],
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    predictions.to_csv(output_path, index=False)


if __name__ == "__main__":
    main()
