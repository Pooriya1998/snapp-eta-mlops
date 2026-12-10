"""Train the driver-ETA model; every setting comes from the config.

    python -m snapp_eta.train --config configs/config.yaml
"""
from __future__ import annotations

import argparse

import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from snapp_eta.config import load_config
import json
from pathlib import Path

import joblib
from sklearn.model_selection import train_test_split

from snapp_eta.preprocess import build_features
from snapp_eta.evaluate import compute_metrics



def load_training_rows(path: str, target: str, max_target: float) -> pd.DataFrame:
    """Rows of the training CSV whose target is present and at most ``max_target``,
    in their original order."""

    df = pd.read_csv(path)

    valid_rows = df[target].notna() & (df[target] <= max_target)

    return df.loc[valid_rows].copy()


def build_model(model_cfg: dict, seed: int) -> GradientBoostingRegressor:
    """A GradientBoostingRegressor with the ``model`` section of the config and the seed."""

    return GradientBoostingRegressor(
        n_estimators=model_cfg["n_estimators"],
        learning_rate=model_cfg["learning_rate"],
        max_depth=model_cfg["max_depth"],
        subsample=model_cfg["subsample"],
        random_state=seed
    )


def train(config: dict) -> dict:
    """Split, fit, evaluate; save the model and the metrics JSON; return the metrics."""

    # 1. Read configuration
    seed = config["seed"]
    data_cfg = config["data"]
    feature_cfg = config["features"]
    model_cfg = config["model"]
    artifact_cfg = config["artifacts"]

    # 2. Load valid training data
    df = load_training_rows(
        path=data_cfg["train_path"],
        target=data_cfg["target"],
        max_target=data_cfg["max_target_minutes"],
    )

    # 3. Build features and target
    X = build_features(df, feature_cfg)
    y = df[data_cfg["target"]]

    # 4. Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=data_cfg["test_size"],
        random_state=seed,
    )

    # 5. Build and train model
    model = build_model(model_cfg, seed)
    model.fit(X_train, y_train)

    # 6. Predict test data
    predictions = model.predict(X_test)

    # 7. Calculate metrics
    metrics = compute_metrics(y_test, predictions)

    metrics["n_train"] = int(len(X_train))
    metrics["n_test"] = int(len(X_test))

    # 8. Save model
    model_path = Path(artifact_cfg["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    # 9. Save metrics
    metrics_path = Path(artifact_cfg["metrics_path"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the driver-ETA model.")
    parser.add_argument("--config", required=True, help="path of the YAML config")
    args = parser.parse_args(argv)
    train(load_config(args.config))


if __name__ == "__main__":
    main()
