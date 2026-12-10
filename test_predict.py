import pandas as pd

from snapp_eta.config import load_config
from snapp_eta.predict import load_model, predict_eta

config = load_config("configs/config.yaml")

model = load_model(config["artifacts"]["model_path"])

raw = pd.read_csv("data/new_rides.csv")

predictions = predict_eta(
    model=model,
    raw=raw,
    feature_cfg=config["features"],
)

print(predictions.head())

assert list(predictions.columns) == ["ride_id", "eta_minutes"]
assert len(predictions) == len(raw)
assert predictions["ride_id"].equals(raw["ride_id"])
assert predictions["eta_minutes"].notna().all()

print("\nAll prediction tests passed!")