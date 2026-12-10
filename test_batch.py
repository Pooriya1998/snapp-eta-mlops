import pandas as pd

from snapp_eta.config import load_config
from snapp_eta.predict import load_model, predict_eta

config = load_config("configs/config.yaml")

model = load_model(config["artifacts"]["model_path"])

raw = pd.read_csv("data/new_rides.csv")

# پیش‌بینی کل مجموعه
batch_result = predict_eta(
    model,
    raw,
    config["features"]
)

# پیش‌بینی اولین سفر به‌تنهایی
single_result = predict_eta(
    model,
    raw.iloc[[0]],
    config["features"]
)

batch_prediction = batch_result.iloc[0]["eta_minutes"]
single_prediction = single_result.iloc[0]["eta_minutes"]

print("Batch prediction:", batch_prediction)
print("Single prediction:", single_prediction)

assert batch_prediction == single_prediction

print("Batch independence test passed!")