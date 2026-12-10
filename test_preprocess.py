
import pandas as pd

from snapp_eta.config import load_config
from snapp_eta.preprocess import build_features, feature_columns

config = load_config("configs/config.yaml")
feature_cfg = config["features"]

raw = pd.read_csv("data/rides_sample.csv")

original = raw.copy(deep=True)

features = build_features(raw.head(10), feature_cfg)

# Check number of rows
assert len(features) == 10

# Check feature columns and their order
assert features.columns.tolist() == feature_columns(feature_cfg)

# Check number of features
print("Number of features:", len(features.columns))

# Check missing values
print("Missing values:", features.isna().sum().sum())

# Check raw data was not modified
assert raw.equals(original)

print("\nAll preprocessing tests passed!")
print(features.head())


# python test_preprocess.py