from snapp_eta.config import load_config
from snapp_eta.train import load_training_rows, build_model

config = load_config("configs/config.yaml")

# Test load_training_rows
df = load_training_rows(
    path=config["data"]["train_path"],
    target=config["data"]["target"],
    max_target=config["data"]["max_target_minutes"]
)

assert df[config["data"]["target"]].notna().all()
assert (
    df[config["data"]["target"]]
    <= config["data"]["max_target_minutes"]
).all()

print("Valid training rows:", len(df))

# Test build_model
model = build_model(
    model_cfg=config["model"],
    seed=config["seed"]
)

print("\nModel parameters:")
print(model.get_params())

assert model.n_estimators == 300
assert model.learning_rate == 0.05
assert model.max_depth == 3
assert model.subsample == 0.8
assert model.random_state == 42

print("\nAll tests passed!")