from snapp_eta.config import load_config
from snapp_eta.train import train

config = load_config("configs/config.yaml")

metrics = train(config)

print("Training completed!")
print("\nMetrics:")

for name, value in metrics.items():
    print(f"{name}: {value}")

print("\nModel and metrics files saved successfully!")