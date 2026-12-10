from snapp_eta.evaluate import compute_metrics

y_true = [10, 20, 30, 40]
y_pred = [11, 18, 33, 39]

metrics = compute_metrics(y_true, y_pred)

print("Metrics:")
for name, value in metrics.items():
    print(f"{name}: {value}")

assert abs(metrics["mae"] - 1.75) < 0.0001
assert abs(metrics["rmse"] - (15 / 4) ** 0.5) < 0.0001
assert metrics["within_2_min"] == 0.75

print("\nAll evaluation tests passed!")