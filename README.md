# Snapp ETA MLOps

An end-to-end machine learning project for driver ETA prediction. This repository turns a notebook-based workflow into a reusable, configuration-driven Python package for preprocessing, model training, evaluation, and batch inference.

## Highlights

- YAML-based configuration for data, features, model parameters, and artifact paths.
- One shared preprocessing function for training and inference to reduce training-serving skew.
- Reproducible train/test splitting and model fitting through a configured random seed.
- Gradient Boosting regression with configurable hyperparameters.
- Evaluation with MAE, RMSE, and the fraction of predictions within two minutes.
- Batch prediction that preserves input order.
- Docker and Docker Compose support.

## Project structure

```text
.
├── configs/
│   └── config.yaml
├── data/
│   ├── rides_sample.csv
│   └── new_rides.csv
├── notebooks/
│   └── driver_eta.ipynb
├── src/
│   └── snapp_eta/
│       ├── __init__.py
│       ├── config.py
│       ├── preprocess.py
│       ├── train.py
│       ├── evaluate.py
│       └── predict.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

The notebook is retained as project background; the Python package does not depend on it at runtime.

## Requirements

- Python 3.12 (recommended)
- Dependencies in `requirements.txt`

## Local setup

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
$env:PYTHONPATH = "src"
```

### macOS / Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
export PYTHONPATH=src
```

## Train

Run from the repository root:

```bash
python -m snapp_eta.train --config configs/config.yaml
```

The command trains the model, evaluates it on the configured test split, and writes the configured artifacts. With the default configuration, these are:

- `models/eta_model.joblib`
- `reports/metrics.json`

## Batch prediction

Train the model first, then run:

```bash
python -m snapp_eta.predict --config configs/config.yaml --input data/new_rides.csv --output predictions/predictions.csv
```

The output CSV contains `ride_id` and `eta_minutes`, in that order. Predictions are rounded to two decimal places and retain the input row order.

## Docker

Docker Engine/Desktop and the Docker Compose plugin are required.

### Build and train

```bash
docker compose up --build
```

The default Compose command trains the model. The `models/` and `reports/` directories are mounted from the host, so generated artifacts persist outside the container.

### Batch prediction

After training:

```bash
docker compose run --rm snapp-eta python -m snapp_eta.predict --config configs/config.yaml --input data/new_rides.csv --output predictions/predictions.csv
```

The prediction output is persisted in the host `predictions/` directory.

To remove stopped containers and the Compose network:

```bash
docker compose down
```

## Configuration

`configs/config.yaml` groups settings into:

- `seed`: random seed.
- `data`: training CSV, target column, target limit, and test size.
- `features`: clipping limits, missing-value defaults, rush hours, and known categorical values.
- `model`: Gradient Boosting hyperparameters.
- `artifacts`: model and metrics output paths.

The package reads these settings from YAML rather than embedding experiment-specific values in the training and prediction code.

## Metrics

- **MAE:** mean absolute error, measured in minutes.
- **RMSE:** root mean squared error, measured in minutes.
- **within_2_min:** proportion of predictions whose absolute error is no more than two minutes.

The training report also records the number of training and test rows.

## Notes

- Run commands from the repository root so relative paths in the configuration resolve correctly.
- Generated model files, reports, and predictions are intentionally excluded from Git; training recreates them.
- Do not commit credentials, `.env` files, virtual environments, or machine-specific files.
