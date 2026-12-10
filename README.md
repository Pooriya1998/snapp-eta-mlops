# snapp-eta

Driver ETA of the Snapp ride-hailing team: the minutes until the assigned driver
reaches the passenger. The logic still lives in `notebooks/driver_eta.ipynb`;
this repository turns it into the `snapp_eta` package.

- `notebooks/driver_eta.ipynb`: the handed-over notebook, kept as the reference (never imported)
- `data/rides_sample.csv`: 4,000 rides with their true ETA (the training sample)
- `data/new_rides.csv`: rides without an ETA, to try the predictor
- `configs/config.yaml`: every setting of the pipeline (fill in the TODOs)
- `src/snapp_eta/`: the package (fill in the TODOs)

```bash
pip install -r requirements.txt
export PYTHONPATH=src
python -m snapp_eta.train --config configs/config.yaml
python -m snapp_eta.predict --config configs/config.yaml --input data/new_rides.csv --output predictions.csv
```
