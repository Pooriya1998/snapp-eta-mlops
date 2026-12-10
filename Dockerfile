FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY configs/ ./configs/
COPY data/ ./data/
COPY src/ ./src/

RUN mkdir -p /app/models /app/reports /app/predictions

# Default: train the ETA model.
CMD ["python", "-m", "snapp_eta.train", "--config", "configs/config.yaml"]
