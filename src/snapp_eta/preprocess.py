"""Raw ride rows -> model features. Training AND prediction call build_features.

The rules come from the training side of notebooks/driver_eta.ipynb; every
number (clip bounds, fill values, rush hours, categories) comes from the
``features`` section of the config, never from the batch being processed.
"""
from __future__ import annotations

import pandas as pd

NUMERIC_FEATURES = [
    "driver_distance_km", "driver_speed_kmh", "traffic_level", "is_raining",
    "hour", "is_weekend", "is_rush_hour", "base_minutes",
]

def feature_columns(feature_cfg: dict) -> list[str]:
    """Return feature names in their required order."""

    area_columns = [
        f"area_{area}"
        for area in feature_cfg["known_areas"]
    ]

    service_columns = [
        f"service_{service}"
        for service in feature_cfg["known_services"]
    ]

    return NUMERIC_FEATURES + area_columns + service_columns


def build_features(raw: pd.DataFrame, feature_cfg: dict) -> pd.DataFrame:
    """Build all features without modifying raw data."""

    features = pd.DataFrame(index=raw.index)

    # 1. Numerical features

    distance_min, distance_max = feature_cfg["distance_clip_km"]

    features["driver_distance_km"] = raw[
        "driver_distance_km"
    ].clip(distance_min, distance_max)

    speed_min, speed_max = feature_cfg["speed_clip_kmh"]

    features["driver_speed_kmh"] = raw[
        "driver_speed_kmh"
    ].fillna(
        feature_cfg["speed_fill_kmh"]
    ).clip(speed_min, speed_max)

    features["traffic_level"] = raw[
        "traffic_level"
    ].fillna(feature_cfg["traffic_fill"])

    features["is_raining"] = raw["is_raining"].astype(int)

    features["base_minutes"] = (
        features["driver_distance_km"]
        / features["driver_speed_kmh"]
        * 60
    )

    # 2. Time features

    request_time = pd.to_datetime(raw["requested_at"])

    hour = request_time.dt.hour
    dayofweek = request_time.dt.dayofweek

    features["hour"] = hour
    features["is_weekend"] = dayofweek.isin([3, 4]).astype(int)

    features["is_rush_hour"] = hour.isin(
        feature_cfg["rush_hours"]
    ).astype(int)


    # 3. Categorical features

    areas = (
        raw["pickup_area"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    services = (
        raw["service_type"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    for area in feature_cfg["known_areas"]:
        features[f"area_{area}"] = (areas == area).astype(int)

    for service in feature_cfg["known_services"]:
        features[f"service_{service}"] = (
            services == service
    ).astype(int)

    # 4. Return features in a fixed order

    return features[feature_columns(feature_cfg)]
    
    #raise NotImplementedError("build_features is not implemented yet")
