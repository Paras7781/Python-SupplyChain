"""Fuel CSV loading, cleaning and exploratory analysis."""
from __future__ import annotations
from pathlib import Path
from functools import lru_cache
import pandas as pd

# 1. Load source CSV (cache invalidates when file changes).
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "supplyiq_final_dataset_filled_synthetic_fuel_weather.csv"
REQUIRED_COLUMNS = ['trip_id', 'vehicle_id', 'vehicle_type', 'fuel_type', 'road_type', 'weather_condition', 'trip_distance_km', 'fuel_efficiency_km_per_liter', 'fuel_consumed_liters', 'fuel_price_per_liter', 'fuel_cost_per_trip']

@lru_cache(maxsize=1)
def _read_csv(path, modified_ns, size):
    try:
        return pd.read_csv(path, encoding="utf-8", low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin1", low_memory=False)

def load_fuel_data():
    if not DATA_PATH.exists():
        return pd.DataFrame()
    stat = DATA_PATH.stat()
    return _read_csv(DATA_PATH, stat.st_mtime_ns, stat.st_size).copy()

# 2. Data cleaning

import pandas as pd


def clean_fuel_weather_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the fuel and weather dataset.

    Performs the following cleaning operations:
    1. Removes exact duplicate rows.
    2. Parses trip timestamps to standard datetime format.
    3. Strips whitespace from identifiers, vehicle types, and weather categories.
    4. Converts trip distance, load weight, and fuel volumes to numeric types.
    5. Validates physical non-negativity (masks invalid negative values as NaN).
    6. Preserves the synthetic provenance column ('added_data_status').

    Parameters:
        df (pd.DataFrame): Raw fuel and weather dataset.

    Returns:
        pd.DataFrame: Cleaned DataFrame with valid physical ranges and preserved provenance.
    """
    if df.empty:
        return df.copy()

    cleaned = df.copy()

    # Step 1: Remove exact duplicate rows if any exist.
    cleaned = cleaned.drop_duplicates()

    # Step 2: Convert trip timestamps to datetime objects.
    if "timestamp" in cleaned.columns:
        cleaned["timestamp"] = pd.to_datetime(cleaned["timestamp"], errors="coerce")

    # Step 3: Trim whitespace from categorical and identifier string columns.
    str_cols = [
        "trip_id", "vehicle_id", "vehicle_type", "fuel_type",
        "road_type", "weather_condition", "added_data_status",
    ]
    for col in str_cols:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].astype(str).str.strip()

    # Step 4: Cast environmental and transport metrics to numeric types.
    numeric_cols = [
        "temperature_c", "rainfall_mm", "wind_speed_kmh", "visibility_km",
        "trip_distance_km", "load_weight_kg", "fuel_efficiency_km_per_liter",
        "fuel_consumed_liters", "fuel_price_per_liter", "fuel_cost_per_trip",
        "fuel_consumption_rate", "traffic_congestion_level",
    ]
    for col in numeric_cols:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Step 5: Enforce physical non-negativity (distance, weight, fuel cannot be negative).
    non_negative_cols = [
        "trip_distance_km", "load_weight_kg", "fuel_efficiency_km_per_liter",
        "fuel_consumed_liters", "fuel_price_per_liter", "fuel_cost_per_trip",
    ]
    for col in non_negative_cols:
        if col in cleaned.columns:
            # Mask physically impossible negative numbers as NaN without inventing data.
            cleaned.loc[cleaned[col] < 0, col] = None

    return cleaned

# 3. Exploratory analysis

import pandas as pd


def get_fuel_weather_summary(df: pd.DataFrame) -> dict:
    """Generate summary statistics for fuel and weather observations.

    visibly flags synthetic demonstration provenance.
    """
    if df.empty:
        return {
            "total_records": 0,
            "provenance": "synthetic_demonstration_data",
            "is_synthetic": True,
            "mean_fuel_consumed_liters": 0.0,
            "mean_fuel_cost": 0.0,
            "mean_distance_km": 0.0,
            "vehicle_types": [],
            "road_types": [],
            "weather_conditions": [],
        }

    total_records = len(df)
    mean_fuel = float(df["fuel_consumed_liters"].mean()) if "fuel_consumed_liters" in df.columns else 0.0
    mean_cost = float(df["fuel_cost_per_trip"].mean()) if "fuel_cost_per_trip" in df.columns else 0.0
    mean_dist = float(df["trip_distance_km"].mean()) if "trip_distance_km" in df.columns else 0.0

    # Vehicle breakdown
    vehicles = []
    if "vehicle_type" in df.columns:
        v_group = df.groupby("vehicle_type")
        for v_type, group in v_group:
            v_fuel = float(group["fuel_consumed_liters"].mean()) if "fuel_consumed_liters" in group else 0.0
            v_eff = float(group["fuel_efficiency_km_per_liter"].mean()) if "fuel_efficiency_km_per_liter" in group else 0.0
            v_dist = float(group["trip_distance_km"].mean()) if "trip_distance_km" in group else 0.0
            vehicles.append({
                "vehicle_type": str(v_type),
                "trips": len(group),
                "mean_fuel_consumed_liters": round(v_fuel, 2),
                "mean_efficiency_km_l": round(v_eff, 2),
                "mean_distance_km": round(v_dist, 1),
            })

    # Road types
    road_types = []
    if "road_type" in df.columns:
        r_group = df.groupby("road_type")
        for r_type, group in r_group:
            r_fuel = float(group["fuel_consumed_liters"].mean()) if "fuel_consumed_liters" in group else 0.0
            road_types.append({
                "road_type": str(r_type),
                "trips": len(group),
                "mean_fuel_consumed_liters": round(r_fuel, 2),
            })

    # Weather conditions
    weather_conds = []
    if "weather_condition" in df.columns:
        w_group = df.groupby("weather_condition")
        for w_type, group in w_group:
            w_fuel = float(group["fuel_consumed_liters"].mean()) if "fuel_consumed_liters" in group else 0.0
            weather_conds.append({
                "weather_condition": str(w_type),
                "trips": len(group),
                "mean_fuel_consumed_liters": round(w_fuel, 2),
            })

    return {
        "total_records": total_records,
        "provenance": "synthetic_demonstration_data",
        "is_synthetic": True,
        "mean_fuel_consumed_liters": round(mean_fuel, 2),
        "mean_fuel_cost": round(mean_cost, 2),
        "mean_distance_km": round(mean_dist, 2),
        "vehicle_types": vehicles,
        "road_types": road_types,
        "weather_conditions": weather_conds,
    }


def filter_fuel_trips(
    df: pd.DataFrame,
    vehicle_type: str | None = None,
    fuel_type: str | None = None,
    road_type: str | None = None,
    weather_condition: str | None = None,
    min_distance: float | None = None,
    max_distance: float | None = None,
) -> pd.DataFrame:
    """Filter fuel trip records based on vehicle, environmental, and trip attributes."""
    if df.empty:
        return df.copy()

    filtered = df.copy()

    if vehicle_type and vehicle_type != "All vehicle types" and "vehicle_type" in filtered.columns:
        filtered = filtered[filtered["vehicle_type"].astype(str) == str(vehicle_type)]

    if fuel_type and fuel_type != "All fuel types" and "fuel_type" in filtered.columns:
        filtered = filtered[filtered["fuel_type"].astype(str) == str(fuel_type)]

    if road_type and road_type != "All road types" and "road_type" in filtered.columns:
        filtered = filtered[filtered["road_type"].astype(str) == str(road_type)]

    if weather_condition and weather_condition != "All weather conditions" and "weather_condition" in filtered.columns:
        filtered = filtered[filtered["weather_condition"].astype(str) == str(weather_condition)]

    if "trip_distance_km" in filtered.columns:
        if min_distance is not None:
            filtered = filtered[filtered["trip_distance_km"] >= float(min_distance)]
        if max_distance is not None:
            filtered = filtered[filtered["trip_distance_km"] <= float(max_distance)]

    return filtered
