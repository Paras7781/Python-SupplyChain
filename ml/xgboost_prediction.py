"""Run the saved XGBoost pipelines without replacing the original models."""
from pathlib import Path
from functools import lru_cache
import joblib

MODEL_DIR = Path(__file__).resolve().parents[1] / 'models' / 'candidates'

@lru_cache(maxsize=3)
def load_xgboost(domain):
    names = {'regional': 'regional_risk_model_xgboost.joblib', 'inventory': 'inventory_demand_model_xgboost.joblib', 'fuel': 'fuel_model_xgboost.joblib'}
    return joblib.load(MODEL_DIR / names[domain])


def predict_xgboost(domain, data):
    pipeline = load_xgboost(domain)
    if domain == 'regional':
        from ml.regional_model import predict_regional_risk
        result = predict_regional_risk(data, pipeline=pipeline)
    elif domain == 'inventory':
        from ml.inventory_model import predict_inventory_demand
        result = predict_inventory_demand(data, pipeline=pipeline)
        median_baseline = float(getattr(pipeline, 'baseline_median_demand_', 203.0))
        result.update(
            estimation_method='xgboost_regression',
            is_synthetic_demonstration=True,
            selected_model_mode='synthetic_demonstration',
            data_provenance='synthetic_demonstration_data',
            baseline_median_demand=median_baseline,
        )
    elif domain == 'fuel':
        from ml.fuel_model import predict_fuel_consumption
        data = data.copy()
        price = data.pop('fuel_price_per_liter', None)
        result = predict_fuel_consumption(data, fuel_price_per_liter=price, pipeline=pipeline)
    else:
        raise ValueError('Unknown domain')
    result['algorithm'] = 'XGBoost'
    return result
