"""
Backend API tests using FastAPI TestClient.

These tests mock the ML model calls so they run fast and
don't need the actual saved model files.
"""
import pytest
import pandas as pd
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

from backend.main import app

# TestClient wraps the FastAPI app and lets us make fake HTTP requests.
client = TestClient(app)


# ── Home and health ──────────────────────────────────────────────────────────

def test_home_returns_200():
    """GET / should return 200 and a welcome message."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "running"
    assert "SupplyIQ" in data["message"]


def test_health_returns_healthy():
    """GET /health should return 200 with status: healthy."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"


# ── Inventory prediction ─────────────────────────────────────────────────────

# A fake response that matches InventoryPredictionResponse exactly
FAKE_INVENTORY_RESPONSE = {
    "predicted_daily_demand": 210.5,
    "baseline_median_demand": 203.0,
    "ml_regression_estimate": 210.5,
    "is_baseline_heuristic": False,
    "is_synthetic_demonstration": True,
    "estimation_method": "hist_gradient_boosting_regression",
    "target": "Daily_Demand",
    "features_evaluated": [
        "Product_Category", "Warehouse_Location", "Transportation_Mode",
        "Lead_Time_Days", "Safety_Stock", "Reorder_Level",
        "Supplier_Rating", "Storage_Capacity", "Seasonal_Demand_Index",
    ],
    "selected_model_mode": "synthetic_demonstration",
    "data_provenance": "synthetic_demonstration_data",
}


@patch("backend.main.predict_inventory_demand", return_value=FAKE_INVENTORY_RESPONSE)
def test_inventory_predict_returns_valid_response(mock_predict):
    """POST /inventory/predict with valid data should return 200."""
    payload = {
        "Product_Category": "Electronics",
        "Warehouse_Location": "East",
        "Lead_Time_Days": 14.0,
        "Safety_Stock": 100.0,
        "Reorder_Level": 200.0,
        "Supplier_Rating": 3.5,
        "Storage_Capacity": 10000.0,
        "Seasonal_Demand_Index": 50.0,
    }
    response = client.post("/inventory/predict", json=payload)
    assert response.status_code == 200, response.text
    data = response.json()
    assert "predicted_daily_demand" in data
    assert "is_synthetic_demonstration" in data
    assert data["is_synthetic_demonstration"] is True


def test_inventory_predict_empty_body_returns_422():
    """POST /inventory/predict with no fields should return 422."""
    response = client.post("/inventory/predict", json={})
    assert response.status_code == 422


def test_inventory_predict_unknown_field_returns_422():
    """POST /inventory/predict with an unknown field should return 422 (extra='forbid')."""
    response = client.post("/inventory/predict", json={"not_a_real_field": 99})
    assert response.status_code == 422


@patch("backend.main.predict_inventory_demand", side_effect=ValueError("bad input"))
def test_inventory_predict_invalid_value_returns_422(mock_predict):
    """ML raising ValueError should map to HTTP 422."""
    payload = {"Lead_Time_Days": 14.0}
    response = client.post("/inventory/predict", json=payload)
    assert response.status_code == 422


@patch("backend.main.predict_inventory_demand", side_effect=FileNotFoundError("no model"))
def test_inventory_predict_missing_model_returns_503(mock_predict):
    """Missing model artifacts should return HTTP 503."""
    payload = {"Lead_Time_Days": 14.0}
    response = client.post("/inventory/predict", json=payload)
    assert response.status_code == 503


# ── Regional risk prediction ─────────────────────────────────────────────────

FAKE_REGIONAL_RESPONSE = {
    "late_delivery_prediction": True,
    "late_probability": 0.72,
    "late_probability_pct": 72.0,
    "risk_level": "High",
    "features_evaluated": [
        "Shipping Mode", "Order Region", "Market", "Customer Segment",
        "Days for shipment (scheduled)", "order_month", "order_dayofweek",
        "order_hour", "is_weekend", "Total_Units", "Total_Order_Value",
        "Line_Items", "value_per_unit",
    ],
    "target": "Late_delivery_risk",
}


@patch("backend.main.run_regional_risk_prediction", return_value=FAKE_REGIONAL_RESPONSE)
def test_regional_risk_predict_returns_valid_response(mock_predict):
    """POST /regional-risk/predict with valid data should return 200."""
    payload = {
        "Shipping Mode": "Standard Class",
        "Order Region": "Central America",
        "Days for shipment (scheduled)": 4.0,
        "order_month": 6.0,
    }
    response = client.post("/regional-risk/predict", json=payload)
    assert response.status_code == 200, response.text
    data = response.json()
    assert "late_delivery_prediction" in data
    assert "risk_level" in data
    assert data["risk_level"] in ("Low", "Medium", "High")
    mock_predict.assert_called_once_with({
        "Shipping Mode": "Standard Class",
        "Order Region": "Central America",
        "Days for shipment (scheduled)": 4.0,
        "order_month": 6.0,
    })


def test_regional_risk_empty_body_returns_422():
    """POST /regional-risk/predict with no fields should return 422."""
    response = client.post("/regional-risk/predict", json={})
    assert response.status_code == 422


def test_regional_risk_unknown_field_returns_422():
    """Unknown field should be rejected."""
    response = client.post("/regional-risk/predict", json={"unknown_field": "test"})
    assert response.status_code == 422


@patch("backend.main.run_regional_risk_prediction", side_effect=FileNotFoundError("no model"))
def test_regional_risk_missing_model_returns_503(mock_predict):
    """Missing model should return 503."""
    payload = {"order_month": 5.0}
    response = client.post("/regional-risk/predict", json=payload)
    assert response.status_code == 503


# ── Fuel consumption prediction ──────────────────────────────────────────────

FAKE_FUEL_RESPONSE_NO_PRICE = {
    "predicted_fuel_consumed_liters": 45.2,
    "provenance": "synthetic_demonstration_data",
    "is_synthetic": True,
    "target": "fuel_consumed_liters",
    "features_evaluated": [
        "vehicle_type", "fuel_type", "road_type", "weather_condition",
        "trip_distance_km", "load_weight_kg", "temperature_c",
        "wind_speed_kmh", "rainfall_mm",
    ],
}

FAKE_FUEL_RESPONSE_WITH_PRICE = {
    **FAKE_FUEL_RESPONSE_NO_PRICE,
    "estimated_fuel_cost": 67.8,
    "fuel_price_per_liter": 1.5,
}


@patch("backend.main.predict_fuel_consumption", return_value=FAKE_FUEL_RESPONSE_NO_PRICE)
def test_fuel_predict_without_price_returns_200(mock_predict):
    """POST /fuel-weather/predict without fuel_price_per_liter should return 200."""
    payload = {
        "vehicle_type": "Heavy Truck",
        "trip_distance_km": 300.0,
        "load_weight_kg": 5000.0,
    }
    response = client.post("/fuel-weather/predict", json=payload)
    assert response.status_code == 200, response.text
    data = response.json()
    assert "predicted_fuel_consumed_liters" in data
    # No price provided, so no cost in response
    assert "estimated_fuel_cost" not in data


@patch("backend.main.predict_fuel_consumption", return_value=FAKE_FUEL_RESPONSE_WITH_PRICE)
def test_fuel_predict_with_price_returns_cost(mock_predict):
    """POST /fuel-weather/predict with fuel_price_per_liter should return estimated cost."""
    payload = {
        "vehicle_type": "Heavy Truck",
        "trip_distance_km": 300.0,
        "load_weight_kg": 5000.0,
        "fuel_price_per_liter": 1.5,
    }
    response = client.post("/fuel-weather/predict", json=payload)
    assert response.status_code == 200, response.text
    data = response.json()
    assert "estimated_fuel_cost" in data
    assert "fuel_price_per_liter" in data


def test_fuel_predict_empty_body_returns_422():
    """Empty body should return 422."""
    response = client.post("/fuel-weather/predict", json={})
    assert response.status_code == 422


def test_fuel_predict_negative_price_returns_422():
    """Negative fuel price should be rejected by Pydantic (ge=0)."""
    payload = {"trip_distance_km": 100.0, "fuel_price_per_liter": -1.0}
    response = client.post("/fuel-weather/predict", json=payload)
    assert response.status_code == 422


def test_fuel_predict_unknown_field_returns_422():
    """Unknown field should be rejected by Pydantic (extra=forbid)."""
    payload = {"invented_field": "oops", "trip_distance_km": 100.0}
    response = client.post("/fuel-weather/predict", json=payload)
    assert response.status_code == 422


@patch("backend.main.predict_fuel_consumption", side_effect=FileNotFoundError("no model"))
def test_fuel_predict_missing_model_returns_503(mock_predict):
    """Missing model artifacts should return 503."""
    payload = {"trip_distance_km": 100.0}
    response = client.post("/fuel-weather/predict", json=payload)
    assert response.status_code == 503


# ── RAG /rag/query ────────────────────────────────────────────────────────────

def test_rag_query_returns_200():
    """POST /rag/query with a valid query string should return 200."""
    payload = {"query": "What is the regional delivery risk model?"}
    response = client.post("/rag/query", json=payload)
    assert response.status_code == 200, response.text
    data = response.json()
    assert "query" in data
    assert "answer" in data
    assert "sources" in data
    assert "total_sources_found" in data
    assert isinstance(data["sources"], list)


def test_rag_query_matching_topic_returns_sources():
    """Querying a topic covered by the knowledge base should return at least one source."""
    payload = {"query": "late delivery risk leakage model"}
    response = client.post("/rag/query", json=payload)
    assert response.status_code == 200
    data = response.json()
    # There is relevant content in knowledge_base about late delivery risk
    assert data["total_sources_found"] >= 1


def test_rag_query_no_match_returns_empty_sources():
    """Querying a completely irrelevant topic should return zero sources."""
    payload = {"query": "xkdlwjqzxxm completely irrelevant nonsense"}
    response = client.post("/rag/query", json=payload)
    assert response.status_code == 200
    data = response.json()
    # Should have zero sources but still have a polite no-match answer
    assert data["total_sources_found"] == 0
    assert "does not contain" in data["answer"].lower() or "not contain" in data["answer"].lower()


def test_rag_query_empty_string_returns_422():
    """Empty query string should be rejected (min_length=1)."""
    payload = {"query": ""}
    response = client.post("/rag/query", json=payload)
    assert response.status_code == 422


def test_rag_query_invalid_top_k_returns_422():
    """top_k=0 should be rejected (ge=1)."""
    payload = {"query": "delivery risk", "top_k": 0}
    response = client.post("/rag/query", json=payload)
    assert response.status_code == 422


def test_rag_query_extra_field_returns_422():
    """Unknown request field should be rejected (extra=forbid)."""
    payload = {"query": "delivery", "unknown_param": "oops"}
    response = client.post("/rag/query", json=payload)
    assert response.status_code == 422


# ── RAG health ───────────────────────────────────────────────────────────────

def test_rag_health_returns_200():
    """GET /rag/health should return 200 and list knowledge-base documents."""
    response = client.get("/rag/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "documents_loaded" in data
    assert "document_count" in data
    # We have 5 markdown files in knowledge_base/
    assert data["document_count"] >= 1


def test_rag_query_whitespace_string_returns_422():
    """Whitespace-only query string should be rejected with 422."""
    payload = {"query": "   \t\n  "}
    response = client.post("/rag/query", json=payload)
    assert response.status_code == 422


def test_rag_query_top_k_exceeds_max_returns_422():
    """top_k > 10 should be rejected by Pydantic (le=10)."""
    payload = {"query": "delivery risk", "top_k": 20}
    response = client.post("/rag/query", json=payload)
    assert response.status_code == 422


@patch("backend.main.ask_assistant", side_effect=RuntimeError("Index is corrupted"))
def test_rag_query_corrupt_index_returns_503(mock_ret):
    """Corrupt index / metadata RuntimeError should return 503 with safe detail."""
    payload = {"query": "delivery risk"}
    response = client.post("/rag/query", json=payload)
    assert response.status_code == 503
    data = response.json()
    assert "detail" in data
    # Should not leak internal stack trace or filesystem paths
    assert "Index is corrupted" not in data["detail"]
    assert "unavailable" in data["detail"].lower()


@patch("backend.main.ask_assistant", side_effect=ImportError("faiss missing"))
def test_rag_query_missing_dependency_returns_503(mock_ret):
    """Missing dependency ImportError should return 503."""
    payload = {"query": "delivery risk"}
    response = client.post("/rag/query", json=payload)
    assert response.status_code == 503


@patch("backend.main.get_rag_status", return_value={
    "ready": False,
    "index_exists": False,
    "vector_count": 0,
    "model_name": "sentence-transformers/all-MiniLM-L6-v2",
    "message": "FAISS index not found.",
})
def test_rag_health_reflects_not_ready_status(mock_status):
    """RAG health must reflect not_ready state if index is not built."""
    response = client.get("/rag/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "not_ready"
    assert data["index_ready"] is False
    assert data["vector_count"] == 0


@patch("backend.main.get_rag_status", side_effect=RuntimeError("Crash checking health"))
def test_rag_health_failure_returns_503(mock_status):
    """Unexpected health check failure should return 503."""
    response = client.get("/rag/health")
    assert response.status_code == 503


def test_model_metadata_returns_metrics_and_artifact_status(monkeypatch):
    """The frontend can read saved metrics and model availability from the API."""
    monkeypatch.setattr("backend.main.is_regional_risk_model_available", lambda: True)
    monkeypatch.setattr("backend.main.is_inventory_model_available", lambda: True)
    monkeypatch.setattr("backend.main.is_fuel_model_available", lambda: False)
    monkeypatch.setattr("backend.main.get_regional_risk_metadata", lambda: {"model_name": "RandomForestClassifier"})
    monkeypatch.setattr("backend.main.get_inventory_metadata", lambda: {"model_name": "HistGradientBoostingRegressor"})
    monkeypatch.setattr("backend.main.get_fuel_metadata", lambda: {"model_name": "HistGradientBoostingRegressor"})

    response = client.get("/models/metadata")

    assert response.status_code == 200
    data = response.json()
    assert data["regional_risk"]["available"] is True
    assert data["regional_risk"]["metrics"]["model_name"] == "RandomForestClassifier"
    assert data["fuel_weather"]["available"] is False


def test_fuel_estimate_returns_volume_and_comparison_cost():
    response = client.post(
        "/fuel-weather/estimate",
        json={
            "distance_km": 100,
            "efficiency_km_per_litre": 10,
            "price_per_liter": 1.5,
            "comparison_price_per_liter": 1.8,
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "estimated_fuel_liters": 10.0,
        "estimated_fuel_cost": 15.0,
        "comparison_fuel_cost": 18.0,
    }


def test_fuel_estimate_rejects_non_positive_inputs():
    response = client.post(
        "/fuel-weather/estimate",
        json={"distance_km": 0, "efficiency_km_per_litre": 10},
    )
    assert response.status_code == 422


def test_regional_explanation_serializes_plotly_figure(monkeypatch):
    figure = MagicMock()
    figure.to_json.return_value = '{"data":[],"layout":{}}'
    monkeypatch.setattr("backend.main.load_regional_risk_model", lambda: "pipeline")
    monkeypatch.setattr(
        "backend.main.explain_regional_risk_prediction",
        lambda pipeline, input_data: {"success": True, "fig": figure, "narratives": []},
    )

    response = client.post(
        "/regional-risk/explain",
        json={"Order Region": "Central America"},
    )

    assert response.status_code == 200
    assert response.json()["figure"] == {"data": [], "layout": {}}


def test_global_importance_serializes_figure_and_table(monkeypatch):
    figure = MagicMock()
    figure.to_json.return_value = '{"data":[],"layout":{}}'
    monkeypatch.setattr(
        "backend.main.load_dataset",
        lambda dataset_key: pd.DataFrame({"Order Region": ["Central America"]}),
    )
    monkeypatch.setattr("backend.main.load_regional_risk_model", lambda: "pipeline")
    monkeypatch.setattr(
        "backend.main.get_regional_risk_global_importance",
        lambda pipeline, source: {
            "success": True,
            "fig": figure,
            "df_importance": pd.DataFrame([
                {"feature": "Shipping Mode", "mean_abs_shap": 0.25},
            ]),
        },
    )

    response = client.get("/regional-risk/global-importance")

    assert response.status_code == 200
    data = response.json()
    assert data["figure"] == {"data": [], "layout": {}}
    assert data["df_importance"] == [
        {"feature": "Shipping Mode", "mean_abs_shap": 0.25},
    ]

