"""Request and response data used by the FastAPI endpoints."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class InventoryPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    product_category: str | None = Field(default=None, alias="Product_Category")
    warehouse_location: str | None = Field(default=None, alias="Warehouse_Location")
    transportation_mode: str | None = Field(default=None, alias="Transportation_Mode")
    lead_time_days: float | None = Field(default=None, alias="Lead_Time_Days")
    safety_stock: float | None = Field(default=None, alias="Safety_Stock")
    reorder_level: float | None = Field(default=None, alias="Reorder_Level")
    supplier_rating: float | None = Field(default=None, alias="Supplier_Rating")
    storage_capacity: float | None = Field(default=None, alias="Storage_Capacity")
    seasonal_demand_index: float | None = Field(default=None, alias="Seasonal_Demand_Index")


class InventoryPredictionResponse(BaseModel):
    predicted_daily_demand: float
    baseline_median_demand: float
    ml_regression_estimate: float
    is_baseline_heuristic: bool
    is_synthetic_demonstration: bool
    estimation_method: str
    target: str
    features_evaluated: list[str]
    selected_model_mode: str
    data_provenance: str


class RegionalRiskPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    shipping_mode: str | None = Field(default=None, alias="Shipping Mode")
    order_region: str | None = Field(default=None, alias="Order Region")
    market: str | None = Field(default=None, alias="Market")
    customer_segment: str | None = Field(default=None, alias="Customer Segment")
    scheduled_shipping_days: float | None = Field(
        default=None,
        alias="Days for shipment (scheduled)",
    )
    order_month: float | None = None
    order_dayofweek: float | None = None
    order_hour: float | None = None
    is_weekend: float | None = None
    total_units: float | None = Field(default=None, alias="Total_Units")
    total_order_value: float | None = Field(default=None, alias="Total_Order_Value")
    line_items: float | None = Field(default=None, alias="Line_Items")
    value_per_unit: float | None = None


class RegionalRiskPredictionResponse(BaseModel):
    late_delivery_prediction: bool
    late_probability: float
    late_probability_pct: float
    risk_level: Literal["Low", "Medium", "High"]
    features_evaluated: list[str]
    target: str


class FuelWeatherPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    vehicle_type: str | None = None
    fuel_type: str | None = None
    road_type: str | None = None
    weather_condition: str | None = None
    trip_distance_km: float | None = None
    load_weight_kg: float | None = None
    temperature_c: float | None = None
    wind_speed_kmh: float | None = None
    rainfall_mm: float | None = None
    fuel_price_per_liter: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
    )


class FuelWeatherPredictionResponse(BaseModel):
    predicted_fuel_consumed_liters: float
    provenance: str
    is_synthetic: bool
    target: str
    features_evaluated: list[str]
    estimated_fuel_cost: float | None = None
    fuel_price_per_liter: float | None = None


class FuelEstimateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    distance_km: float = Field(gt=0, allow_inf_nan=False)
    efficiency_km_per_litre: float = Field(gt=0, allow_inf_nan=False)
    price_per_liter: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    comparison_price_per_liter: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class RAGQueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        min_length=1,
        max_length=1000,
        description="Question to search in the local knowledge base.",
    )
    top_k: int = Field(default=3, ge=1, le=10)


class RAGSourceSection(BaseModel):
    filename: str
    document_title: str
    section_heading: str
    excerpt: str
    score: float


class RAGQueryResponse(BaseModel):
    query: str
    answer: str
    sources: list[RAGSourceSection]
    total_sources_found: int
    retrieval_method: str = "keyword_fallback"

    generation_method: str = "retrieval_only"