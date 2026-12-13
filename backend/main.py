"""FastAPI application and API endpoints for SupplyIQ."""
from analytics.regional_analysis import load_regional_data
import json
import logging

from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder

from backend.schemas import (
    FuelEstimateRequest,
    FuelWeatherPredictionRequest,
    FuelWeatherPredictionResponse,
    InventoryPredictionRequest,
    InventoryPredictionResponse,
    RAGQueryRequest,
    RAGQueryResponse,
    RegionalRiskPredictionRequest,
    RegionalRiskPredictionResponse,
)
from ml.explainability import (
    explain_fuel_prediction,
    explain_regional_risk_prediction,
    get_regional_risk_global_importance,
)
from ml.fuel_model import (
    calculate_fuel_cost_estimate,
    calculate_fuel_estimate,
)
from ml.fuel_model import (
    get_fuel_metadata,
    is_fuel_model_available,
    load_fuel_model,
    predict_fuel_consumption,
)
from ml.inventory_model import (
    get_inventory_metadata,
    is_inventory_model_available,
    predict_inventory_demand,
)
from ml.regional_model import (
    get_regional_risk_metadata,
    is_regional_risk_model_available,
    load_regional_risk_model,
    predict_regional_risk as run_regional_risk_prediction,
)
from rag.engine import ask_assistant, get_rag_status
from rag.ingest import load_knowledge_documents
from analytics.data_validation import load_dataset

logger = logging.getLogger(__name__)

app = FastAPI(
    title="SupplyIQ API",
    description="API for SupplyIQ analytics, machine-learning predictions, and RAG search.",
    version="1.0.0",
)


@app.get("/")
def home():
    """Welcome endpoint — confirms the API is running."""
    return {
        "message": "Welcome to the SupplyIQ API",
        "status": "running",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "SupplyIQ API",
    }


@app.get("/models/metadata")
def model_metadata():
    """Return saved model metrics and whether each model artifact is available."""
    try:
        return {
            "regional_risk": {
                "available": is_regional_risk_model_available(),
                "metrics": get_regional_risk_metadata(),
            },
            "inventory_demand": {
                "available": is_inventory_model_available(),
                "metrics": get_inventory_metadata(),
            },
            "fuel_weather": {
                "available": is_fuel_model_available(),
                "metrics": get_fuel_metadata(),
            },
        }
    except (OSError, TypeError, ValueError) as exc:
        logger.exception("Could not read saved model metadata.")
        raise HTTPException(
            status_code=503,
            detail="Saved model metadata is unavailable.",
        ) from exc


@app.post(
    "/inventory/predict",
    response_model=InventoryPredictionResponse,
)
def predict_inventory(
    payload: InventoryPredictionRequest,
):
    """Predict daily inventory demand using the existing ML model."""

    # Convert the Pydantic model to a plain dict, dropping None values
    input_data = payload.model_dump(
        by_alias=True,
        exclude_unset=True,
        exclude_none=True,
    )

    if not input_data:
        raise HTTPException(
            status_code=422,
            detail="Provide at least one inventory input feature.",
        )

    try:
        return predict_inventory_demand(input_data)

    except (ValueError, TypeError) as exc:
        # Bad input values (e.g., negative stock, non-numeric)
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except (FileNotFoundError, RuntimeError) as exc:
        # Model artifacts missing or incompatible
        logger.error("Inventory model error: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="Inventory model is unavailable or incompatible.",
        ) from exc

    except Exception as exc:
        # Unexpected error — log it but don't expose internals
        logger.exception("Unexpected error in inventory prediction.")
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred during inventory prediction.",
        ) from exc


@app.post(
    "/regional-risk/predict",
    response_model=RegionalRiskPredictionResponse,
)
def predict_regional_risk(
    payload: RegionalRiskPredictionRequest,
):
    """Predict late-delivery risk for an order."""

    input_data = payload.model_dump(
        by_alias=True,
        exclude_unset=True,
        exclude_none=True,
    )

    if not input_data:
        raise HTTPException(
            status_code=422,
            detail="Provide at least one regional risk input feature.",
        )

    try:
        return run_regional_risk_prediction(input_data)

    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except (FileNotFoundError, RuntimeError) as exc:
        logger.error("Regional risk model error: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="Regional risk model is unavailable or incompatible.",
        ) from exc

    except Exception as exc:
        logger.exception("Unexpected error in regional risk prediction.")
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred during regional risk prediction.",
        ) from exc


@app.post(
    "/fuel-weather/predict",
    response_model=FuelWeatherPredictionResponse,
    response_model_exclude_none=True,
)
def predict_fuel_weather(
    payload: FuelWeatherPredictionRequest,
):
    """Predict fuel consumption and optionally estimate its cost."""

    input_data = payload.model_dump(
        by_alias=True,
        exclude_unset=True,
        exclude_none=True,
    )

    # The fuel price is not a model feature — pull it out before passing to the model
    fuel_price = input_data.pop("fuel_price_per_liter", None)

    if not input_data:
        raise HTTPException(
            status_code=422,
            detail="Provide at least one fuel or weather input feature.",
        )

    try:
        return predict_fuel_consumption(
            input_data,
            fuel_price_per_liter=fuel_price,
        )

    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except (FileNotFoundError, RuntimeError) as exc:
        logger.error("Fuel model error: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="Fuel consumption model is unavailable or incompatible.",
        ) from exc

    except Exception as exc:
        logger.exception("Unexpected error in fuel prediction.")
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred during fuel prediction.",
        ) from exc


@app.post("/fuel-weather/estimate")
def estimate_fuel(payload: FuelEstimateRequest):
    """Calculate fuel volume and optional costs using the existing formulas."""
    try:
        liters = calculate_fuel_estimate(
            payload.distance_km,
            payload.efficiency_km_per_litre,
        )
        result = {"estimated_fuel_liters": liters}

        if payload.price_per_liter is not None:
            result["estimated_fuel_cost"] = calculate_fuel_cost_estimate(
                liters,
                payload.price_per_liter,
            )

        if payload.comparison_price_per_liter is not None:
            result["comparison_fuel_cost"] = calculate_fuel_cost_estimate(
                liters,
                payload.comparison_price_per_liter,
            )

        return result
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _figure_result_to_json(result):
    """Convert model explanation charts and tables into JSON data."""
    response = result.copy()
    figure = response.pop("fig", None)
    if figure is not None:
        response["figure"] = json.loads(figure.to_json())

    importance = response.get("df_importance")
    if importance is not None:
        response["df_importance"] = importance.to_dict(orient="records")

    return jsonable_encoder(response)


@app.post("/regional-risk/explain")
def explain_regional_risk(payload: RegionalRiskPredictionRequest):
    input_data = payload.model_dump(
        by_alias=True,
        exclude_unset=True,
        exclude_none=True,
    )
    if not input_data:
        raise HTTPException(status_code=422, detail="Provide regional risk input features.")

    try:
        result = explain_regional_risk_prediction(
            load_regional_risk_model(),
            input_data,
        )
        return _figure_result_to_json(result)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (FileNotFoundError, RuntimeError) as exc:
        logger.error("Regional explanation error: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="Regional risk model is unavailable for explanations.",
        ) from exc


@app.get("/regional-risk/global-importance")
def regional_risk_global_importance():
    try:
        source_data = load_regional_data()
        if source_data.empty:
            raise HTTPException(
                status_code=503,
                detail="Regional source data is unavailable for model explanations.",
            )

        result = get_regional_risk_global_importance(
            load_regional_risk_model(),
            source_data.head(200),
        )
        return _figure_result_to_json(result)
    except HTTPException:
        raise
    except (FileNotFoundError, RuntimeError) as exc:
        logger.error("Global regional explanation error: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="Regional risk model is unavailable for explanations.",
        ) from exc


@app.post("/fuel-weather/explain")
def explain_fuel_weather(payload: FuelWeatherPredictionRequest):
    input_data = payload.model_dump(
        by_alias=True,
        exclude_unset=True,
        exclude_none=True,
    )
    input_data.pop("fuel_price_per_liter", None)
    if not input_data:
        raise HTTPException(status_code=422, detail="Provide fuel prediction input features.")

    try:
        result = explain_fuel_prediction(load_fuel_model(), input_data)
        return _figure_result_to_json(result)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (FileNotFoundError, RuntimeError) as exc:
        logger.error("Fuel explanation error: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="Fuel model is unavailable for explanations.",
        ) from exc


@app.post(
    "/rag/query",
    response_model=RAGQueryResponse,
)
def query_knowledge_base(payload: RAGQueryRequest):
    """Search the local knowledge base and return matching source sections."""
    if not payload.query or not payload.query.strip():
        raise HTTPException(
            status_code=422,
            detail="Query string cannot be empty or whitespace only.",
        )

    try:
        result = ask_assistant(payload.query, top_k=payload.top_k)
    except (ImportError, RuntimeError) as exc:
        logger.error("RAG retrieval error: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="Knowledge base index or retrieval service is unavailable.",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error during RAG retrieval.")
        raise HTTPException(
            status_code=500,
            detail="Knowledge base retrieval failed unexpectedly.",
        ) from exc

    return RAGQueryResponse(**result)


@app.get("/rag/health")
def rag_health():
    """
    Check whether the FAISS vector index and embedding model are ready.

    Returns real readiness state — not just whether Markdown files exist.
    The status is 'ready' only when the FAISS index is built and the
    embedding model can be loaded.
    """
    try:
        rag_status = get_rag_status()
    except Exception as exc:
        logger.exception("RAG health check failed.")
        raise HTTPException(
            status_code=503,
            detail="RAG health check failed unexpectedly.",
        ) from exc

    docs = load_knowledge_documents()
    doc_filenames = [document["filename"] for document in docs]
    documents = [
        {
            "filename": document["filename"],
            "title": document["title"],
            "section_count": len(document["sections"]),
        }
        for document in docs
    ]

    return {
        "status": "ready" if rag_status["ready"] else "not_ready",
        "index_ready": rag_status["ready"],
        "vector_count": rag_status["vector_count"],
        "embedding_model": rag_status["model_name"],
        "index_message": rag_status["message"],
        "documents_loaded": doc_filenames,
        "document_count": len(doc_filenames),
        "documents": documents,
    }

@app.post('/xgboost/{domain}/predict')
def xgboost_prediction(domain: str, payload: dict):
    from ml.xgboost_prediction import predict_xgboost
    schemas = {'regional': RegionalRiskPredictionRequest, 'inventory': InventoryPredictionRequest, 'fuel': FuelWeatherPredictionRequest}
    if domain not in schemas:
        raise HTTPException(status_code=404, detail='Unknown prediction domain')
    try:
        data = schemas[domain](**payload).model_dump(by_alias=True, exclude_unset=True, exclude_none=True)
        if not data:
            raise ValueError('Provide prediction features')
        return predict_xgboost(domain, data)
    except (ValueError, TypeError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        logger.exception('XGBoost prediction failed')
        raise HTTPException(status_code=503, detail='XGBoost artifact unavailable or incompatible') from error
