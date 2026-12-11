# SupplyIQ

SupplyIQ is a local supply-chain dashboard for exploring delivery risk,
inventory, suppliers, and fuel records. The project uses Streamlit for the
dashboard and FastAPI for predictions, simulations, model explanations, and
knowledge-base search.

## Features

- Executive, regional, inventory, supplier, and fuel dashboards.
- Regional late-delivery risk, inventory demand, and fuel-consumption
  predictions.
- What-if comparisons for shipping, inventory, and fuel scenarios.
- CSV exports for source data and model assessments.
- SHAP model explanations and model-performance information.
- A local retrieval-based assistant that cites knowledge-base documents.

## Project structure

```text
SupplyIQ/
├── .streamlit/
│   └── config.toml
├── frontend/
│   ├── app.py
│   ├── api.py
│   ├── components/
│   └── pages/
├── backend/
│   ├── main.py
│   └── schemas.py
├── analytics/
├── ml/
│   ├── regional_risk/
│   ├── inventory_supplier/
│   ├── fuel_weather/
│   ├── candidate_models.py
│   └── explainability.py
├── models/
├── data/
│   ├── raw/
│   └── processed/
│       └── rag_index/
├── rag/
├── knowledge_base/
├── config/
│   └── settings.py
├── shared/
├── scripts/
├── tests/
├── requirements.txt
└── README.md
```

The original dataset backup in `data/backup/` is preserved but is not used by
the application.

The existing domain-specific ML folders are kept so saved Joblib models and
their preprocessing code continue to work together. Training runs only when a
training script is started; normal application startup loads saved artifacts.

## Data sources

The three CSV datasets remain separate:

1. **DataCo Supply Chain** — historical orders and delivery outcomes.
2. **Retail Supply Chain Analytics** — inventory, supplier, and demand fields.
   The demand target used by the demonstration model is synthetic.
3. **Fuel, Weather and Logistics** — trip and fuel records marked as synthetic
   demonstration values.

The application does not treat the synthetic values or their model metrics as
real-world performance. Original raw files are read without being modified.

## Machine-learning models

- Regional delivery risk: `RandomForestClassifier` with time/group-aware
  validation and post-fulfillment fields excluded.
- Inventory demand: `HistGradientBoostingRegressor`, with original and
  synthetic model artifacts clearly distinguished.
- Fuel consumption: `HistGradientBoostingRegressor` trained on demonstration
  data.
- XGBoost candidate artifacts and training scripts are retained for comparison;
  they do not replace the active production models.

Saved metadata reports cross-validation estimates, not an untouched final-test
score or a guarantee of future performance.

## RAG assistant

The backend reads Markdown files from `knowledge_base/`, splits them into
sections, embeds them with Sentence Transformers (`all-MiniLM-L6-v2`), and
searches the FAISS index. Results include source names and excerpts. If the
index is unavailable, the existing keyword search fallback is used. The
assistant does not call a generative LLM or an external LLM API. The embedding
model may need to download the first time it is used.

## Install and run

Use Python 3.10 or newer. From the project root, install the required packages:

```powershell
python -m pip install -r requirements.txt
```

Start the backend in Terminal 1:

```powershell
python -m uvicorn backend.main:app --reload
```

Start the dashboard in Terminal 2:

```powershell
python -m streamlit run frontend/app.py
```

The API uses `http://127.0.0.1:8000`; its interactive documentation is at
`http://127.0.0.1:8000/docs`. Streamlit normally opens at
`http://localhost:8501`.

The frontend makes simple HTTP requests to FastAPI for model predictions,
assessment reports, scenario calculations, model information, and RAG search.
Source-data dashboards continue to read the project's CSV files.

## Retrain models (optional)

The included model artifacts are ready to use. To prepare datasets and train
the production models:

```powershell
python scripts/prepare_datasets.py
python scripts/train_all_models.py
```

To train one production model, add its domain name:

```powershell
python scripts/train_all_models.py --model regional_risk
python scripts/train_all_models.py --model inventory_supplier
python scripts/train_all_models.py --model fuel_weather
```

Candidate XGBoost models can be trained separately:

```powershell
python scripts/train_xgboost_candidates.py
```

## Run tests

```powershell
python -m pytest tests -q
```

## Known limitations

- Inventory demand and fuel predictions use synthetic demonstration targets
  and require validation with real operational data.
- Regional cross-validation metrics are estimates and are not a final holdout
  result.
- Fuel calculations use provided trip inputs; no live weather, GPS, or route
  optimization service is connected.
- The backend must be running for predictions, simulations, model explanations,
  and assistant queries. The dashboard displays a connection error when it is
  unavailable.
