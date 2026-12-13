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
├── analytics/ (regional_analysis.py, inventory_analysis.py, fuel_analysis.py, data_validation.py)
├── ml/ (regional_model.py, inventory_model.py, fuel_model.py, candidate_models.py, xgboost_prediction.py, explainability.py, model_validation.py)
├── backend/ (main.py, schemas.py)
├── frontend/ (app.py, api.py, components/, pages/)
├── rag/ (ingest.py, vector_store.py, engine.py, llm.py)
├── data/ (raw/, processed/, backup/)
├── models/
├── knowledge_base/
├── scripts/
├── tests/
├── requirements.txt
└── README.md
```

The original dataset backup in `data/backup/` is preserved but is not used by
the application.

Each domain has one analytics file and one ML file. Training runs only when a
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
assistant attempts local Ollama generation using the retrieved excerpts. If unavailable, it returns a clearly labelled retrieval-only response. The embedding model may need to download the first time it is used.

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

## XGBoost and local LLM upgrade

On Risk Prediction, enable **Also run XGBoost comparison** before submitting a form. The original prediction and explanation remain unchanged. The additional prediction calls `/xgboost/{regional|inventory|fuel}/predict` using the existing fitted XGBoost artifacts (`XGBClassifier` for regional risk with CV Acc 71.1% / ROC-AUC 0.759; `XGBRegressor` for synthetic inventory demand with CV R² 0.9289 / MAE 24.28; `XGBRegressor` for synthetic fuel consumption with CV R² 0.9473 / MAE 2.53 L).

Install Ollama separately, run `ollama pull llama3.2:3b`, and start `ollama serve` if needed. The assistant sends retrieved excerpts to the local service. Source references are taken from retrieval, not generated by the LLM. Generated text can still contain errors.

Dataset paths and pandas.read_csv calls are in the three domain analytics files. The config and shared directories were removed. See `VERIFICATION.md` for verified results and limitations.

## Model compatibility
All production models (`models/*.joblib`) and XGBoost candidate models (`models/candidates/*.joblib`) have been trained and verified in the active environment (`Python 3.12.0`, `scikit-learn 1.10.0`, `xgboost 3.4.1`). If you upgrade scikit-learn or XGBoost later, retrain using `python scripts/train_all_models.py`, `python scripts/train_synthetic_inventory_demand_model.py`, and `python scripts/train_xgboost_candidates.py`.
