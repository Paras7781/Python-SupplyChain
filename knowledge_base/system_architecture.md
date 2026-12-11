# SupplyIQ System Architecture

SupplyIQ is a local supply-chain dashboard with a Streamlit frontend and a
FastAPI backend. The frontend sends HTTP requests to the backend for model
predictions, fuel estimates, model explanations, and knowledge-base searches.

```text
┌──────────────────────┐
│ Streamlit frontend   │
│ frontend/app.py      │
│ nine dashboard pages │
└──────────┬───────────┘
           │ HTTP on localhost
┌──────────▼───────────┐
│ FastAPI backend      │
│ backend/main.py      │
└──┬───────────────┬───┘
   │               │
┌──▼────────┐  ┌───▼────────────┐
│ Analytics │  │ ML models      │
│ and CSVs  │  │ and explainers │
└───────────┘  └────────────────┘
   │
┌──▼─────────────┐
│ Local RAG      │
│ FAISS + source │
│ documents      │
└────────────────┘
```

The backend validates request fields and calls the existing analytics, model,
or RAG functions. Model artifacts remain in `models/`; the model training
scripts can recreate them. The Streamlit pages read the original datasets for
source-backed tables and charts. Normal application use does not modify the
raw CSV files.

The knowledge assistant embeds Markdown sections from `knowledge_base/` with
Sentence Transformers and retrieves matching sections from the FAISS index in
`data/processed/rag_index/`. Retrieved answers include their source documents.
If the vector index is unavailable, the assistant can fall back to keyword
search.

The fuel dataset and the inventory demand training target contain synthetic
demonstration values. Their outputs are not validated live operating results.
