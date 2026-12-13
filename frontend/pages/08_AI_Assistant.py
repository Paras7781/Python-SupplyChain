"""Interactive Knowledge-Base AI Assistant powered by FAISS vector search."""
from __future__ import annotations

import html
import streamlit as st

from frontend.components.cards import render_disclaimer, render_metric_card
from frontend.components.navigation import render_page_header, render_sidebar_header
from frontend.api import get_api_data, post_api_data


def render_sources(sources, expanded):
    with st.expander(
        f"📚 Retrieved Knowledge Sources ({len(sources)} sections)",
        expanded=expanded,
    ):
        for index, source in enumerate(sources, start=1):
            score = source.get("score", 0.0)
            if isinstance(score, float):
                score_text = f"{score:.3f}"
            else:
                score_text = str(score)
            st.markdown(
                f"""
                <div style="background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.08);border-left:3px solid #22D3EE;border-radius:8px;padding:10px 14px;margin-bottom:10px;">
                  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
                    <strong style="color:#22D3EE;font-size:13px;">[{index}] {html.escape(source.get('filename', ''))} — {html.escape(source.get('section_heading', ''))}</strong>
                    <span style="background:rgba(34,211,238,0.12);color:#75DDEB;padding:2px 8px;border-radius:4px;font-size:11px;font-weight:600;">Score: {score_text}</span>
                  </div>
                  <div style="color:#C6D2E0;font-size:12px;line-height:1.5;white-space:pre-wrap;">{html.escape(source.get('excerpt', ''))}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


st.set_page_config(page_title="AI Assistant - SupplyIQ", page_icon="🤖", layout="wide")
render_sidebar_header("assistant")
render_page_header(
    "Module 06 · Knowledge Intelligence",
    "Supply chain AI assistant",
    "Query business rules, model methodologies, data dictionaries, and operational constraints grounded in verified documentation.",
)

render_disclaimer(
    "DOCUMENTATION-GROUNDED RETRIEVAL: Answers are synthesized from retrieved sections of the SupplyIQ knowledge base "
    "using sentence-transformers (all-MiniLM-L6-v2) and a FAISS FlatIP vector index. "
    "Answers use retrieved Markdown excerpts and local LLM generation when available. Check generated claims against the displayed sources."
)

# ── Knowledge Base Status KPIs ──────────────────────────────────────────────
try:
    rag_status = get_api_data("/rag/health")
except RuntimeError as error:
    st.error(f"Could not connect to the SupplyIQ knowledge service: {error}")
    st.stop()

doc_list = rag_status["documents"]
doc_count = rag_status["document_count"]

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_metric_card(
        "FAISS Index State",
        "Ready" if rag_status.get("index_ready") else "Offline",
        delta=f"{rag_status.get('vector_count', 0)} Chunks Indexed",
        help_text="Indexed section chunks stored in data/processed/rag_index/.",
    )
with k2:
    render_metric_card(
        "Embedding Model",
        rag_status["embedding_model"],
        delta="384 Dimensions (L2 Norm)",
        help_text="Sentence Transformers CPU-optimized dense vector embeddings.",
    )
with k3:
    render_metric_card(
        "Knowledge Documents",
        f"{doc_count} Files",
        delta="Verified Markdown",
        help_text="Source documents loaded from knowledge_base/.",
    )
with k4:
    render_metric_card(
        "Retrieval Mechanism",
        "FAISS FlatIP",
        delta="Cosine Similarity",
        help_text="Exact inner-product search on L2-normalized embeddings.",
    )

st.markdown("---")

# ── Sidebar & Configuration ─────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Assistant Settings")
    top_k = st.slider("Top Sources to Retrieve", min_value=1, max_value=5, value=3, step=1, key="rag_top_k")
    st.caption("Controls how many relevant document sections are evaluated for each query.")
    if st.button("Clear Conversation History", type="secondary", width="stretch", key="btn_clear_history"):
        st.session_state["rag_chat_history"] = []
        st.rerun()

    with st.expander("Indexed Source Documents", expanded=False):
        for doc in doc_list:
            st.markdown(
                f"📄 **`{doc['filename']}`**\n"
                f"_{doc['title']}_ ({doc['section_count']} sections)"
            )

# ── Suggested Questions ─────────────────────────────────────────────────────
st.subheader("Explore the Knowledge Base")
st.caption("Click any suggested prompt or type your own question below.")

suggested_queries = [
    "What is the inventory reorder level logic?",
    "What model is used for late delivery risk and which features does it use?",
    "What is the fuel model's data provenance?",
    "What zero-leakage constraints are applied to regional risk?",
    "What are the vendor reliability classification thresholds?",
]

selected_prompt = None
sq_cols = st.columns(len(suggested_queries))
for i, (col, q_text) in enumerate(zip(sq_cols, suggested_queries)):
    with col:
        if st.button(q_text, key=f"btn_sq_{i}", width="stretch"):
            selected_prompt = q_text

# ── Conversation State ──────────────────────────────────────────────────────
if "rag_chat_history" not in st.session_state:
    st.session_state["rag_chat_history"] = []

# Render chat history
for message in st.session_state["rag_chat_history"]:
    role = message["role"]
    with st.chat_message(role):
        st.markdown(message["content"])
        if role == "assistant" and "sources" in message and message["sources"]:
            render_sources(message["sources"], expanded=False)

# ── Chat Input & Execution ──────────────────────────────────────────────────
user_input = st.chat_input("Ask a question about SupplyIQ operations, models, or data...")
prompt_to_run = selected_prompt or user_input

if prompt_to_run:
    # Append user question to history
    st.session_state["rag_chat_history"].append({"role": "user", "content": prompt_to_run})
    with st.chat_message("user"):
        st.markdown(prompt_to_run)

    # Process query with spinner
    with st.chat_message("assistant"):
        with st.spinner("Searching FAISS vector index and synthesizing grounded answer..."):
            try:
                result = post_api_data(
                    "/rag/query",
                    {"query": prompt_to_run, "top_k": int(top_k)},
                )
            except (ImportError, RuntimeError, ValueError) as err:
                st.error(f"Knowledge-base search failed: {err}")
                st.stop()
            answer = result["answer"]
            sources = result["sources"]
            method = result["retrieval_method"]
            if method == "vector_faiss":
                method_label = "FAISS Vector Search"
            else:
                method_label = "Keyword Search (FAISS index unavailable)"

            generation = result.get("generation_method", "retrieval_only")
            method_label += " · " + ("Ollama LLM" if generation == "ollama_llm" else "Retrieval-only fallback")
            st.markdown(answer)
            st.caption(f"Retrieved via: **{method_label}** · Sources matched: **{len(sources)}**")

            if sources:
                render_sources(sources, expanded=True)

            # Record in history
            st.session_state["rag_chat_history"].append({
                "role": "assistant",
                "content": answer,
                "sources": sources,
                "method": method_label,
            })
            if selected_prompt:
                st.rerun()
