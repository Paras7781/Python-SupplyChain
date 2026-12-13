"""RAG engine for retrieving relevant knowledge and composing grounded answers."""
import re

from rag.ingest import load_knowledge_documents


def _tokenize(text: str) -> set[str]:
    """
    Turn a string into a set of lowercase word tokens.
    This is used for simple keyword matching (no external NLP library needed).
    """
    # Split on anything that is not a letter or digit
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    # Remove very short words (1-2 chars) to reduce noise
    return {w for w in words if len(w) >= 3}


def _score_section(query_tokens: set[str], section_text: str) -> int:
    """
    Count how many query tokens appear in a section's text.
    Higher score = better match.
    """
    section_tokens = _tokenize(section_text)
    return len(query_tokens & section_tokens)


def retrieve(query: str, top_k: int = 3) -> list[dict]:
    """
    Find the most relevant knowledge-base sections for a query string.

    This is a deterministic keyword-overlap retrieval (no LLM, no embeddings).
    We score each section in each document by how many query words appear in it,
    then return the top_k highest-scoring sections.

    Parameters
    ----------
    query   : The user's question or search string.
    top_k   : Maximum number of result sections to return.

    Returns
    -------
    A list of dicts with keys:
      - 'filename'     : Source markdown file name
      - 'document_title': Document title
      - 'section_heading': Heading of the matching section
      - 'excerpt'      : The text of the matching section
      - 'score'        : Number of overlapping keyword tokens
    """
    query_tokens = _tokenize(query)

    if not query_tokens:
        return []

    documents = load_knowledge_documents()
    candidates = []

    for doc in documents:
        for heading, body in doc["sections"]:
            if not body:
                continue
            # Score against heading + body combined
            combined = heading + " " + body
            score = _score_section(query_tokens, combined)
            if score > 0:
                candidates.append({
                    "filename": doc["filename"],
                    "document_title": doc["title"],
                    "section_heading": heading,
                    "excerpt": body[:800],  # limit excerpt length for API response
                    "score": score,
                })

    # Sort by score descending, then by document name for determinism
    candidates.sort(key=lambda r: (-r["score"], r["filename"]))

    return candidates[:top_k]


def compose_answer(query: str, results: list[dict]) -> str:
    """
    Build a grounded plain-text answer from retrieved sections.

    We do NOT use an LLM. We state clearly what the knowledge base says
    and point to the source documents.

    If results is empty we return an honest no-match message.
    """
    if not results:
        return (
            "The SupplyIQ knowledge base does not contain enough information "
            "to answer this question. Please consult the project documentation "
            "or the data source files directly."
        )

    # Build a simple answer summary from top results
    lines = [
        f"Based on the SupplyIQ knowledge base, here is what was found for: \"{query}\"\n"
    ]
    for i, r in enumerate(results, start=1):
        heading = r["section_heading"] or "(Introduction)"
        lines.append(
            f"[{i}] Source: {r['filename']} — {heading}\n"
            f"{r['excerpt']}\n"
        )

    lines.append(
        "\nNote: This answer is grounded solely in retrieved knowledge-base "
        "documents. It does not incorporate live data, model predictions, or "
        "external information."
    )
    return "\n".join(lines)


# ── FAISS semantic retrieval ──────────────────────────────────────────────────
#
# The functions below implement genuine vector similarity search using FAISS.
# They live here (in engine.py) alongside the keyword functions so the rest of
# the codebase has a single import point: from rag.engine import retrieve_semantic


def retrieve_semantic(query: str, top_k: int = 3) -> list[dict]:
    """
    Find the most relevant knowledge-base sections using FAISS vector search.

    The query is embedded with sentence-transformers (all-MiniLM-L6-v2) and
    compared against pre-built document embeddings via cosine similarity
    (implemented as inner-product after L2 normalisation).

    This is genuine vector search — it can match sections even when the exact
    query words do not appear in the document text.

    Parameters
    ----------
    query  : Natural language question or search string.
    top_k  : Maximum number of sections to return (1–10).

    Returns
    -------
    list of dicts with keys:
      filename, document_title, section_heading, excerpt, score (float 0–1)

    Raises
    ------
    FileNotFoundError  if the FAISS index has not been built yet.
    ImportError        if faiss-cpu or sentence-transformers are not installed.
    """
    if not query or not query.strip():
        return []

    from rag.vector_store import embed_single, search_index, get_cached_index

    # Load index from disk the first time (cached after that)
    index, metadata = get_cached_index()

    # Embed the query with the same model and L2-normalization used at build time
    query_embedding = embed_single(query.strip())

    # Search FAISS for nearest neighbour sections
    return search_index(index, metadata, query_embedding, top_k)


def reload_index() -> None:
    """
    Clear the in-memory FAISS cache so the next query reloads the index from disk.
    Call this after running build_vector_index() to pick up new embeddings.
    """
    from rag.vector_store import reload_cached_index
    reload_cached_index()


def get_rag_status() -> dict:
    """
    Check whether the FAISS index and embedding model are ready.

    Returns a dict with:
      ready         : True only when both index and model are loadable
      index_exists  : True if the .faiss file exists on disk
      vector_count  : Number of indexed sections (0 if index not loaded)
      model_name    : Name of the embedding model being used
      message       : Human-readable status description
    """
    from rag.vector_store import FAISS_INDEX_PATH, METADATA_PATH, EMBEDDING_MODEL_NAME

    status = {
        "ready": False,
        "index_exists": FAISS_INDEX_PATH.exists() and METADATA_PATH.exists(),
        "vector_count": 0,
        "model_name": EMBEDDING_MODEL_NAME,
        "message": "",
    }

    if not status["index_exists"]:
        status["message"] = (
            "FAISS index not found. Build it with: "
            "python -m rag.vector_store"
        )
        return status

    # Try to load the FAISS index from disk
    try:
        from rag.vector_store import get_cached_index
        index, _ = get_cached_index()
        status["vector_count"] = index.ntotal
    except Exception as exc:
        status["message"] = f"Failed to load FAISS index: {exc}"
        return status

    # Try to load the embedding model (first call downloads ~22 MB)
    try:
        from rag.vector_store import get_embedding_model
        get_embedding_model()
    except Exception as exc:
        status["message"] = f"Embedding model unavailable: {exc}"
        return status

    status["ready"] = True
    status["message"] = (
        f"Ready. {status['vector_count']} sections indexed. "
        f"Model: {EMBEDDING_MODEL_NAME}"
    )
    return status


def ask_assistant(query: str, top_k: int = 3) -> dict:
    """Return a grounded answer and its source sections."""
    if not query or not query.strip():
        raise ValueError("Question cannot be empty.")

    try:
        results = retrieve_semantic(query, top_k=top_k)
        retrieval_method = "vector_faiss"
    except (FileNotFoundError, ImportError, RuntimeError, OSError):
        results = retrieve(query, top_k=top_k)
        retrieval_method = "keyword_fallback"

    answer = compose_answer(query, results)
    generation_method = "retrieval_only"
    if results:
        from rag.llm import generate_answer
        generated = generate_answer(query, results)
        if generated:
            answer = generated
            generation_method = "ollama_llm"

    return {
        "query": query,
        "answer": answer,
        "generation_method": generation_method,
        "sources": results,
        "total_sources_found": len(results),
        "retrieval_method": retrieval_method,
    }