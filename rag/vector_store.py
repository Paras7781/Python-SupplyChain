"""
Vector-store setup and embedding utilities for semantic document search.

This module provides:
- get_embedding_model()  : load/cache the sentence-transformers model
- embed_texts()          : embed a list of strings → float32 numpy array
- embed_single()         : embed one string → 1-D float32 array
- build_faiss_index()    : create a FAISS FlatIP index from embeddings
- save_index()           : write index + metadata to disk
- load_index()           : read index + metadata from disk
- search_index()         : find top-k nearest neighbours in the index
- build_vector_index()   : orchestrate a full index build from knowledge_base/
- needs_rebuild()        : detect whether source documents changed
- reload_cached_index()  : clear module-level cache so next call reloads disk

Design decisions:
  - Model: all-MiniLM-L6-v2 (22 MB, CPU-only, 384-dim embeddings, fast)
  - Index type: FlatIP (exact inner-product search = cosine similarity after L2
    normalisation). FlatIP is correct for a small corpus (< 10 000 chunks).
  - Embeddings are L2-normalised so inner-product equals cosine similarity.
  - The FAISS binary and a JSON metadata file are both stored in data/processed/
    rag_index/ so they persist across API restarts without re-embedding.
  - A SHA-256 hash of all knowledge-base file contents detects stale indexes.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
import threading
from typing import Optional

import numpy as np

from pathlib import Path

# ── Embedding model ─────────────────────────────────────────────────────────
# Lightweight 22 MB sentence-transformers model, runs on CPU, no GPU needed.
# Downloaded automatically from Hugging Face on first use.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Dimension produced by all-MiniLM-L6-v2 — FAISS index is sized to this.
EMBEDDING_DIM = 384

# ── Paths ───────────────────────────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Where the knowledge-base Markdown files live
KNOWLEDGE_BASE_DIR = _PROJECT_ROOT / "knowledge_base"

# Persist FAISS index inside data/processed/ alongside the CSV model artifacts.
# These are generated data files, not source code — permitted per requirements.
INDEX_DIR = _PROJECT_ROOT / "data" / "processed" / "rag_index"

FAISS_INDEX_PATH = INDEX_DIR / "knowledge_base.faiss"
METADATA_PATH    = INDEX_DIR / "section_metadata.json"
KB_HASH_PATH     = INDEX_DIR / "kb_hash.txt"

# ── Retrieval ───────────────────────────────────────────────────────────────
DEFAULT_TOP_K = 3

# Minimum cosine similarity for a section to be included in results.
# Range -1 to 1; 0.0 means accept everything, 0.25 filters near-random noise.
SIMILARITY_THRESHOLD = 0.25

# Maximum characters shown for each section excerpt in API responses
MAX_EXCERPT_CHARS = 800

logger = logging.getLogger(__name__)

# Module-level locks for concurrency safety
_model_lock = threading.Lock()
_index_lock = threading.Lock()

# Module-level cache: loaded once, reused on every query
_embedding_model = None
_faiss_index = None
_faiss_metadata: list[dict] | None = None


# ── Embedding model ────────────────────────────────────────────────────────


def get_embedding_model():
    """
    Load and cache the sentence-transformers embedding model.

    The model is downloaded from Hugging Face on the very first call (~22 MB).
    All subsequent calls return the already-loaded model immediately.

    Raises
    ------
    ImportError  if sentence-transformers is not installed.
    RuntimeError if the model cannot be downloaded or loaded.
    """
    global _embedding_model
    if _embedding_model is not None:
        return _embedding_model

    with _model_lock:
        if _embedding_model is not None:
            return _embedding_model

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "The 'sentence-transformers' package is required for FAISS vector search. "
                "Install it with:  pip install sentence-transformers"
            ) from exc

        logger.info("Loading embedding model: %s", EMBEDDING_MODEL_NAME)
        try:
            model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load embedding model '{EMBEDDING_MODEL_NAME}'. "
                "Ensure you have an internet connection for the first download, "
                f"or place the model files locally. Error: {exc}"
            ) from exc

        _embedding_model = model
        logger.info("Embedding model loaded successfully.")
        return _embedding_model


def embed_texts(texts: list[str]) -> np.ndarray:
    """
    Embed a list of strings into a 2-D float32 numpy array.

    Each row is the L2-normalised embedding for the corresponding text string.
    Normalization ensures inner-product search = cosine similarity in FAISS.

    Parameters
    ----------
    texts : list of non-empty strings

    Returns
    -------
    np.ndarray of shape (len(texts), EMBEDDING_DIM), dtype float32
    """
    if not texts:
        raise ValueError("Cannot embed an empty list of texts.")

    model = get_embedding_model()
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=False,
        normalize_embeddings=True,  # L2-normalize → inner-product = cosine
    )
    return embeddings.astype(np.float32)


def embed_single(text: str) -> np.ndarray:
    """Embed one string; return a 1-D float32 array of shape (DIM,)."""
    return embed_texts([text])[0]


# ── FAISS index ────────────────────────────────────────────────────────────


def build_faiss_index(embeddings: np.ndarray):
    """
    Create a FAISS FlatIP index and add all embeddings to it.

    FlatIP = exact inner-product search.  After L2 normalisation, this equals
    cosine similarity.  FlatIP is appropriate for small corpora (< 10 k chunks).

    Parameters
    ----------
    embeddings : np.ndarray of shape (N, DIM), dtype float32

    Returns
    -------
    faiss.IndexFlatIP with all N embeddings already added.
    """
    try:
        import faiss
    except ImportError as exc:
        raise ImportError(
            "The 'faiss-cpu' package is required for vector search. "
            "Install it with:  pip install faiss-cpu"
        ) from exc

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    logger.info("FAISS FlatIP index built: %d vectors, dim=%d.", index.ntotal, dim)
    return index


def save_index(index, metadata: list[dict], index_path: Path, metadata_path: Path) -> None:
    """
    Write the FAISS binary and the aligned section-metadata JSON to disk.
    Uses atomic file replacement via temporary files so readers never observe
    a partially-written or mismatched index.

    Parameters
    ----------
    index         : faiss.IndexFlatIP
    metadata      : list of dicts, one per section, same order as FAISS IDs
    index_path    : destination .faiss file path
    metadata_path : destination .json file path
    """
    try:
        import faiss
    except ImportError as exc:
        raise ImportError("faiss-cpu required to save the index.") from exc

    index_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_index_path = index_path.with_name(f"{index_path.name}.tmp")
    tmp_meta_path = metadata_path.with_name(f"{metadata_path.name}.tmp")

    try:
        faiss.write_index(index, str(tmp_index_path))
        with open(tmp_meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

        os.replace(tmp_index_path, index_path)
        os.replace(tmp_meta_path, metadata_path)
        logger.info("FAISS index and metadata saved atomically to %s and %s", index_path, metadata_path)
    finally:
        if tmp_index_path.exists():
            try:
                tmp_index_path.unlink()
            except OSError:
                pass
        if tmp_meta_path.exists():
            try:
                tmp_meta_path.unlink()
            except OSError:
                pass


def load_index(index_path: Path, metadata_path: Path):
    """
    Load the FAISS binary and section-metadata JSON from disk.

    Returns (index, metadata_list).  Raises FileNotFoundError if either file
    is missing, or RuntimeError if reading fails or vector and metadata counts do not match.
    """
    try:
        import faiss
    except ImportError as exc:
        raise ImportError("faiss-cpu required to load the index.") from exc

    if not index_path.exists():
        raise FileNotFoundError(
            f"FAISS index not found at {index_path}. "
            "Build it first by calling build_vector_index() or running:\n"
            "  python -m rag.vector_store"
        )
    if not metadata_path.exists():
        raise FileNotFoundError(f"Section metadata not found at {metadata_path}.")

    try:
        index = faiss.read_index(str(index_path))
    except Exception as exc:
        raise RuntimeError(f"Failed to read FAISS index from {index_path}: {exc}") from exc

    try:
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    except Exception as exc:
        raise RuntimeError(f"Failed to parse metadata JSON from {metadata_path}: {exc}") from exc

    if not isinstance(metadata, list) or index.ntotal != len(metadata):
        count_desc = len(metadata) if isinstance(metadata, list) else "non-list"
        raise RuntimeError(
            f"Index has {index.ntotal} vectors but metadata has {count_desc} entries. "
            "Rebuild the index by calling build_vector_index(force=True)."
        )
    logger.info("FAISS index loaded ← %s  (%d vectors)", index_path, index.ntotal)
    return index, metadata


def search_index(index, metadata: list[dict], query_embedding: np.ndarray, top_k: int) -> list[dict]:
    """
    Search the FAISS index and return top-k results with metadata.

    Parameters
    ----------
    index          : faiss.IndexFlatIP
    metadata       : list of section metadata dicts, aligned with FAISS IDs
    query_embedding: float32 numpy array of shape (DIM,)
    top_k          : number of results to return

    Returns
    -------
    list of dicts with all metadata keys plus a 'score' float (cosine similarity)
    """
    if top_k <= 0 or index.ntotal == 0:
        return []

    # FAISS search needs shape (1, DIM) for a single query
    query_vec = query_embedding.reshape(1, -1).astype(np.float32)
    D, I = index.search(query_vec, top_k)

    results = []
    for score, idx in zip(D[0], I[0]):
        if idx == -1:
            continue  # FAISS pads with -1 when fewer than top_k vectors exist
        if score < SIMILARITY_THRESHOLD:
            continue
        if 0 <= idx < len(metadata):
            section = dict(metadata[idx])   # copy to avoid mutating the cache
            section["score"] = float(score)
            results.append(section)
    return results


# ── Module-level index cache helpers ──────────────────────────────────────


def get_cached_index():
    """
    Return (index, metadata) from the module-level cache, loading from disk
    the first time. Subsequent calls return immediately without disk I/O.
    Thread-safe.

    Raises FileNotFoundError / RuntimeError if the index is missing or corrupt.
    """
    global _faiss_index, _faiss_metadata
    if _faiss_index is not None:
        return _faiss_index, _faiss_metadata

    with _index_lock:
        if _faiss_index is not None:
            return _faiss_index, _faiss_metadata
        _faiss_index, _faiss_metadata = load_index(FAISS_INDEX_PATH, METADATA_PATH)
        return _faiss_index, _faiss_metadata


def reload_cached_index() -> None:
    """
    Clear the module-level cache so the next call to get_cached_index() reloads
    the index from disk. Thread-safe. Call this after rebuilding the index.
    """
    global _faiss_index, _faiss_metadata
    with _index_lock:
        _faiss_index = None
        _faiss_metadata = None


# ── Knowledge-base hash (change detection) ────────────────────────────────


def _compute_kb_hash(knowledge_base_dir: Path) -> str:
    """Compute a SHA-256 of all Markdown file contents to detect changes."""
    h = hashlib.sha256()
    for md_file in sorted(knowledge_base_dir.glob("*.md")):
        try:
            h.update(md_file.name.encode())
            h.update(md_file.read_bytes())
        except OSError:
            pass
    return h.hexdigest()


def needs_rebuild(knowledge_base_dir: Path, index_dir: Path,
                  faiss_path: Path, meta_path: Path) -> bool:
    """
    Return True when the FAISS index is missing or the knowledge-base documents
    have changed since the last build.
    """
    if not faiss_path.exists() or not meta_path.exists():
        return True
    hash_file = index_dir / "kb_hash.txt"
    if not hash_file.exists():
        return True
    stored = hash_file.read_text(encoding="utf-8").strip()
    current = _compute_kb_hash(knowledge_base_dir)
    return current != stored


# ── Full index build ───────────────────────────────────────────────────────


def build_vector_index(force: bool = False) -> None:
    """
    Build (or rebuild) the FAISS index from all Markdown files in knowledge_base/.

    Steps
    -----
    1. Check whether the index needs rebuilding via KB content hash.
    2. Load documents with rag.ingest.load_knowledge_documents().
    3. Flatten documents into (heading, body) sections.
    4. Embed each section using the sentence-transformer model.
    5. Create a FAISS FlatIP index and add all embeddings.
    6. Save the FAISS binary and metadata JSON to data/processed/rag_index/.
    7. Write the KB content hash to detect future changes.

    Parameters
    ----------
    force : bool
        If True, rebuild even when the index appears up-to-date.
    """
    from rag.ingest import load_knowledge_documents

    if not force and not needs_rebuild(KNOWLEDGE_BASE_DIR, INDEX_DIR,
                                       FAISS_INDEX_PATH, METADATA_PATH):
        print("FAISS index is already up to date. Use force=True to rebuild.")
        return

    print("Loading knowledge-base documents...")
    docs = load_knowledge_documents()
    if not docs:
        raise RuntimeError(
            f"No Markdown documents found in {KNOWLEDGE_BASE_DIR}. "
            "Ensure the knowledge_base/ folder is populated."
        )

    # Build flat list of (text_to_embed, metadata_dict) pairs
    section_texts: list[str] = []
    section_meta: list[dict] = []

    for doc in docs:
        for heading, body in doc["sections"]:
            if not body.strip():
                continue
            # Include the heading in the embedded text for better context
            text_to_embed = f"{heading}\n{body}" if heading else body
            section_texts.append(text_to_embed)
            section_meta.append({
                "filename": doc["filename"],
                "document_title": doc["title"],
                "section_heading": heading,
                "excerpt": body[:MAX_EXCERPT_CHARS],
            })

    if not section_texts:
        raise RuntimeError("Documents loaded but contained no non-empty sections.")

    n = len(section_texts)
    print(f"Generating embeddings for {n} sections (model: all-MiniLM-L6-v2)...")
    embeddings = embed_texts(section_texts)

    print("Building FAISS FlatIP index...")
    index = build_faiss_index(embeddings)

    print("Saving index and metadata...")
    with _index_lock:
        save_index(index, section_meta, FAISS_INDEX_PATH, METADATA_PATH)

        # Persist the KB hash so we can detect future document changes
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        KB_HASH_PATH.write_text(
            _compute_kb_hash(KNOWLEDGE_BASE_DIR), encoding="utf-8"
        )

        # Clear cache so the next query picks up the fresh index
        _faiss_index = None
        _faiss_metadata = None

    print(
        f"\nDone. Indexed {index.ntotal} sections from {len(docs)} documents.\n"
        f"Index saved to: {FAISS_INDEX_PATH}"
    )


# ── CLI entry-point ────────────────────────────────────────────────────────
# Run with:  python -m rag.vector_store [--force]

if __name__ == "__main__":
    import sys
    import logging as _logging
    _logging.basicConfig(level=_logging.INFO, format="%(levelname)s: %(message)s")
    build_vector_index(force="--force" in sys.argv)