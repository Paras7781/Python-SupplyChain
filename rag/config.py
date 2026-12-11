"""RAG settings for retrieval, document chunking, and model providers."""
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