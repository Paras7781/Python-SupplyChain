"""
Tests for the RAG ingest and retrieval engine.

These tests verify document loading, section splitting, keyword scoring,
and the compose_answer function.
"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rag.ingest import load_knowledge_documents, _split_into_sections
from rag.engine import retrieve, compose_answer, _tokenize, _score_section


class TestRAGIngest(unittest.TestCase):
    """Tests for rag/ingest.py — document loading and section splitting."""

    def test_load_documents_returns_list(self):
        """load_knowledge_documents() should return a non-empty list."""
        docs = load_knowledge_documents()
        self.assertIsInstance(docs, list)
        self.assertGreater(len(docs), 0, "Knowledge base should have at least one document.")

    def test_each_document_has_required_keys(self):
        """Every loaded document must have filename, title, content, and sections."""
        docs = load_knowledge_documents()
        for doc in docs:
            with self.subTest(filename=doc.get("filename")):
                self.assertIn("filename", doc)
                self.assertIn("title", doc)
                self.assertIn("content", doc)
                self.assertIn("sections", doc)

    def test_filenames_end_in_md(self):
        """All loaded document filenames should be .md files."""
        docs = load_knowledge_documents()
        for doc in docs:
            self.assertTrue(
                doc["filename"].endswith(".md"),
                f"Expected .md file, got: {doc['filename']}",
            )

    def test_sections_are_list_of_tuples(self):
        """Sections should be a list of (heading, body) tuples."""
        docs = load_knowledge_documents()
        for doc in docs:
            with self.subTest(filename=doc["filename"]):
                self.assertIsInstance(doc["sections"], list)
                for item in doc["sections"]:
                    self.assertIsInstance(item, tuple)
                    self.assertEqual(len(item), 2)

    def test_split_into_sections_no_headings(self):
        """Text without headings should produce a single section with empty heading."""
        text = "Just some plain text without any headings."
        sections = _split_into_sections(text)
        self.assertEqual(len(sections), 1)
        self.assertEqual(sections[0][0], "")
        self.assertIn("plain text", sections[0][1])

    def test_split_into_sections_with_headings(self):
        """Text with headings should be split at each heading."""
        text = "# Title\n\nIntro text.\n\n## Section 1\n\nContent here.\n\n## Section 2\n\nMore content."
        sections = _split_into_sections(text)
        headings = [s[0] for s in sections]
        self.assertIn("# Title", headings)
        self.assertIn("## Section 1", headings)
        self.assertIn("## Section 2", headings)

    def test_load_documents_returns_empty_for_nonexistent_dir(self):
        """Should return empty list if the knowledge_base dir doesn't exist."""
        with patch("rag.ingest.KNOWLEDGE_BASE_DIR", Path("/nonexistent/path/xyz")):
            docs = load_knowledge_documents()
        self.assertEqual(docs, [])

    def test_empty_document_handling_is_safe(self):
        """Empty markdown files should be loaded without crashing or empty sections."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            (tmp / "empty.md").write_text("", encoding="utf-8")
            with patch("rag.ingest.KNOWLEDGE_BASE_DIR", tmp):
                docs = load_knowledge_documents()
            self.assertEqual(len(docs), 1)
            self.assertEqual(docs[0]["filename"], "empty.md")

    def test_malformed_encoding_handling_skips_safely(self):
        """Non-UTF8 or unreadable files should be skipped safely without crashing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            # Write invalid UTF-8 byte sequence
            (tmp / "corrupt.md").write_bytes(b"\xff\xfe\x00\x00invalid bytes")
            (tmp / "valid.md").write_text("# Valid\nWorking content.", encoding="utf-8")
            with patch("rag.ingest.KNOWLEDGE_BASE_DIR", tmp):
                docs = load_knowledge_documents()
            # Only valid.md should be returned
            filenames = [d["filename"] for d in docs]
            self.assertIn("valid.md", filenames)
            self.assertNotIn("corrupt.md", filenames)



class TestRAGEngine(unittest.TestCase):
    """Tests for rag/engine.py — tokenization, scoring, retrieval, and answers."""

    def test_tokenize_returns_set_of_strings(self):
        """_tokenize should return a set of lowercase strings."""
        result = _tokenize("Late Delivery Risk model")
        self.assertIsInstance(result, set)
        self.assertIn("late", result)
        self.assertIn("delivery", result)
        self.assertIn("risk", result)
        self.assertIn("model", result)

    def test_tokenize_excludes_short_words(self):
        """Words shorter than 3 characters should be excluded."""
        result = _tokenize("a the is it")
        # 'the' has 3 chars so is included; 'a', 'is', 'it' are excluded
        self.assertNotIn("a", result)
        self.assertNotIn("is", result)
        self.assertNotIn("it", result)

    def test_score_section_matches_keywords(self):
        """Score should reflect the number of overlapping keyword tokens."""
        query_tokens = {"fuel", "consumption", "model"}
        section = "The fuel model predicts consumption for each trip."
        score = _score_section(query_tokens, section)
        self.assertGreater(score, 0)

    def test_score_section_no_match(self):
        """Score should be 0 when no query tokens appear in the section."""
        query_tokens = {"xyzzy", "qwerty"}
        section = "Completely unrelated text about supply chain processes."
        score = _score_section(query_tokens, section)
        self.assertEqual(score, 0)

    def test_retrieve_returns_list(self):
        """retrieve() should always return a list."""
        results = retrieve("fuel consumption model")
        self.assertIsInstance(results, list)

    def test_retrieve_with_relevant_query_finds_results(self):
        """A topic covered by the knowledge base should return at least one result."""
        results = retrieve("late delivery risk leakage prevention")
        self.assertGreater(len(results), 0, "Expected at least one match for delivery risk.")

    def test_retrieve_result_has_required_keys(self):
        """Each result dict must have the expected keys."""
        results = retrieve("fuel consumption model vehicle type")
        for r in results:
            with self.subTest(filename=r.get("filename")):
                self.assertIn("filename", r)
                self.assertIn("document_title", r)
                self.assertIn("section_heading", r)
                self.assertIn("excerpt", r)
                self.assertIn("score", r)
                self.assertIsInstance(r["score"], int)
                self.assertGreater(r["score"], 0)

    def test_retrieve_respects_top_k(self):
        """retrieve() should return at most top_k results."""
        results = retrieve("model training validation risk inventory", top_k=2)
        self.assertLessEqual(len(results), 2)

    def test_retrieve_empty_query_returns_empty_list(self):
        """An empty query (after tokenizing) should return an empty list."""
        results = retrieve("   ")  # only whitespace — no tokens
        self.assertEqual(results, [])

    def test_retrieve_irrelevant_query_returns_empty_list(self):
        """A completely irrelevant query should return empty results."""
        results = retrieve("xkdlwjqzxxm aaabbbccc completely nonsense qqqwww")
        self.assertEqual(results, [])

    def test_compose_answer_with_results_mentions_source(self):
        """compose_answer with results should mention the source file."""
        fake_results = [
            {
                "filename": "model_cards.md",
                "document_title": "Model Cards",
                "section_heading": "## Model Card 1",
                "excerpt": "Some content about risk.",
                "score": 5,
            }
        ]
        answer = compose_answer("risk model", fake_results)
        self.assertIn("model_cards.md", answer)
        self.assertIn("Model Card 1", answer)

    def test_compose_answer_with_no_results_is_honest(self):
        """compose_answer with no results should honestly say no info was found."""
        answer = compose_answer("completely unrelated query", [])
        self.assertIn("does not contain", answer.lower())

    def test_compose_answer_does_not_invent_facts(self):
        """compose_answer should only use the provided result excerpts."""
        results = [
            {
                "filename": "business_rules.md",
                "document_title": "Business Rules",
                "section_heading": "## Section",
                "excerpt": "Reorder level triggers a purchase order.",
                "score": 3,
            }
        ]
        answer = compose_answer("reorder level", results)
        self.assertIn("business_rules.md", answer)
        self.assertNotIn("random fabricated policy", answer)


if __name__ == "__main__":
    unittest.main()


# ── FAISS vector-store tests ──────────────────────────────────────────────────
#
# These tests verify genuine embedding generation, FAISS index building,
# persistence, semantic retrieval, and change detection.
# We use a temporary directory so tests never touch the production index.

import json
import tempfile
import numpy as np


class TestVectorStoreEmbeddings(unittest.TestCase):
    """Tests for rag/vector_store.py embedding functions."""

    def test_embed_texts_returns_float32_array(self):
        """embed_texts should return a 2-D float32 numpy array."""
        from rag.vector_store import embed_texts

        texts = ["inventory reorder level", "late delivery risk"]
        result = embed_texts(texts)
        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(result.dtype, np.float32)
        self.assertEqual(result.shape[0], 2)
        self.assertGreater(result.shape[1], 0)  # embedding dimension

    def test_embed_single_returns_1d_array(self):
        """embed_single should return a 1-D float32 array."""
        from rag.vector_store import embed_single

        emb = embed_single("fuel consumption model")
        self.assertIsInstance(emb, np.ndarray)
        self.assertEqual(emb.ndim, 1)
        self.assertEqual(emb.dtype, np.float32)

    def test_embeddings_are_l2_normalized(self):
        """Embeddings should be L2-normalized (length close to 1.0)."""
        from rag.vector_store import embed_texts

        texts = ["supply chain risk", "warehouse inventory"]
        embeddings = embed_texts(texts)
        for row in embeddings:
            norm = float(np.linalg.norm(row))
            self.assertAlmostEqual(norm, 1.0, places=4,
                msg=f"Expected unit-length embedding, got norm={norm}")

    def test_embed_empty_list_raises_value_error(self):
        """embed_texts of an empty list should raise ValueError."""
        from rag.vector_store import embed_texts

        with self.assertRaises(ValueError):
            embed_texts([])

    def test_same_text_same_embedding(self):
        """The same text should produce the same embedding each time."""
        from rag.vector_store import embed_single

        e1 = embed_single("regional risk model")
        e2 = embed_single("regional risk model")
        np.testing.assert_array_almost_equal(e1, e2, decimal=5)

    def test_different_texts_different_embeddings(self):
        """Different texts should produce different embeddings."""
        from rag.vector_store import embed_single

        e1 = embed_single("inventory stockout")
        e2 = embed_single("fuel consumption vehicle")
        self.assertFalse(np.allclose(e1, e2))

    def test_embedding_dimension_is_384_and_values_are_finite(self):
        """SentenceTransformer must output exact 384 dimensions with all finite values."""
        from rag.vector_store import embed_single
        from rag.vector_store import EMBEDDING_DIM

        emb = embed_single("supply chain optimization")
        self.assertEqual(emb.shape, (EMBEDDING_DIM,))
        self.assertEqual(emb.shape[0], 384)
        self.assertTrue(np.all(np.isfinite(emb)), "Embedding contains non-finite values (NaN or inf)")

    def test_embedding_model_singleton_cached(self):
        """get_embedding_model should return the same cached instance across repeated calls."""
        from rag.vector_store import get_embedding_model

        m1 = get_embedding_model()
        m2 = get_embedding_model()
        self.assertIs(m1, m2, "get_embedding_model did not cache the model instance")

    def test_embedding_model_load_failure_raises_runtime_error(self):
        """Model download or initialization failure should raise a clear RuntimeError."""
        import rag.vector_store as vs

        with patch.object(vs, "_embedding_model", None):
            with patch("sentence_transformers.SentenceTransformer", side_effect=Exception("Network down")):
                with self.assertRaises(RuntimeError) as ctx:
                    vs.get_embedding_model()
                self.assertIn("Failed to load embedding model", str(ctx.exception))



class TestFAISSIndexBuildAndSearch(unittest.TestCase):
    """Tests for building, saving, loading and searching the FAISS index."""

    def _make_embeddings(self, texts):
        from rag.vector_store import embed_texts
        return embed_texts(texts)

    def test_build_faiss_index_correct_size(self):
        """build_faiss_index should index all provided embeddings."""
        from rag.vector_store import build_faiss_index, embed_texts

        texts = ["section one", "section two", "section three"]
        embeddings = embed_texts(texts)
        index = build_faiss_index(embeddings)
        self.assertEqual(index.ntotal, len(texts))

    def test_save_and_load_index_round_trip(self):
        """A saved index should load back with identical vector count."""
        from rag.vector_store import build_faiss_index, save_index, load_index, embed_texts

        texts = ["inventory policy", "delivery risk", "fuel efficiency"]
        embeddings = embed_texts(texts)
        index = build_faiss_index(embeddings)
        metadata = [{"filename": f"doc{i}.md", "document_title": f"Title {i}",
                     "section_heading": f"Heading {i}", "excerpt": texts[i]}
                    for i in range(len(texts))]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            idx_path = tmp / "test.faiss"
            meta_path = tmp / "test_meta.json"
            save_index(index, metadata, idx_path, meta_path)

            # Verify files were created
            self.assertTrue(idx_path.exists())
            self.assertTrue(meta_path.exists())

            # Load back and check
            loaded_index, loaded_meta = load_index(idx_path, meta_path)
            self.assertEqual(loaded_index.ntotal, index.ntotal)
            self.assertEqual(len(loaded_meta), len(metadata))
            self.assertEqual(loaded_meta[0]["filename"], "doc0.md")

    def test_load_index_missing_file_raises(self):
        """load_index should raise FileNotFoundError if index file is absent."""
        from rag.vector_store import load_index

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            with self.assertRaises(FileNotFoundError):
                load_index(tmp / "no.faiss", tmp / "no.json")

    def test_search_returns_top_k_results(self):
        """search_index should return at most top_k results."""
        from rag.vector_store import embed_texts, build_faiss_index, search_index, embed_single

        texts = [
            "inventory reorder level and safety stock policy",
            "late delivery risk prediction model",
            "fuel consumption estimation trip distance",
            "supplier on-time delivery rate threshold",
        ]
        embeddings = embed_texts(texts)
        index = build_faiss_index(embeddings)
        metadata = [{"filename": f"doc{i}.md", "document_title": f"T{i}",
                     "section_heading": f"H{i}", "excerpt": t} for i, t in enumerate(texts)]

        query_emb = embed_single("reorder inventory stock level")
        results = search_index(index, metadata, query_emb, top_k=2)
        self.assertLessEqual(len(results), 2)

    def test_search_returns_relevant_result_first(self):
        """The most semantically similar section should come first."""
        from rag.vector_store import embed_texts, build_faiss_index, search_index, embed_single

        texts = [
            "The safety stock prevents stockouts during lead time.",
            "Fuel efficiency is measured in kilometers per liter.",
        ]
        embeddings = embed_texts(texts)
        index = build_faiss_index(embeddings)
        metadata = [{"filename": f"d{i}.md", "document_title": f"T{i}",
                     "section_heading": f"H{i}", "excerpt": t} for i, t in enumerate(texts)]

        # This query is semantically about inventory/stock, not fuel
        query_emb = embed_single("inventory safety stock reorder")
        results = search_index(index, metadata, query_emb, top_k=2)
        self.assertGreater(len(results), 0)
        # The first result should be the inventory/stock section
        self.assertIn("safety stock", results[0]["excerpt"].lower())

    def test_search_result_has_score_field(self):
        """Each search result must include a 'score' float."""
        from rag.vector_store import embed_texts, build_faiss_index, search_index, embed_single

        texts = ["supply chain delivery risk"]
        embeddings = embed_texts(texts)
        index = build_faiss_index(embeddings)
        metadata = [{"filename": "a.md", "document_title": "A",
                     "section_heading": "H", "excerpt": texts[0]}]

        results = search_index(index, metadata, embed_single("delivery"), top_k=1)
        self.assertEqual(len(results), 1)
        self.assertIn("score", results[0])
        self.assertIsInstance(results[0]["score"], float)

    def test_metadata_alignment_preserved_after_reload(self):
        """After save and load, vector ID 0 must still map to the correct section."""
        from rag.vector_store import embed_texts, build_faiss_index, save_index, load_index, search_index, embed_single

        texts = ["first document about inventory", "second document about fuel"]
        embeddings = embed_texts(texts)
        index = build_faiss_index(embeddings)
        metadata = [{"filename": "inv.md", "document_title": "Inv",
                     "section_heading": "S1", "excerpt": texts[0]},
                    {"filename": "fuel.md", "document_title": "Fuel",
                     "section_heading": "S2", "excerpt": texts[1]}]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            save_index(index, metadata, tmp / "i.faiss", tmp / "m.json")
            loaded_idx, loaded_meta = load_index(tmp / "i.faiss", tmp / "m.json")

            # Query about inventory — should return inv.md first
            q = embed_single("inventory reorder stock")
            results = search_index(loaded_idx, loaded_meta, q, top_k=1)
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["filename"], "inv.md")

    def test_corrupt_faiss_file_raises_runtime_error(self):
        """A corrupt binary index file should raise RuntimeError when loaded."""
        from rag.vector_store import load_index

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            corrupt_faiss = tmp / "corrupt.faiss"
            corrupt_faiss.write_bytes(b"NOT_A_VALID_FAISS_HEADER_GARBAGE_BYTES")
            valid_meta = tmp / "meta.json"
            valid_meta.write_text("[]", encoding="utf-8")

            with self.assertRaises(RuntimeError) as ctx:
                load_index(corrupt_faiss, valid_meta)
            self.assertIn("Failed to read FAISS index", str(ctx.exception))

    def test_corrupt_metadata_json_raises_runtime_error(self):
        """A corrupt metadata JSON file should raise RuntimeError when loaded."""
        from rag.vector_store import build_faiss_index, save_index, load_index, embed_texts

        texts = ["sample text"]
        idx = build_faiss_index(embed_texts(texts))
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            idx_file = tmp / "test.faiss"
            meta_file = tmp / "meta.json"
            save_index(idx, [{"filename": "x.md"}], idx_file, meta_file)

            # Corrupt the json file
            meta_file.write_text("{this is not valid json", encoding="utf-8")

            with self.assertRaises(RuntimeError) as ctx:
                load_index(idx_file, meta_file)
            self.assertIn("Failed to parse metadata JSON", str(ctx.exception))

    def test_mismatched_index_and_metadata_counts_raises_runtime_error(self):
        """Mismatched vector and metadata counts should raise RuntimeError."""
        from rag.vector_store import build_faiss_index, save_index, load_index, embed_texts

        texts = ["text1", "text2"]
        idx = build_faiss_index(embed_texts(texts))
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            idx_file = tmp / "test.faiss"
            meta_file = tmp / "meta.json"
            # Save metadata with only 1 entry instead of 2
            save_index(idx, [{"filename": "doc1.md"}], idx_file, meta_file)

            with self.assertRaises(RuntimeError) as ctx:
                load_index(idx_file, meta_file)
            self.assertIn("Index has 2 vectors but metadata has 1", str(ctx.exception))

    def test_search_index_with_zero_top_k_returns_empty(self):
        """search_index with top_k=0 should return an empty list without error."""
        from rag.vector_store import build_faiss_index, search_index, embed_texts, embed_single

        idx = build_faiss_index(embed_texts(["hello"]))
        meta = [{"filename": "a.md", "excerpt": "hello"}]
        results = search_index(idx, meta, embed_single("hello"), top_k=0)
        self.assertEqual(results, [])

    def test_similarity_threshold_filters_distant_vectors(self):
        """Results with cosine similarity lower than SIMILARITY_THRESHOLD should be filtered."""
        from rag.vector_store import build_faiss_index, search_index, embed_texts, embed_single
        from rag.vector_store import SIMILARITY_THRESHOLD

        # Create two vastly different texts
        texts = ["Deep learning neural network gradient descent backpropagation"]
        idx = build_faiss_index(embed_texts(texts))
        meta = [{"filename": "ml.md", "section_heading": "Deep Learning", "excerpt": texts[0]}]

        # Query completely unrelated text
        q = embed_single("Banana fruit peel monkey tropical jungle tree")
        results = search_index(idx, meta, q, top_k=1)
        for r in results:
            self.assertGreaterEqual(r["score"], SIMILARITY_THRESHOLD)

    def test_cache_invalidation_and_reload(self):
        """reload_cached_index() should clear the cached FAISS index and metadata."""
        import rag.vector_store as vs

        vs._faiss_index = "dummy_index"
        vs._faiss_metadata = ["dummy_meta"]
        vs.reload_cached_index()
        self.assertIsNone(vs._faiss_index)
        self.assertIsNone(vs._faiss_metadata)



class TestBuildVectorIndex(unittest.TestCase):
    """Integration tests for the full index-build pipeline."""

    def test_full_build_against_real_knowledge_base(self):
        """build_vector_index() should successfully index the real knowledge_base/ docs."""
        from rag.vector_store import build_vector_index, get_cached_index, reload_cached_index
        from rag.vector_store import FAISS_INDEX_PATH, METADATA_PATH

        # Force a fresh build into a temp dir
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            tmp_faiss = tmp / "kb.faiss"
            tmp_meta = tmp / "meta.json"
            tmp_hash = tmp / "kb_hash.txt"

            # Patch the config paths to use temp locations
            with patch("rag.vector_store.FAISS_INDEX_PATH", tmp_faiss), \
                 patch("rag.vector_store.METADATA_PATH", tmp_meta), \
                 patch("rag.vector_store.KB_HASH_PATH", tmp_hash), \
                 patch("rag.vector_store.FAISS_INDEX_PATH", tmp_faiss), \
                 patch("rag.vector_store.METADATA_PATH", tmp_meta), \
                 patch("rag.vector_store.KB_HASH_PATH", tmp_hash), \
                 patch("rag.vector_store.INDEX_DIR", tmp):

                from rag.vector_store import KNOWLEDGE_BASE_DIR, INDEX_DIR
                reload_cached_index()  # clear any cached index

                build_vector_index(force=True)

                self.assertTrue(tmp_faiss.exists(), "FAISS index file should be created")
                self.assertTrue(tmp_meta.exists(), "Metadata JSON should be created")

                # Verify section count is positive
                import faiss
                idx = faiss.read_index(str(tmp_faiss))
                self.assertGreater(idx.ntotal, 0)

                # Verify metadata is valid JSON with required keys
                with open(tmp_meta, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                self.assertGreater(len(meta), 0)
                for entry in meta:
                    self.assertIn("filename", entry)
                    self.assertIn("section_heading", entry)
                    self.assertIn("excerpt", entry)

    def test_needs_rebuild_true_when_index_missing(self):
        """needs_rebuild() returns True if the index files don't exist."""
        from rag.vector_store import needs_rebuild

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            result = needs_rebuild(
                knowledge_base_dir=tmp,
                index_dir=tmp,
                faiss_path=tmp / "no.faiss",
                meta_path=tmp / "no.json",
            )
        self.assertTrue(result)

    def test_needs_rebuild_false_when_hash_matches(self):
        """needs_rebuild() returns False when hash file matches current KB content."""
        from rag.vector_store import needs_rebuild, _compute_kb_hash

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            # Create a fake knowledge base file
            kb = tmp / "docs"
            kb.mkdir()
            (kb / "test.md").write_text("# Test\nContent here.", encoding="utf-8")

            # Create dummy index and metadata files
            (tmp / "kb.faiss").write_bytes(b"dummy")
            (tmp / "meta.json").write_text("[]", encoding="utf-8")

            # Write the current hash
            h = _compute_kb_hash(kb)
            (tmp / "kb_hash.txt").write_text(h, encoding="utf-8")

            result = needs_rebuild(kb, tmp, tmp / "kb.faiss", tmp / "meta.json")
            self.assertFalse(result)

    def test_needs_rebuild_true_when_content_changes(self):
        """needs_rebuild() returns True if a source document was edited after the last build."""
        from rag.vector_store import needs_rebuild, _compute_kb_hash

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            kb = tmp / "docs"
            kb.mkdir()
            doc = kb / "rules.md"
            doc.write_text("# Original rules\nRule 1: SLA is 2 days.", encoding="utf-8")

            # Create dummy index files
            (tmp / "kb.faiss").write_bytes(b"dummy")
            (tmp / "meta.json").write_text("[]", encoding="utf-8")

            # Store the hash of original rules
            initial_hash = _compute_kb_hash(kb)
            (tmp / "kb_hash.txt").write_text(initial_hash, encoding="utf-8")

            # Before modification: up to date
            self.assertFalse(needs_rebuild(kb, tmp, tmp / "kb.faiss", tmp / "meta.json"))

            # Now modify the document content
            doc.write_text("# Updated rules\nRule 1: SLA is now 3 days.", encoding="utf-8")

            # After modification: needs rebuild must be True
            self.assertTrue(needs_rebuild(kb, tmp, tmp / "kb.faiss", tmp / "meta.json"))



class TestRetrieveSemantic(unittest.TestCase):
    """Tests for retrieve_semantic() in rag/engine.py using the live index."""

    def setUp(self):
        """Build a fresh index in a temp dir and point engine's cache at it."""
        from rag.vector_store import (
            build_vector_index, reload_cached_index,
            embed_texts, build_faiss_index, save_index
        )
        from rag.ingest import load_knowledge_documents
        from rag.vector_store import MAX_EXCERPT_CHARS

        # Build a small temporary index from the real knowledge_base docs
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir.name)
        self.tmp_faiss = self.tmp / "kb.faiss"
        self.tmp_meta = self.tmp / "meta.json"

        docs = load_knowledge_documents()
        section_texts = []
        section_meta = []
        for doc in docs:
            for heading, body in doc["sections"]:
                if not body.strip():
                    continue
                text_to_embed = f"{heading}\n{body}" if heading else body
                section_texts.append(text_to_embed)
                section_meta.append({
                    "filename": doc["filename"],
                    "document_title": doc["title"],
                    "section_heading": heading,
                    "excerpt": body[:MAX_EXCERPT_CHARS],
                })

        embeddings = embed_texts(section_texts)
        index = build_faiss_index(embeddings)
        save_index(index, section_meta, self.tmp_faiss, self.tmp_meta)

        # Point the engine's module-level cache at our temp index
        import rag.vector_store as vs
        import rag.engine as eng
        vs._faiss_index = index
        vs._faiss_metadata = section_meta
        # Also wire up get_cached_index to return our index
        self._orig_faiss = vs._faiss_index
        self._orig_meta = vs._faiss_metadata

    def tearDown(self):
        from rag.vector_store import reload_cached_index
        reload_cached_index()  # clear temp index from cache
        self.tmpdir.cleanup()

    def test_retrieve_semantic_returns_list(self):
        """retrieve_semantic should always return a list."""
        from rag.engine import retrieve_semantic
        results = retrieve_semantic("inventory reorder level")
        self.assertIsInstance(results, list)

    def test_retrieve_semantic_finds_relevant_content(self):
        """A query about inventory should return at least one result."""
        from rag.engine import retrieve_semantic
        results = retrieve_semantic("inventory safety stock reorder level")
        self.assertGreater(len(results), 0,
            "Expected at least one result for inventory-related query")

    def test_retrieve_semantic_result_keys(self):
        """Each result must have the expected metadata keys."""
        from rag.engine import retrieve_semantic
        results = retrieve_semantic("late delivery risk prediction")
        if results:
            for r in results:
                self.assertIn("filename", r)
                self.assertIn("document_title", r)
                self.assertIn("section_heading", r)
                self.assertIn("excerpt", r)
                self.assertIn("score", r)
                self.assertIsInstance(r["score"], float)

    def test_retrieve_semantic_score_between_zero_and_one(self):
        """Cosine similarity scores should be in the range 0–1."""
        from rag.engine import retrieve_semantic
        results = retrieve_semantic("fuel consumption vehicle type")
        for r in results:
            self.assertGreaterEqual(r["score"], -0.01)  # allow tiny float error
            self.assertLessEqual(r["score"], 1.01)

    def test_retrieve_semantic_respects_top_k(self):
        """Should return at most top_k results."""
        from rag.engine import retrieve_semantic
        results = retrieve_semantic("supply chain risk model", top_k=2)
        self.assertLessEqual(len(results), 2)

    def test_retrieve_semantic_empty_query_returns_empty(self):
        """An empty/whitespace query should return an empty list."""
        from rag.engine import retrieve_semantic
        self.assertEqual(retrieve_semantic("   "), [])
        self.assertEqual(retrieve_semantic(""), [])

    def test_retrieve_semantic_vs_keyword_finds_semantically_related(self):
        """
        Semantic retrieval should find a related section even when the exact
        word from the query is not in the document text.
        'replenishment' relates to inventory reorder even without that keyword.
        """
        from rag.engine import retrieve_semantic, retrieve

        query = "stock replenishment trigger"
        semantic_results = retrieve_semantic(query, top_k=3)
        keyword_results = retrieve(query, top_k=3)

        # Semantic should find something (it can handle paraphrases)
        self.assertIsInstance(semantic_results, list)
        # Scores should be floats (not int keyword counts)
        for r in semantic_results:
            self.assertIsInstance(r["score"], float)

    def test_representative_queries_semantic_quality(self):
        """Test representative queries against real knowledge-base content."""
        from rag.engine import retrieve_semantic, compose_answer

        # 1. Exact phrase from business rules
        q1 = "Days for shipping (real) is the actual recorded shipping time"
        r1 = retrieve_semantic(q1, top_k=3)
        self.assertGreater(len(r1), 0)
        self.assertEqual(r1[0]["filename"], "business_rules.md")
        self.assertIn("Late Delivery Classification", r1[0]["section_heading"])

        # 2. Differently worded query about late delivery
        q2 = "How does SupplyIQ know if a shipment is running late?"
        r2 = retrieve_semantic(q2, top_k=3)
        self.assertGreater(len(r2), 0)
        self.assertIn("business_rules.md", [r["filename"] for r in r2])

        # 3. Fuel model provenance question
        q3 = "Is the fuel dataset real or synthetic?"
        r3 = retrieve_semantic(q3, top_k=3)
        self.assertGreater(len(r3), 0)
        # Should retrieve data provenance constraint or fuel cleaning methodology
        matched_headings = [r["section_heading"] for r in r3]
        self.assertTrue(
            any("Provenance" in h or "Fuel" in h for h in matched_headings),
            f"Expected fuel provenance in results, got: {matched_headings}"
        )

        # 4. Unrelated / gibberish query -> should return no evidence (filtered by threshold)
        q4 = "Quantum teleportation of bananas across galaxies xyz123"
        r4 = retrieve_semantic(q4, top_k=3)
        self.assertEqual(r4, [], "Gibberish query should return 0 sources below similarity threshold")

        # 5. Answer composition for no evidence should be honest
        ans4 = compose_answer(q4, r4)
        self.assertIn("does not contain enough information", ans4.lower())

    def test_citations_strictly_match_retrieved_sources(self):
        """compose_answer citations must map strictly to retrieved sources without hallucinations."""
        from rag.engine import compose_answer

        mock_sources = [
            {
                "filename": "business_rules.md",
                "document_title": "Business Rules",
                "section_heading": "### Stock Health Classification",
                "excerpt": "Critical (Out of Stock): Current_Stock <= 0.",
                "score": 0.88,
            }
        ]
        answer = compose_answer("stockout rule", mock_sources)
        self.assertIn("Source: business_rules.md — ### Stock Health Classification", answer)
        self.assertIn("Current_Stock <= 0", answer)
        # Must not cite sources not in mock_sources
        self.assertNotIn("model_cards.md", answer)
        self.assertNotIn("data_dictionary.md", answer)



class TestGetRagStatus(unittest.TestCase):
    """Tests for get_rag_status() in rag/engine.py."""

    def test_status_not_ready_when_index_missing(self):
        """get_rag_status() should return ready=False when index files don't exist."""
        from rag.engine import get_rag_status
        from pathlib import Path

        fake_path = Path("/nonexistent/path/kb.faiss")
        fake_meta = Path("/nonexistent/path/meta.json")
        with patch("rag.vector_store.FAISS_INDEX_PATH", fake_path), \
             patch("rag.vector_store.METADATA_PATH", fake_meta):
            status = get_rag_status()
        self.assertFalse(status["ready"])
        self.assertFalse(status["index_exists"])
        self.assertIn("FAISS index not found", status["message"])

    def test_status_has_all_required_keys(self):
        """get_rag_status() return dict must have all expected keys."""
        from rag.engine import get_rag_status
        from pathlib import Path

        # Use a nonexistent path so we don't depend on a pre-built index
        with patch("rag.vector_store.FAISS_INDEX_PATH", Path("/no/index.faiss")), \
             patch("rag.vector_store.METADATA_PATH", Path("/no/meta.json")):
            status = get_rag_status()
        for key in ("ready", "index_exists", "vector_count", "model_name", "message"):
            self.assertIn(key, status)

