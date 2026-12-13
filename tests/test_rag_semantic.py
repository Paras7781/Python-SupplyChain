import unittest
from unittest.mock import patch

from rag.engine import ask_assistant


class TestAssistant(unittest.TestCase):
    def test_semantic_answer_has_sources(self):
        sources = [{
            "filename": "model_cards.md",
            "document_title": "Model Cards",
            "section_heading": "Regional risk",
            "excerpt": "Regional delivery risk uses a classifier.",
            "score": 0.8,
        }]
        with patch("rag.engine.retrieve_semantic", return_value=sources):
            with patch("rag.engine.compose_answer", return_value="Grounded answer"):
                with patch("rag.llm.generate_answer", return_value=None):
                    result = ask_assistant("regional risk model", top_k=2)

        self.assertEqual(result["answer"], "Grounded answer")
        self.assertEqual(result["sources"], sources)
        self.assertEqual(result["total_sources_found"], 1)
        self.assertEqual(result["retrieval_method"], "vector_faiss")
        self.assertEqual(result["generation_method"], "retrieval_only")

    def test_keyword_search_is_used_when_index_is_missing(self):
        sources = [{
            "filename": "business_rules.md",
            "document_title": "Business Rules",
            "section_heading": "Reorder level",
            "excerpt": "Reorder when stock reaches the threshold.",
            "score": 2,
        }]
        with patch(
            "rag.engine.retrieve_semantic",
            side_effect=FileNotFoundError,
        ):
            with patch("rag.engine.retrieve", return_value=sources):
                with patch("rag.llm.generate_answer", return_value=None):
                    result = ask_assistant("inventory reorder", top_k=1)

        self.assertEqual(result["sources"], sources)
        self.assertEqual(result["retrieval_method"], "keyword_fallback")

    def test_empty_question_is_rejected(self):
        with self.assertRaises(ValueError):
            ask_assistant("   ")


if __name__ == "__main__":
    unittest.main()
