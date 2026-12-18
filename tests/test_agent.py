import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arabic_rag_agent import (  # noqa: E402
    BM25Retriever,
    EnterpriseAgent,
    load_cases,
    load_documents,
    normalize,
    run_evaluation,
    safe_calculate,
    tokenize,
)
from arabic_rag_agent.cli import DEFAULT_CASES, DEFAULT_DOCS, build_agent  # noqa: E402


class TestNormalize(unittest.TestCase):
    def test_alef_and_teh_marbuta_unified(self):
        self.assertEqual(normalize("الإجازة"), normalize("الاجازه"))

    def test_diacritics_stripped(self):
        self.assertEqual(normalize("السَّلَام"), "السلام")

    def test_tokenize_drops_stopwords_and_article(self):
        tokens = tokenize("ما هي مدة الإجازة السنوية؟")
        self.assertIn("اجازه", tokens)
        self.assertNotIn("ما", tokens)


class TestRetriever(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.retriever = BM25Retriever(load_documents(DEFAULT_DOCS))

    def test_relevant_document_ranked_first(self):
        hits = self.retriever.search("كم مدة الإجازة السنوية؟")
        self.assertTrue(hits)
        self.assertEqual(hits[0].chunk.doc_id, "hr-leave")

    def test_empty_query_returns_nothing(self):
        self.assertEqual(self.retriever.search(""), [])


class TestAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = build_agent()

    def test_answer_is_cited_and_grounded(self):
        result = self.agent.ask("كم مدة الإجازة السنوية بعد خمس سنوات خدمة؟")
        self.assertFalse(result.abstained)
        self.assertIn("30", result.answer)
        self.assertTrue(result.citations)
        self.assertTrue(all(c.startswith("hr-leave") for c in result.citations[:1]))

    def test_abstains_on_unanswerable_question(self):
        result = self.agent.ask("من فاز بكأس العالم لكرة القدم عام 2022؟")
        self.assertTrue(result.abstained)
        self.assertEqual(result.citations, [])

    def test_calculator_tool(self):
        result = self.agent.ask("احسب 15 * 300")
        self.assertIn("4500", result.answer)

    def test_plan_is_recorded(self):
        result = self.agent.ask("ما سياسة كلمات المرور؟")
        actions = [s.action for s in result.plan]
        self.assertEqual(actions[0], "plan")
        self.assertIn("search", actions)


class TestSafeCalculate(unittest.TestCase):
    def test_arithmetic(self):
        self.assertEqual(safe_calculate("(2 + 3) * 4"), 20.0)

    def test_rejects_code(self):
        with self.assertRaises((ValueError, SyntaxError)):
            safe_calculate("__import__('os').system('ls')")


class TestEvaluation(unittest.TestCase):
    def test_evaluation_metrics(self):
        report = run_evaluation(build_agent(), load_cases(DEFAULT_CASES))
        self.assertEqual(report["cases"], 20)
        self.assertGreaterEqual(report["hit_at_k"], 0.9)
        self.assertGreaterEqual(report["abstention_accuracy"], 0.85)
        self.assertEqual(report["citation_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
