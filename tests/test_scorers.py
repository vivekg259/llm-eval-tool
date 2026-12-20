"""Tests — run with:  python -m unittest discover -s tests -v"""

import unittest

from eval_tool.report import evaluate, load_jsonl
from eval_tool.scorers import (flag_hallucinations, score_accuracy,
                               score_instructions)


class TestAccuracy(unittest.TestCase):
    def test_exact_match(self):
        self.assertEqual(score_accuracy("Paris", "Paris")["score"], 1.0)

    def test_wrong_answer_scores_low(self):
        self.assertLess(score_accuracy("Sydney", "Canberra")["score"], 0.1)

    def test_no_expected(self):
        self.assertIsNone(score_accuracy("anything", None)["score"])


class TestInstructions(unittest.TestCase):
    def test_max_words_from_prompt(self):
        result = score_instructions("Answer in maximum 3 words.",
                                    "one two three four")
        self.assertLess(result["score"], 1.0)

    def test_json_format(self):
        ok = score_instructions("Return JSON", '{"a": 1}', {"format": "json"})
        bad = score_instructions("Return JSON", "a is 1", {"format": "json"})
        self.assertEqual(ok["score"], 1.0)
        self.assertLess(bad["score"], 1.0)

    def test_must_include(self):
        result = score_instructions("Invite", "hello", {"must_include": ["Python"]})
        self.assertLess(result["score"], 1.0)


class TestHallucination(unittest.TestCase):
    def test_unsupported_number_flagged(self):
        result = flag_hallucinations("When?", "It happened in 1999 with 42 people.",
                                     "1999")
        self.assertNotEqual(result["risk"], "low")

    def test_clean_response_low_risk(self):
        result = flag_hallucinations("Capital of France?", "Paris", "Paris")
        self.assertEqual(result["risk"], "low")


class TestEndToEnd(unittest.TestCase):
    def test_sample_dataset(self):
        rows = load_jsonl("data/sample.jsonl")
        report = evaluate(rows)
        self.assertEqual(report["summary"]["total"], len(rows))
        self.assertIn("hallucination-1",
                      report["summary"]["flagged_for_review"])


if __name__ == "__main__":
    unittest.main()
