"""Tests — run with:  python -m unittest discover -s tests -v"""

import unittest

from eval_tool.report import evaluate, load_jsonl, to_csv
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


class TestCsvExport(unittest.TestCase):
    def test_csv_has_header_and_one_row_per_result(self):
        rows = load_jsonl("data/sample.jsonl")
        lines = to_csv(evaluate(rows)).strip().splitlines()
        self.assertEqual(
            lines[0],
            "id,accuracy,exact_match,instruction_score,"
            "instructions_passed,instructions_total,hallucination_risk,flags")
        self.assertEqual(len(lines), len(rows) + 1)

    def test_csv_quotes_flags_containing_commas(self):
        report = evaluate([{
            "id": "x-1", "prompt": "When?", "expected": "Paris",
            "response": "It happened in 1999 with 42 people.",
        }])
        # The numbers flag lists values with commas, so the field is quoted.
        self.assertIn('"', to_csv(report).splitlines()[1])


if __name__ == "__main__":
    unittest.main()
