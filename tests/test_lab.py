import unittest
from collections import Counter
from lab import compare, load_data, parse_label, prompt


class DataTests(unittest.TestCase):
    def test_balanced_holdout(self):
        rows = load_data()
        self.assertEqual(Counter(r["label"] for r in rows if r["split"] == "test"),
                         {"billing": 2, "account": 2, "technical": 2, "feature": 2})

    def test_prompt_and_parser(self):
        self.assertIn("Ticket: Hello", prompt("Hello"))
        self.assertEqual(parse_label(" Billing."), "billing")
        self.assertEqual(parse_label("maybe billing"), "invalid")

    def test_paired_comparison_counts_improvement_and_regression(self):
        rows = [r for r in load_data() if r["split"] == "test"]
        def run(predictions, adapter):
            cases = [{"text": r["text"], "expected": r["label"], "predicted": p}
                     for r, p in zip(rows, predictions)]
            return {"model": "test/model", "adapter": adapter, "predictions": cases,
                    "correct": sum(c["expected"] == c["predicted"] for c in cases), "total": len(cases)}
        base = run(["invalid", rows[1]["label"], *[r["label"] for r in rows[2:]]], None)
        tuned = run([rows[0]["label"], "invalid", *[r["label"] for r in rows[2:]]], "adapter")
        result = compare(base, tuned)
        self.assertEqual((result["improved"], result["regressed"], result["accuracy_delta"]), (1, 1, 0))
        self.assertEqual(result["test_examples"], 8)
        with self.assertRaises(ValueError):
            compare(base, {**tuned, "predictions": tuned["predictions"][:-1]})


if __name__ == "__main__":
    unittest.main()
