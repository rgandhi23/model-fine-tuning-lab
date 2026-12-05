import unittest
from collections import Counter
from lab import load_data, parse_label, prompt


class DataTests(unittest.TestCase):
    def test_balanced_holdout(self):
        rows = load_data()
        self.assertEqual(Counter(r["label"] for r in rows if r["split"] == "test"),
                         {"billing": 2, "account": 2, "technical": 2, "feature": 2})

    def test_prompt_and_parser(self):
        self.assertIn("Ticket: Hello", prompt("Hello"))
        self.assertEqual(parse_label(" Billing."), "billing")
        self.assertEqual(parse_label("maybe billing"), "invalid")


if __name__ == "__main__":
    unittest.main()
