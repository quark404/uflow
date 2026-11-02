"""Preserve native answers while cleaning source text independently of tokenizers."""

import unittest

from data.image_text_lmdb.normalization import ORDER_DEPENDENT, normalize


class VQANormalizationTest(unittest.TestCase):
    def test_infovqa_preserves_primary_answer_and_all_distinct_alternatives(self):
        candidate, stored = normalize("infovqa", {"question": " Font? ", "answers": [" serif ", "serif fonts", "serif"]}, ["image"])
        self.assertEqual(stored, ("Font?", "serif"))
        self.assertEqual(candidate["acceptable_answers"], ["serif", "serif fonts"])

    def test_sat_uses_answer_content_not_option_index(self):
        candidate, stored = normalize("sat", {"question": "Label?", "answers": ["A", "B", "A"],
                                              "correct_answer": "A"}, ["image"])
        self.assertEqual(candidate["answer"], "A")
        self.assertEqual(candidate["options"], ("A", "B"))
        self.assertEqual(stored, ("Label?\nOptions:\nA\nB\nA", "A"))

    def test_sat_identity_does_not_depend_on_option_order_or_repeated_options(self):
        first, _ = normalize("sat", {"question": "Color?", "answers": ["red", "blue", "red"],
                                     "correct_answer": "red"}, ["image"])
        second, _ = normalize("sat", {"question": "Color?", "answers": ["blue", "red"],
                                      "correct_answer": "red"}, ["image"])
        self.assertEqual(first["key"], second["key"])

    def test_invalid_native_answers_are_rejected(self):
        for family, metadata in (
                ("sat", {"question": "Color?", "answers": ["red", "blue"], "correct_answer": "green"}),
                ("infovqa", {"question": "Color?", "answers": []}),
                ("unknown", {"question": "Color?", "answers": ["red"]})):
            with self.subTest(family=family), self.assertRaises(ValueError):
                normalize(family, metadata, ["image"])

    def test_explicit_option_order_dependencies_are_identified(self):
        self.assertIsNotNone(ORDER_DEPENDENT.search("Select the first option."))
        self.assertIsNotNone(ORDER_DEPENDENT.search("Is option A correct?"))
        self.assertIsNone(ORDER_DEPENDENT.search("Which object is marked A in the image?"))


if __name__ == "__main__":
    unittest.main()
