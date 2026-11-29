import json
from unittest import TestCase

from tests.golden_tokenizers import LANGUAGES, PATH, snapshot


class TestTokenizersGolden(TestCase):
    """ The tokenizers give what they gave when `tests/data/tokenizers.json` was written (see `tests/golden_tokenizers.py`):
    same tokens, same excluded tokens, same memory of what was replaced, for each language, for texts with their tricky
    cases, with and without `lower` and `no_tokenizer` """
    @classmethod
    def setUpClass(cls):
        with open(PATH, encoding="utf-8") as f:
            cls.expected = json.load(f)
        cls.actual = snapshot()

    def test_same_cases(self):
        self.assertEqual(sorted(self.actual), sorted(self.expected))

    def test_every_language(self):
        for language in LANGUAGES:
            with self.subTest(language=language):
                keys = [key for key in self.expected if key.startswith(language + "|")]
                self.assertTrue(keys)
                different = [key for key in keys if self.actual[key] != self.expected[key]]
                self.assertEqual(different, [], "{} case(s) changed".format(len(different)))
