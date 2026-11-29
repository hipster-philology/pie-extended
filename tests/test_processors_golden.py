import json
from unittest import TestCase

from tests.golden_processors import LANGUAGES, PATH, snapshot


class TestProcessorsGolden(TestCase):
    """ The processors give the annotations that they gave when `tests/data/processors.json` was written (see
    `tests/golden_processors.py`): same columns, same values, same excluded tokens that are given back, for each language,
    with all the columns or only lemma and pos, with and without `SpaceAfter` """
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
