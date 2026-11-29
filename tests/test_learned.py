import contextlib
import io
import os
import tempfile
from unittest import TestCase

import regex as re

from pie_extended.pipeline.tokenizers.learned import LearnedSegmenter, learn


class Words:
    """ The tokenizer of a toy language: words are cut at spaces, and the segmenter may cut them in several """
    def __init__(self, segmenter=None):
        self.segmenter = segmenter

    def reset(self):
        pass

    def word_tokenizer(self, text, lower=False):
        out = []
        for word in text.split():
            out.extend(self.segmenter.split(word) if self.segmenter else [word])
        return out


class Toy(LearnedSegmenter):
    """ What a language gives: the letters of its words """
    WORD = re.compile(r"^[a-z]+$")


def conllu(sentences):
    out = []
    for number, (text, words) in enumerate(sentences):
        out.append("# sent_id = s{}\n# text = {}".format(number, text))
        out.extend("{}\t{}\t_\t_\t_\t_\t_\t_\t_\t_".format(i, word) for i, word in enumerate(words, 1))
        out.append("")
    return "\n".join(out) + "\n"


# The treebank of the toy language cuts the prefix `un` of verbs (`undo` -> `un do`)
SENTENCES = [("undo it", ["un", "do", "it"]), ("undress me", ["un", "dress", "me"]), ("uncle is here", ["uncle", "is", "here"]),
             ("bundle it", ["bundle", "it"]), ("untie it", ["un", "tie", "it"])] * 6


class TestSharedSegmenter(TestCase):
    def test_a_language_only_gives_its_data(self):
        """ Training, cutting, saving and scoring are the ones of every language """
        pairs = Toy.training_examples([(t, w) for t, w in SENTENCES], Words())
        segmenter = Toy.train(pairs, epochs=10)
        self.assertEqual(segmenter.split("undo"), ["un", "do"])
        self.assertEqual(segmenter.split("uncle"), ["uncle"], "The word is its own lexicon")
        self.assertEqual(segmenter.cuts("ÜNDO"), [], "Not a word of the language")
        scores = segmenter.evaluate(SENTENCES, lambda segmenter=None: Words(segmenter))
        self.assertEqual(scores["sentences_exact"], 1.0)

    def test_learn_from_a_treebank_keeps_the_weights(self):
        def download(url, filename):
            with open(filename, "w", encoding="utf-8") as f:
                f.write(conllu(SENTENCES))

        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()) as output:
            path = os.path.join(directory, "sub", "toy.json")
            learned = learn(Toy, {"train": "u", "dev": "u", "test": "u"}, lambda segmenter=None: Words(segmenter),
                            path, download)
            reloaded = Toy.load(path)
        self.assertIn("cut points F1", output.getvalue())
        self.assertEqual(reloaded.split("undress"), ["un", "dress"])
        self.assertEqual(reloaded.weights.keys() - learned.weights.keys(), set())

    def test_load_or_warn(self):
        with self.assertWarns(UserWarning) as raised:
            self.assertIsNone(Toy.load_or_warn("/nonexistent/toy.json", "learn it first"))
        self.assertIn("learn it first", str(raised.warning))
        self.assertIsNone(Toy.load_or_warn("/nonexistent/toy.json", "x", warn=False))
