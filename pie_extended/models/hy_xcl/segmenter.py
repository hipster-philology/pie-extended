""" Segmentation of the clitics of Classical Armenian, as done in the Universal Dependencies treebank (CAVaL).

In this treebank, 15% of the written words are cut into several words: proclitics (`զ` accusative, `յ`, `ց`),
enclitics (the article `ն`, `ս`, `դ`, `նա`...) are words of their own (`զմեղս` -> `զ`, `մեղս`;
`յանապատին` -> `յ`, `անապատի`, `ն`). The Pie model was trained on these words and its documentation asks for
pre-tokenized input, so the clitics have to be split. No rule can do it (many words legitimately start with `զ`,
`յ` or `ց`, or end with `ն`): the segmenter learns where the treebank cuts.

The method is shared (`pie_extended.pipeline.tokenizers.learned`): this module only gives what is Armenian, and the data.
On the held-out test set of the treebank: cut points F1 = 97.2%, sentences with exactly the words of the treebank:
12.8% without segmentation -> 89%.

The weights are learned from the treebank *on the machine of the user* (`pie-extended install-addons hy_xcl`),
not distributed: CAVaL is licensed CC BY-NC-SA 4.0, which a derived file would inherit.
"""
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import regex as re

from pie_extended.pipeline.tokenizers.learned import LearnedSegmenter, features, learn, read_conllu  # noqa: F401
from pie_extended.utils import get_path

FILENAME = "clitics.json"
# Treebank the Pie model was trained on. CC BY-NC-SA 4.0: it is downloaded for the user, never redistributed.
TREEBANK = {
    split: "https://raw.githubusercontent.com/UniversalDependencies/UD_Classical_Armenian-CAVaL/master/"
           "xcl_caval-ud-{}.conllu".format(split)
    for split in ("train", "dev", "test")
}


def default_path() -> str:
    return get_path("hy_xcl", FILENAME)


class CliticSegmenter(LearnedSegmenter):
    """ Gives where the clitics of a word have to be cut

    >>> examples = [("զմեղս", {1}), ("զճանապարհ", {1}), ("յանապատին", {1, 8}), ("մեղս", set()), ("ճանապարհ", set())] * 4
    >>> segmenter = train(examples, epochs=6)
    >>> segmenter.cuts("զմեղս"), segmenter.cuts("մեղս")
    ([1], [])
    >>> segmenter.split("յանապատին")
    ['յ', 'անապատի', 'ն']
    """
    # Only words made of Armenian letters can be cut
    WORD = re.compile(r"^[Ա-Ֆՠ-ֈ]+$")


def make_tokenizer(segmenter=None):
    """ The tokenizer of the Armenian models (what the tokens to cut are) """
    from pie_extended.models.hy_hye.tokenizer import ArmenianTokenizer
    return ArmenianTokenizer(segmenter=segmenter)


def load_default(warn: bool = True) -> Optional[CliticSegmenter]:
    """ The segmenter trained by `install-addons`, or None (with a warning) if it was not """
    return CliticSegmenter.load_or_warn(
        default_path(),
        "The clitics of Classical Armenian are not split (the model was trained on words where they are): "
        "run `pie-extended install-addons hy_xcl` to learn how from the Universal Dependencies treebank",
        warn=warn
    )


def train(examples: Sequence[Tuple[str, Set[int]]], epochs: int = 8, seed: int = 0) -> CliticSegmenter:
    return CliticSegmenter.train(examples, epochs=epochs, seed=seed)


def training_examples(sentences: Iterable[Tuple[str, List[str]]]) -> List[Tuple[str, Set[int]]]:
    """ Where the treebank cuts the words, for the tokens of our tokenizer (without any segmentation) """
    return CliticSegmenter.training_examples(sentences, make_tokenizer())


def evaluate(segmenter: CliticSegmenter, sentences: Sequence[Tuple[str, List[str]]]) -> Dict[str, float]:
    return segmenter.evaluate(sentences, make_tokenizer)
