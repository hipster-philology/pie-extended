""" What the tokenizers of the models give, for texts that exercise their rules.

The refactoring of the tokenizers (one configurable base instead of one copy for each language) must not change a single
token: `tests/data/tokenizers.json` is what the tokenizers gave before it, and `test_tokenizers_golden` compares.

    python -m tests.golden_tokenizers      # rewrites the file (only when a change of the output is wanted)
"""
import json
import os
from typing import Dict

from pie_extended.cli.utils import get_imports, get_model

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "tokenizers.json")

COMMON = [
    "Arma uirumque cano, Troiae qui primus ab oris.",
    "",
    "   ",
    "Un. Deux ! Trois ? Quatre... Cinq; six: sept.",
    "[REF:1.2] Texte avec référence [REF:3] et fin.",
    "Il dit : « Bonjour » (puis partit) et \"revint\".",
    "Prix 1.200,50 et 3.14 euros le 12.05.2020.",
    "XIV XII ii IV VIIII mille MCMXC",
    "l'ami d'Arthur qu'il aime s'en va; aujourd'hui j'ai vu c'est l'on",
    "dont' ʼ’ 'quoted' mot' mot’ mot`",
    "tab\tseparated\nnew\n\nlines  and   spaces",
    "[IGN:abc] texte [IGN:def]",
    "ΛΟΓΟΣ text with greek ἐν ἀρχῇ and ² ½ ③ numbers",
    "A.B. e.g. Mr. Mrs. D.O.M. S.P.Q.R. etc. i.e. M. Cic. Verg. Aen.",
    "qu'il vint, n'est-ce pas ? vos-ne l'avez-vous dit-il t'a-t-il",
    "Ço dist li reis: « Dame, vostre merci. » Li quens Rollant l'oït, s'ad ... 'Sire',",
    "Dixit ei: sine me; quid? dicam... ita! quis?",
    "mots-composés l'un-l'autre aujourd’hui c'-est-à-dire",
    "emoji 😀 and symbols ©, ®, € § ¶ — – ‒",
    "Ligne 1.\r\nLigne 2.\r\n\r\nLigne 3.",
]

LANGUAGES = ["fro", "frm", "lasla", "freem", "osp", "occ_cont", "grc", "grc_grecy", "dum"]


def _tokenize(iterator, processor, text: str, lower: bool, no_tokenizer: bool) -> dict:
    iterator.tokenizer.reset()
    sentences = []
    for sentence, size, removed in iterator(text, lower=lower, no_tokenizer=no_tokenizer):
        sentences.append([sentence, size, {str(key): value for key, value in sorted(removed.items())}])
    memory = getattr(iterator.tokenizer, "tokens", None)
    return {
        "sentences": sentences,
        "memory": [list(entry) for entry in memory] if memory is not None and all(isinstance(e, tuple) for e in memory) else None,
    }


def snapshot() -> Dict[str, dict]:
    out = {}
    for language in LANGUAGES:
        iterator, processor = get_imports(get_model(language)).get_iterator_and_processor()
        for number, text in enumerate(COMMON):
            for lower in (False, True):
                for no_tokenizer in (False, True):
                    key = "{}|{}|lower={}|bypass={}".format(language, number, lower, no_tokenizer)
                    try:
                        out[key] = _tokenize(iterator, processor, text, lower, no_tokenizer)
                    except Exception as error:  # pragma: no cover  (an error is also a behaviour to keep)
                        out[key] = {"error": type(error).__name__}
    return out


if __name__ == "__main__":  # pragma: no cover
    with open(PATH, "w", encoding="utf-8") as f:
        json.dump(snapshot(), f, ensure_ascii=False, indent=0, sort_keys=True)
    print("written", PATH)
