""" What the processors give (the columns of the output), for every language, with predictions that look like the models'.

The refactoring of the processors and of the models must not change one annotation: `tests/data/processors.json` is what they
gave before it, and `test_processors_golden` compares. A fake tagger gives each task values from a short list of realistic
ones (a lemma that the rules know, a part of speech, a feature or `_`...), so that the rules and the glue run on every case.

    python -m tests.golden_processors      # rewrites the file (only when a change of the output is wanted)
"""
import json
import os
from typing import Dict, List

from pie_extended.cli.utils import get_model, get_pipeline, resolve_tasks
from pie_extended.spec import model_spec
from pie_extended.tagger import ExtensibleTagger
from tests.golden_tokenizers import COMMON

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "processors.json")

LANGUAGES = ["fro", "frm", "lasla", "freem", "osp", "occ_cont", "grc", "dum", "hy_hye", "hy_hyw", "hy_xcl"]

TEXTS = COMMON + [
    "Arma uirumque cano, Troiae qui primus ab oris; uenit senatusque populusque Romanus et nescio quid.",
    "Quid est? Sum, es, est; cum amicis, ne timeas, uolo scribere.",
    "Li quens Rollant l'oït, 2 XII ; Ço dist li reis: « Bels sire. »",
]

VALUES = {
    "lemma": ["sum", "que", "ne", "cum", "uolo", "pollens", "roi", "le", "ab"],
    "pos": ["VER", "NOMcom", "PRE", "CON", "ADV", "ADJcar", "PROdem", "_", "NOMpro", "NOUN", "ADP"],
    "morph": ["Sing", "Plur", "Nom", "Acc", "_", "x", "1", "m"],
    "Dis": ["_", "1", "2", "3", "?"],
}
UNDERSCORE = ["Ind|Pres|Act", "_|_|_", "Subj|Impf|Pass"]


def value(task: str, index: int, token: str) -> str:
    """ A value for the token number `index` that does not depend on anything but the task and the position """
    salt = sum(ord(c) for c in task)
    if task.lower() == "lemma":
        return token.lower() if (index + salt) % 3 else VALUES["lemma"][(index + salt) % len(VALUES["lemma"])]
    if "_" in task:
        return UNDERSCORE[(index + salt) % len(UNDERSCORE)]
    values = VALUES.get(task, VALUES["pos"] if task.lower() in ("pos", "tag") else VALUES["morph"])
    return values[(index + salt) % len(values)]


class Fake(ExtensibleTagger):
    def __init__(self, tasks: List[str]):
        self.tasks = tasks
        self.lower = False
        self.batch_size = 16
        self.disambiguation = None
        self.selected_outputs = None

    def tag(self, sents, lengths=None, **kwargs):
        out, total = [], 0
        for sentence in sents:
            out.append([])
            for token in sentence:
                out[-1].append((token, tuple(value(task, total, token) for task in self.tasks)))
                total += 1
        return out, self.tasks


def snapshot() -> Dict[str, list]:
    out = {}
    for language in LANGUAGES:
        module = get_model(language)
        spec = list(model_spec(module.Models))
        tasks = sorted({task for _, task_list in spec for task in task_list})
        columns = {"all": None}
        try:
            columns["lemma+pos"] = resolve_tasks(language, ["lemma", "pos"], spec)[0]
        except ValueError:
            pass
        for name, selected in columns.items():
            for space_after in (False, True):
                tagger = Fake(tasks)
                tagger.selected_outputs = selected
                iterator, processor = get_pipeline(language, tagger, space_after=space_after)
                for number, text in enumerate(TEXTS):
                    key = "{}|{}|{}|space_after={}".format(language, name, number, space_after)
                    try:
                        out[key] = tagger.tag_str(text, iterator=iterator, processor=processor)
                    except Exception as error:  # An error is also a behaviour to keep
                        out[key] = [{"error": type(error).__name__}]
    return out


if __name__ == "__main__":  # pragma: no cover
    with open(PATH, "w", encoding="utf-8") as f:
        json.dump(snapshot(), f, ensure_ascii=False, indent=0, sort_keys=True)
    print("written", PATH)
