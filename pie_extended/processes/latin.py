""" Latin (LASLA): tokenizer, rules and glue of the processor, abbreviations, disambiguation
"""
from pie_extended.processes import Process
from typing import List
import regex as re
from typing import Tuple
from unidecode import unidecode
from pie_extended.pipeline.tokenizers.rules import RuleTokenizer
from pie_extended.pipeline.tokenizers.utils.excluder import (
    ReferenceExcluder,
    ExcluderPrototype,
    RegexpExcluder,
    AbbreviationsRemoverExcluder,
    CharRegistry,
    DEFAULT_CHAR_REGISTRY
)
from pie_extended.pipeline.tokenizers.utils import regexps
from pie_extended.utils import roman_number
from typing import Dict, Optional, Generator
from pie_extended.pipeline.postprocessor.proto import ChainedProcessor, ProcessorPrototype
from pie_extended.pipeline.postprocessor.glue import GlueProcessor
from pie_extended.pipeline.postprocessor.rulebased import RuleBasedProcessor
from functools import partial
from pie_extended.pipeline.build import chained, iterator_for
from pie_extended.utils import get_path, ObjectCreator
from pie_extended.pipeline.disambiguators.lexicons import (
    NeedsDisambiguation, StraightAutodisambiguation, CategoryAutodisambiguation, GroupAutodisambiguation
)
from pie_extended.pipeline.disambiguators.autocat import Autocat, DisambiguationAsTask
from pie_extended.pipeline.iterators.proto import GenericExcludePatterns
from pie_extended.pipeline.postprocessor.memory import MemoryzingProcessor
from pie_extended.pipeline.postprocessor.splitter import SplitterPostProcessor


# ---- from models/lasla/_params.py
LASLA = ['A', 'Ap', 'App', 'Apr', 'April', 'C', 'Cn', 'D', 'Epigr', 'Febr', 'G', 'III', 'Ian', 'Id', 'Iun', 'Kal',
         'Kalend', 'L', 'LVIIII', 'LXXII', 'LXXXIIII', 'M', 'Mam', 'Mart', 'N', 'Non', 'Nou', 'Octob', 'P', 'Q',
         'Quintil', 'R', 'S', 'Ser', 'Seru', 'Sex', 'Sp', 'T', 'Ti', 'Tib', 'VII', 'XIII']


PRAENOMINA = [
    "a",
    "agr",
    "ap",
    "c",
    "cn",
    "d",
    "f",
    "k",
    "l",
    "m'",
    "m",
    "mam",
    "n",
    "oct",
    "opet",
    "p",
    "post",
    "pro",
    "q",
    "s",
    "ser",
    "sert",
    "sex",
    "st",
    "t",
    "ti",
    "v",
    "vol",
    "vop",
    "a",
    "ap",
    "c",
    "cn",
    "d",
    "f",
    "k",
    "l",
    "m",
    "m'",
    "mam",
    "n",
    "oct",
    "opet",
    "p",
    "paul",
    "post",
    "pro",
    "q",
    "ser",
    "sert",
    "sex",
    "sp",
    "st",
    "sta",
    "t",
    "ti",
    "v",
    "vol",
    "vop",
]

CALENDAR = [
    "ian",
    "febr",
    "mart",
    "apr",
    "mai",
    "iun",
    "iul",
    "aug",
    "sept",
    "oct",
    "nov",
    "dec",
] + ["kal", "non", "id", "a.d"]

MISC = ["coll", "cos", "ord", "pl.", "s.c", "suff", "trib"]

CLTK = [
    string.replace("v", "u").replace("j", "i").capitalize()+"."
    for string in MISC + CALENDAR + PRAENOMINA
]

abbrs: List[str] = sorted(list(set(CLTK + LASLA)))


# ---- from models/lasla/tokenizer.py
class LatMemorizingTokenizer(RuleTokenizer):
    """
    >>> x = LatMemorizingTokenizer()
    >>> list(x.sentence_tokenizer("XX Lasciva puella et lasciue C. Agamemnone whateverve."))
    [['3', 'Lasciua', 'puella', 'et', 'lasciue', 'C', 'Agamemnone', 'whateuerue', '.']]
    """
    strict_lower = True
    re_words = re.compile(r"^\w+$")
    re_roman_number = re.compile(r"^" + regexps.RomanNumbers + "$")

    def new_char_registry(self) -> CharRegistry:
        return DEFAULT_CHAR_REGISTRY

    def excluders(self, registry: CharRegistry) -> Tuple[ExcluderPrototype, ...]:
        return (
            ReferenceExcluder(char_registry=registry),
            ReferenceExcluder(regex_string=r"(\[IGN:[^\]]+\])", char_registry=registry),
            RegexpExcluder(r"(\p{Greek}+)"),
            RegexpExcluder(r"(\p{No})"),
            AbbreviationsRemoverExcluder(abbrs=abbrs, char_registry=registry)
        )

    def roman_to_number(self, inp: str) -> str:
        out = roman_number(inp)
        if out > 3:
            out = 3
        return str(out)

    def replace(self, inp: str) -> str:
        if self.re_roman_number.match(inp):
            return self.roman_to_number(inp)
        elif inp.isnumeric():
            if inp.isdigit():  # avoid. ↀ
                if int(inp) > 3:
                    return "3"
                else:
                    return inp
            return "3"
        elif "." == inp:
            return "."

        if self.re_words.match(inp):  # Might check somehow else but for now... It's weird unidecode normalize into SS
            inp = unidecode(inp)
        return inp.replace("V", "U").replace("v", "u").replace("J", "I").replace("j", "i").replace(".", "")


# ---- from models/lasla/processor.py
class LatinRulesProcessor(RuleBasedProcessor):
    """ Lasla data has no punctuation, we tag it automatically.

    "ne" token can be two different lemma, but I don't remember why I wrote this part. (ne/nec ?)

    >>> p = LatinRulesProcessor()
    >>> p.set_tasks(["lemma", "pos", "morph", "treated"])
    ['lemma', 'pos', 'morph', 'treated']
    >>> p.get_dict("uinipollens", ['界pollens', '', '', 'uinipollens']) == [
    ...    {'lemma': 'pollens', 'treated': 'uinipollens', 'morph': 'MORPH=empty', 'pos': 'ADJqua',
    ...     'form': '{uinipollens}', 'Dis': '_'}
    ... ]
    True
    >>> p.get_dict("similist", ['界sum', '', '', 'similist']) == [{'lemma': 'sum1', 'treated': 'similist',
    ... 'morph': 'Numb=Sing|Mood=Ind|Tense=Pres|Voice=Act|Person=3',
    ... 'pos': 'VER', 'form': '{similist}', 'Dis': '_'}]
    True

    """
    PONCTU = re.compile(r"^\W+$")
    GREEK = re.compile(r"^\p{Greek}+$")
    CLITICS_POS = {
        'audeo': 'VER',
        'consultum': 'NOM',
        'cum': 'CON',
        'ientaculum': 'NOM',
        'ille': 'PROdem',
        'ipse': 'PROdem',
        'is': 'PROdem',
        'iste': 'PROdem',
        'ne': 'ADV',
        'pollens': 'ADJqua',
        'que': 'CON',
        'scribo': 'VER',
        'sum': 'VER',
        'ue': 'CON',
        'unus': '',
        'uolo': ''
    }

    CLITICS_MORPH = {
        'sum': 'Numb=Sing|Mood=Ind|Tense=Pres|Voice=Act|Person=3'
    }
    CLITICS_DIS = {
        'cum': '3',
        'ne': '2',
        'sum': '1'
    }

    def rules(self, annotation: Dict[str, str]) -> Dict[str, str]:
        # If Else condition
        token = annotation["form"]

        if annotation.get("lemma", "").startswith("界"):
            lem = annotation["lemma"][1:]
            return {
                "lemma": lem + self.CLITICS_DIS.get(lem, ""),
                "treated": annotation["treated"],
                "morph": self.CLITICS_MORPH.get(lem, "MORPH=empty"),
                "pos": self.CLITICS_POS.get(lem, "UNK"),
                "form": "{"+annotation["form"]+"}",
                "Dis": "_"
            }

        if self.PONCTU.match(token):
            return {"form": token, "lemma": token, "pos": "PUNC", "morph": "MORPH=empty",
                    "treated": annotation['treated'], "Dis": "_"}
        elif self.GREEK.match(token):
            return {"form": token, "lemma": "[Greek]", "pos": "FOR", "morph": "MORPH=empty",
                    "treated": annotation['treated'], "Dis": "_"}
        elif token.startswith("[IGN:"):
            return {"form": token, "lemma": "[IGNORED]", "pos": "OUT", "morph": "MORPH=empty",
                    "treated": annotation['treated'], "Dis": "_"}
        elif token.startswith("[REF:"):
            return {"form": token, "lemma": "[METADATA]", "pos": "OUT", "morph": "MORPH=empty",
                    "treated": annotation['treated'], "Dis": "_"}
        elif annotation.get("lemma", "").isdigit() and annotation["treated"].isdigit() and not token.isnumeric():
            try:
                annotation["lemma"] = str(roman_number(token))
            except KeyError:
                annotation["lemma"] = "<UNK_NUMBER>"
                print("Weird behavior on this token", annotation)
        return annotation

    def __init__(self, *args, **kwargs):
        super(LatinRulesProcessor, self).__init__(*args, **kwargs)


class LatinGlueProcessor(GlueProcessor):
    OUTPUT_KEYS = ["form", "lemma", "pos", "morph", "Dis"]
    GLUE = {"morph": ["Case", "Numb", "Gend", "Deg", "Mood", "Tense", "Voice", "Person"]}
    GLUE_EMPTY = {"morph": "MORPH=empty"}
    EMPTY_TAG: Dict[str, str] = {"Case": "_", "Numb": "_", "Deg": "_", "Mood": "_", "Tense": "_", "Voice": "_",
                                 "Person": "_", "Gend": "_"}

    def __init__(self, *args, **kwargs):
        super(LatinGlueProcessor, self).__init__(*args, **kwargs)


class MoodTenseVoice(ChainedProcessor):
    def __init__(self, head_processor: Optional[ProcessorPrototype],
                 empty_value: str = "_", **kwargs):
        super(MoodTenseVoice, self).__init__(head_processor=head_processor)

        self._out_tasks = []
        self.empty_value = empty_value

    def required_tasks(self, requested: List[str], available: List[str]) -> List[str]:
        """ Sub-tasks (Mood, Tense, Voice) are all produced by the composite model `Mood_Tense_Voice`

        >>> MoodTenseVoice(ProcessorPrototype()).required_tasks(["Mood", "lemma"], ["Mood_Tense_Voice", "lemma"])
        ['Mood_Tense_Voice', 'lemma']
        """
        out = []
        for task in requested:
            composites = [av for av in available if "_" in av and task in av.split("_")]
            out.extend(composites or [task])
        return self.head_processor.required_tasks(out, available)

    def set_tasks(self, tasks):
        self._out_tasks = [
            subtask
            for task in self.head_processor.set_tasks(tasks)
            for subtask in task.split("_")
        ]
        # Downstream processors must see the split tasks (Mood, Tense, Voice) and not the composite one
        self._tasks = self._out_tasks
        return self.tasks

    def reinsert(self, form: str) -> Dict[str, str]:
        return dict(form=form, **{key: self.empty_value for key in self._out_tasks if key != "form"})

    def _yield_key(self, dic: Dict[str, str]) -> Generator[Tuple[str, str], None, None]:
        for key, value in dic.items():
            if "_" in key:
                keys, values = key.split("_"), value.split("|")
                for k, v in zip(keys, values+[self.empty_value]*(len(keys)-len(values))):
                    yield k, v
            else:
                yield key, value

    def get_dict(self, token: str, tags: List[str]) -> List[Dict[str, str]]:
        return [
            dict(self._yield_key(dic))
            for dic in self.head_processor.get_dict(token, tags)
        ]

    def reset(self):
        self.head_processor.reset()


# ---- from models/lasla/imports.py
# Tasks that must be tagged for the disambiguation to run (see `get_tagger(tasks=...)`)
DISAMBIGUATION_TASKS = ("lemma", "pos", "Dis")


def lasla_pipeline(max_tokens=256):
    tokenizer = LatMemorizingTokenizer()
    processor = chained(
        partial(LatinRulesProcessor, apply_on_reinsert=True),
        partial(SplitterPostProcessor, prefix="界", split_char="界"),
        partial(MemoryzingProcessor, tokenizer_memory=tokenizer),
        LatinGlueProcessor,
        MoodTenseVoice,
        ProcessorPrototype()
    )
    iterator = iterator_for(tokenizer, max_tokens, exclude=[GenericExcludePatterns.Punctuation_and_Underscore])
    return iterator, processor


def _get_disambiguator():
    pos = CategoryAutodisambiguation.from_file(
        get_path("lasla", "latin-pos.json"), category_key="pos", lemma_key="lemma")
    straight = StraightAutodisambiguation.from_file(
        get_path("lasla", "latin-straight.json"), lemma_key="lemma")
    impossible = NeedsDisambiguation.from_file(
        get_path("lasla", "latin-needs.json"), lemma_key="lemma")
    tasks = DisambiguationAsTask(task_name="Dis", separator="", undisambiguated_marker="?",
                                 lemma_key="lemma", empty_value="_", impossible_disambiguator=impossible)
    return Autocat(GroupAutodisambiguation(lemma_key="lemma", categorizers=(straight, pos, tasks)),
                   required=DISAMBIGUATION_TASKS)


Disambiguator: ObjectCreator = ObjectCreator(_get_disambiguator)


PROCESSES = {"lasla": Process(lasla_pipeline, Disambiguator, DISAMBIGUATION_TASKS)}
