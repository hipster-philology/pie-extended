""" French: Old French (fro, frm) and Early Modern French (freem): tokenizers, excluders, processors
"""
from pie_extended.processes import Process
import regex as re
from typing import Tuple
from pie_extended.pipeline.tokenizers.rules import RuleTokenizer
from pie_extended.pipeline.tokenizers.utils import regexps
from pie_extended.pipeline.tokenizers.utils.excluder import (
    ExcluderPrototype,
    DottedNumberExcluder,
    ApostropheExcluder,
    ReferenceExcluder,
    CharRegistry
)
from pie_extended.pipeline.tokenizers.utils.chars import DOTS_EXCEPT_APOSTROPHES as _Dots_except_apostrophe  # noqa: F401 (other models import it from here)
from pie_extended.utils import roman_number
from typing import Dict, Pattern
from pie_extended.pipeline.postprocessor.glue import GlueProcessor
from pie_extended.pipeline.postprocessor.rulebased import RuleBasedProcessor
from functools import partial
from pie_extended.pipeline.build import chained, iterator_for
from pie_extended.pipeline.iterators.proto import GenericExcludePatterns
from pie_extended.pipeline.postprocessor.proto import RenamedTaskProcessor
from pie_extended.pipeline.postprocessor.memory import MemoryzingProcessor
from typing import Match, Optional
from pie_extended.pipeline.tokenizers.utils import chars
from pie_extended.pipeline.tokenizers.utils.excluder import (
    CompoundAbbreviationsExcluder
)


# ---- from models/fro/tokenizer.py
_Dots_collections = r"[" + _Dots_except_apostrophe + "‘’]"


class FroMemorizingTokenizer(RuleTokenizer):
    re_remove_ending_apostrophe = re.compile(r"(?<=\w)([\'’ʼ])")
    re_roman_number = re.compile(r"^" + regexps.RomanNumbers + "$")

    def excluders(self, registry: CharRegistry) -> Tuple[ExcluderPrototype, ...]:
        return (
            ApostropheExcluder(char_registry=registry),
            ReferenceExcluder(char_registry=registry),
            DottedNumberExcluder(char_registry=registry),
        )

    def roman_to_number(self, inp: str) -> str:
        out = roman_number(inp)
        if out > 2:
            out = 2
        return str(out)

    def replacer(self, inp: str):
        if self.re_roman_number.match(inp):  # Before the excluders
            return self.roman_to_number(inp)
        return super(FroMemorizingTokenizer, self).replacer(inp)

    def replace(self, token: str) -> str:
        return self.re_remove_ending_apostrophe.sub("", token)


# ---- from models/fro/processor.py
class FroRulesProcessor(RuleBasedProcessor):
    """ Fro Dataset has not all punctuation signs in it, we remove it and posttag it automatically

    """
    PONCTU: Pattern = re.compile(r"^\W+$")
    NUMBER: Pattern = re.compile(r"\d+")
    PONFORT = [".", "...", "!", "?"]

    def rules(self, annotation: Dict[str, str]) -> Dict[str, str]:
        token = annotation["form"]
        if self.PONCTU.match(token):
            if token in self.PONFORT:
                pos = "PONfrt"
            else:
                pos = "PONfbl"
            return {"form": token, "lemma": token, "POS": pos, "morph": "MORPH=empty", "treated": token}
        elif self.NUMBER.match(token):
            annotation["pos"] = "ADJcar"
        elif annotation["treated"] == "2":
            annotation["lemma"] = str(roman_number(annotation["form"]))
        return annotation


class FroGlueProcessor(GlueProcessor):
    """ We glue morphological features into one column

    """
    OUTPUT_KEYS = ["form", "lemma", "POS", "morph"]
    GLUE = {"morph": ["MODE", "TEMPS", "PERS.", "NOMB.", "GENRE", "CAS", "DEGRE"]}
    EMPTY_TAG: Dict[str, str] = {"CAS": "CAS=x",
                                 "NOMB.": "NOMB.=x",
                                 "DEGRE": "DEGRE=x",
                                 "MODE": "MODE=x",
                                 "TEMPS": "TEMPS=x",
                                 "GENRE": "GENRE=x",
                                 "PERS.": "PERS.=x"}

    def _get_glued(self, glued_task: str, token_dict: Dict[str, str]):
        return token_dict[glued_task]  # Tempfix because tasks contains their own name


# ---- from models/fro/imports.py
def fro_pipeline(max_tokens=256):
    tokenizer = FroMemorizingTokenizer()
    processor = chained(
        partial(FroRulesProcessor, apply_on_reinsert=True),
        partial(MemoryzingProcessor, tokenizer_memory=tokenizer),
        FroGlueProcessor,
        RenamedTaskProcessor({"pos": "POS", "NOMB": "NOMB.", "PERS": "PERS."})
    )
    iterator = iterator_for(tokenizer, max_tokens, exclude=[GenericExcludePatterns.Punctuation_and_Underscore])
    return iterator, processor


# ---- from models/freem/excluders.py
AUJOURDHUI_CONSTANT = "#AUJOURDHUI#"

CLITICS = tuple(sorted([
    '-ce', '-ci', '-elle', '-elles', '-en', '-eux', '-il', '-ils', '-je', '-la', '-le',
    '-les', '-leur', '-leurs',
    '-lui', '-là', '-m', '-me', '-moi', '-même', '-mêmes', '-nous', '-on', '-t',
    '-te', '-toi', '-tu', '-un',
    '-une', '-unes', '-uns', '-vous', '-y',
    # No idea what was the goal of the following line...
    # r'-m字\d', r'-t字\d'  # 字 replaces all kinds of apostrophe
], key=len, reverse=True))

# Abbreviations separated by `; ` (SEMICOLON+SPACE)
# You can use regexp inside this list, such as [Cc]f. but I would rather recommend to add both `cf.; Cf;`
#   for readability.
ABBREVIATIONS = sorted(list(set(
    "Acad.; Adj.; Agricol.; Agricul.; Apocal.; anc.; Bot.; Botan.; Botaniq.; ca.; cap.; capi.; cf.; Cf.; " 
    "Cha.; Chap.; Col.; Dic.; Diction.; Dictionn.; Eccl.; Écon.; Élem.; Fig.; Fr.; Geog.; Gram.; " 
    "Gramm.; Hist.; Ibid.; Ibid.; Inst.; Jard.; Jurisprud.; Latit.; Li.; Lib.; Libr.; Lig.; Lit.; " 
    "Littérat.; Liv.; Long.; Mar.; Mat.; Mathém.; Mech.; Med.; Med.; Mem.; Menuis.; Milit.; Mod.; " 
    "Mor.; Mr.; Monsr.; nat.; natur.; N.b.; Orat.; Ornith.; Ornythol.; Ornitholog.; Part.; Pag.; " 
    "Pharm.; Phil.; Philos.; Pl.; Pl.; Politiq.; P.S.; Phys.; Physiq.; Sr.; St.; Subst.; s.f.; " 
    "S.M.; s.m.; Tab.; Théât.; Trév.; Tom.; Vol.; V. n.; V. a.; V. act.; Zoo.; " 
    "Zoolog.".split("; ")
)), key=len, reverse=True)


class AujourdhuiExcluder(ExcluderPrototype):
    """ Normalizes Aujourd'hui before it goes into splitting sentences

    >>> excl = AujourdhuiExcluder()
    >>> len(excl.before_sentence_tokenizer("Aujourd'hui j'ai poney").split()) == 3
    True
    >>> len(excl.after_sentence_tokenizer("Aujourd字0hui j'ai poney").split()) == 3
    True
    >>> excl.after_sentence_tokenizer(excl.before_sentence_tokenizer("Aujourd'hui j'ai poney"))
    "Aujourd'hui j'ai poney"
    """
    def __init__(self, char_registry: Optional[CharRegistry] = None, apostrophe: str = chars.APOSTROPHE):
        self.char_registry: CharRegistry = char_registry or CharRegistry()
        self.apostrophes = apostrophe
        self.re = re.compile("(aujourd)(["+self.apostrophes+"])(hui)", flags=re.IGNORECASE)

    def _replace(self, regex_match: Match) -> str:
        return regex_match.group(1) + \
               self.char_registry[AUJOURDHUI_CONSTANT] + \
               str(self.apostrophes.index(regex_match.group(2))) +\
               regex_match.group(3)

    def before_sentence_tokenizer(self, value: str) -> str:
        return self.re.sub(self._replace, value)

    def after_sentence_tokenizer(self, value: str) -> str:
        for index_apo, apostrophe in enumerate(self.apostrophes):
            value = value.replace(
                self.char_registry[AUJOURDHUI_CONSTANT] + str(index_apo),
                apostrophe
            )
        return value


class FrenchCliticsExcluder(ExcluderPrototype):
    def __init__(self,
                 clitics: Tuple[str, ...] = CLITICS, char_registry: Optional[CharRegistry] = None,
                 add_space_before: bool = True, add_space_after: bool = True,
                 apostrophes: str = chars.APOSTROPHE):
        self.clitics = clitics
        self.char_registry: CharRegistry = char_registry or CharRegistry()
        self.apostrophes = apostrophes
        self.re = re.compile(
            r"((-)(t))?(-)(" +
            r"|".join([tok.replace("-", "") for tok in self.clitics]) +
            # We use apostrophe_mask and the \d because a mask could have already been applied
            r")([" + self.apostrophes + r"]|" +
            self.char_registry[self.char_registry.APOSTROPHE_CONSTANT] + r"\d|\b|$)",
            flags=re.IGNORECASE
        )

        # Space handling
        self.space_before: str = ""
        if add_space_before:
            self.space_before = " "

        self.space_after: str = ""
        if add_space_after:
            self.space_after = " "

    def _replace_clitic(self, match: Match) -> str:
        # Group 1: - (of -t)
        # Group 2: t (of -t)
        # Group 3: - (of clitic)
        # Group 4: t (the clitic)
        # Group 5: apostrophe or word boundary
        g0, g1, g2, g3, g4, g5 = match.groups()
        before = ""
        if g0:
            before = self.char_registry["-"]+"t"

        return self.space_before + before + self.char_registry["-"] + g4 + g5 + self.space_after

    def before_sentence_tokenizer(self, value: str) -> str:
        """ Normalize before sentence is tokenized

        >>> excl = FrenchCliticsExcluder()
        >>> excl.before_sentence_tokenizer("A-t-il mangé le peut-être que moi-même je connais ?")
        'A 精t精il  mangé le peut-être que moi 精même  je connais ?'

        Note that it introduces a secondary space.

        >>> excl.before_sentence_tokenizer("Va-t'en va-nu-pieds !")
        "Va 精t' en va-nu-pieds !"

        """
        return self.re.sub(
            self._replace_clitic,
            value
        )

    def after_sentence_tokenizer(self, value: str) -> str:
        return value.replace(self.char_registry["-"], "-")


# ---- from models/freem/tokenizer.py
""" This code has been removed for now, might be reused later

    # ToDo: Transform into Agglutinated excluder ?
    _data_re_keep_together = "peut-être, peut-estre, sur-tout, long-temps, par-tout, vis-à-vis".split(", ")
    re_keep_together = re.compile(
        r"("+"|".join([
            token
            for token in _data_re_keep_together
        ])+r")(?:\b|$)",
        flags=re.IGNORECASE
    )

    def replace_keep_together(self, regex_match) -> str:
        return regex_match.group(0).replace("-", "分")
"""


class FrMemorizingTokenizer(RuleTokenizer):
    re_remove_ending_apostrophe = re.compile(regexps.ENDING_APOSTROPHE)

    def excluders(self, registry: CharRegistry) -> Tuple[ExcluderPrototype, ...]:
        return (
            AujourdhuiExcluder(char_registry=registry),
            ApostropheExcluder(char_registry=registry),
            FrenchCliticsExcluder(char_registry=registry),
            CompoundAbbreviationsExcluder(abbrs=ABBREVIATIONS, ignore_case=False, char_registry=registry),
            ReferenceExcluder(char_registry=registry),
        )

    def replace(self, token: str) -> str:
        return self.re_remove_ending_apostrophe.sub("'", token)\
            .replace("-t-", "-")  # Temp feature until retrain has been done


# ---- from models/freem/processor.py
class FrGlueProcessor(FroGlueProcessor):
    """ The features are glued as for Old French (the model gives `MODE=imp` and not `imp`), without the degree """
    GLUE = {"morph": ["MODE", "TEMPS", "PERS.", "NOMB.", "GENRE", "CAS"]}
    EMPTY_TAG: Dict[str, str] = {"CAS": "CAS=x", "NOMB.": "NOMB.=x", "MODE": "MODE=x", "TEMPS": "TEMPS=x",
                                 "GENRE": "GENRE=x", "PERS.": "PERS.=x"}


# ---- from models/freem/imports.py
def freem_pipeline(max_tokens=256):
    tokenizer = FrMemorizingTokenizer()
    processor = chained(
        partial(MemoryzingProcessor, tokenizer_memory=tokenizer),
        FrGlueProcessor,
        RenamedTaskProcessor({"pos": "POS", "NOMB": "NOMB.", "PERS": "PERS."})
    )
    return iterator_for(tokenizer, max_tokens), processor


PROCESSES = {"fro": Process(fro_pipeline), "freem": Process(freem_pipeline)}
