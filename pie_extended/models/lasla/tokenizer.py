import regex as re
from typing import Tuple
from unidecode import unidecode

from pie_extended.models.lasla._params import abbrs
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
