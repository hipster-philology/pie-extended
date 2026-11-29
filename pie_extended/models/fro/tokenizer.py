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
