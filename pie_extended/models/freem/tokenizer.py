import regex as re
from typing import Tuple

from pie_extended.pipeline.tokenizers.rules import RuleTokenizer
from pie_extended.pipeline.tokenizers.utils import regexps
from pie_extended.pipeline.tokenizers.utils.excluder import (
    ExcluderPrototype, CompoundAbbreviationsExcluder, ApostropheExcluder,
    ReferenceExcluder,
    CharRegistry
)
from pie_extended.models.freem.excluders import FrenchCliticsExcluder, ABBREVIATIONS, AujourdhuiExcluder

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
