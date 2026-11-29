import regex as re
from typing import Tuple
import unicodedata

from pie_extended.pipeline.tokenizers.rules import RuleTokenizer
from pie_extended.pipeline.tokenizers.utils.excluder import (
    ReferenceExcluder,
    ExcluderPrototype,
    CharRegistry,
    DEFAULT_CHAR_REGISTRY
)


class GrcMemorizingTokenizer(RuleTokenizer):
    re_add_space_around_punct = re.compile(r"(\s*)([^\w\s])(\s*)")

    def new_char_registry(self) -> CharRegistry:
        return DEFAULT_CHAR_REGISTRY

    def excluders(self, registry: CharRegistry) -> Tuple[ExcluderPrototype, ...]:
        return (ReferenceExcluder(char_registry=registry),)

    def replace(self, token: str) -> str:
        return unicodedata.normalize("NFKD", token)
