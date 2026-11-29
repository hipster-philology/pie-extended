from typing import Tuple

from pie_extended.models.osp._params import ABBREVIATIONS
from pie_extended.pipeline.tokenizers.rules import RuleTokenizer
from pie_extended.pipeline.tokenizers.utils.excluder import (
    ReferenceExcluder,
    ExcluderPrototype,
    RegexpExcluder,
    CompoundAbbreviationsExcluder,
    CharRegistry,
    DEFAULT_CHAR_REGISTRY
)


class OspMemorizingTokenizer(RuleTokenizer):
    """ Nothing is replaced: what the tagger sees is the text

    >>> x = OspMemorizingTokenizer()
    >>> list(x.sentence_tokenizer("El rey don Alfonso fabló. Dixo Sr. Cid."))
    [['El', 'rey', 'don', 'Alfonso', 'fabló', '.'], ['Dixo', 'Sr.', 'Cid', '.']]
    """
    strict_lower = True

    def new_char_registry(self) -> CharRegistry:
        return DEFAULT_CHAR_REGISTRY

    def excluders(self, registry: CharRegistry) -> Tuple[ExcluderPrototype, ...]:
        return (
            ReferenceExcluder(char_registry=registry),
            ReferenceExcluder(regex_string=r"(\[IGN:[^\]]+\])", char_registry=registry),
            RegexpExcluder(r"(\p{Greek}+)"),
            RegexpExcluder(r"(\p{No})"),
            CompoundAbbreviationsExcluder(abbrs=ABBREVIATIONS, ignore_case=False, char_registry=registry)
        )
