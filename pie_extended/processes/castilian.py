""" Old Castilian: tokenizer, punctuation
"""
from pie_extended.processes import Process
from typing import Tuple
from pie_extended.pipeline.tokenizers.rules import RuleTokenizer
from pie_extended.pipeline.tokenizers.utils.excluder import (
    ReferenceExcluder,
    ExcluderPrototype,
    RegexpExcluder,
    CompoundAbbreviationsExcluder,
    CharRegistry,
    DEFAULT_CHAR_REGISTRY
)
import regex as re
from typing import Dict
from pie_extended.pipeline.postprocessor.proto import ProcessorPrototype
from functools import partial
from pie_extended.pipeline.build import chained, iterator_for
import warnings
from pie_extended.pipeline.postprocessor.memory import MemoryzingProcessor


# ---- from models/osp/_params.py
ABBREVIATIONS = ["Sr.", "Sra.", "Dn.", "Dña.", "Fr.", "Vd.", "etc.", "S.", "Sto.", "Sta."]

# Punctuation present in the models' word encoder (label_encoder of both tars): the models were trained on it,
# so it is tagged rather than excluded.
KNOWN_PUNCTUATION = ["!", "&", "'", ",", "-", ".", "/", ":", ";", "?", "¡", "¿", "…", "//", "&…"]


# ---- from models/osp/tokenizer.py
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


# ---- from models/osp/processor.py
_PUNCT = re.compile(r"^[\W_]+$")


class OspPunctProcessor(ProcessorPrototype):
    """ Reinserted punctuation gets the model's PUNCT tag and is its own lemma

    >>> x = OspPunctProcessor()
    >>> x.set_tasks(["lemma", "POS"])
    ['lemma', 'POS']
    >>> x.reinsert("¶") == {"form": "¶", "lemma": "¶", "POS": "PUNCT"}
    True
    >>> x.reinsert("[REF:1]") == {"form": "[REF:1]", "lemma": "_", "POS": "_"}
    True
    """

    def reinsert(self, form: str) -> Dict[str, str]:
        annotations = super(OspPunctProcessor, self).reinsert(form)
        if _PUNCT.match(form):
            if "lemma" in annotations:
                annotations["lemma"] = form
            if "POS" in annotations:
                annotations["POS"] = "PUNCT"
        return annotations


# ---- from models/osp/imports.py
# Punctuation and underscores, except what the model knows
UnknownPunctuation = re.compile(
    r"^(?!(?:" + "|".join(re.escape(p) for p in KNOWN_PUNCTUATION) + r")$)[_\W]+$"
)


def osp_pipeline(max_tokens=256):
    warnings.warn(
        "The Old Castilian (osp) models are a proof of concept (dummy models): "
        "their output should not be relied upon.",
        UserWarning,
        stacklevel=2
    )
    tokenizer = OspMemorizingTokenizer()
    processor = chained(partial(MemoryzingProcessor, tokenizer_memory=tokenizer), OspPunctProcessor())
    return iterator_for(tokenizer, max_tokens, exclude=[UnknownPunctuation]), processor


PROCESSES = {"osp": Process(osp_pipeline)}
