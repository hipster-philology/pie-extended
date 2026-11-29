from functools import partial

from pie_extended.pipeline.build import chained, iterator_for
import warnings

import regex as re

from pie_extended.pipeline.postprocessor.memory import MemoryzingProcessor
from .processor import OspPunctProcessor
from ._params import KNOWN_PUNCTUATION
from .tokenizer import OspMemorizingTokenizer


# Punctuation and underscores, except what the model knows
UnknownPunctuation = re.compile(
    r"^(?!(?:" + "|".join(re.escape(p) for p in KNOWN_PUNCTUATION) + r")$)[_\W]+$"
)


def get_iterator_and_processor(max_tokens=256):
    warnings.warn(
        "The Old Castilian (osp) models are a proof of concept (dummy models): "
        "their output should not be relied upon.",
        UserWarning,
        stacklevel=2
    )
    tokenizer = OspMemorizingTokenizer()
    processor = chained(partial(MemoryzingProcessor, tokenizer_memory=tokenizer), OspPunctProcessor())
    return iterator_for(tokenizer, max_tokens, exclude=[UnknownPunctuation]), processor
