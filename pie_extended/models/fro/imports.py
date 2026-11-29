from functools import partial

from pie_extended.pipeline.build import chained, iterator_for
from pie_extended.pipeline.iterators.proto import GenericExcludePatterns
from .processor import FroRulesProcessor, FroGlueProcessor
from pie_extended.pipeline.postprocessor.proto import RenamedTaskProcessor
from .tokenizer import FroMemorizingTokenizer
from pie_extended.pipeline.postprocessor.memory import MemoryzingProcessor


def get_iterator_and_processor(max_tokens=256):
    tokenizer = FroMemorizingTokenizer()
    processor = chained(
        partial(FroRulesProcessor, apply_on_reinsert=True),
        partial(MemoryzingProcessor, tokenizer_memory=tokenizer),
        FroGlueProcessor,
        RenamedTaskProcessor({"pos": "POS", "NOMB": "NOMB.", "PERS": "PERS."})
    )
    iterator = iterator_for(tokenizer, max_tokens, exclude=[GenericExcludePatterns.Punctuation_and_Underscore])
    return iterator, processor

