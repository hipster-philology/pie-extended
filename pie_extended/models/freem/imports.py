from functools import partial

from pie_extended.pipeline.build import chained, iterator_for
from .tokenizer import FrMemorizingTokenizer
from pie_extended.pipeline.postprocessor.proto import RenamedTaskProcessor
from pie_extended.pipeline.postprocessor.memory import MemoryzingProcessor
from .processor import FrGlueProcessor


def get_iterator_and_processor(max_tokens=256):
    tokenizer = FrMemorizingTokenizer()
    processor = chained(
        partial(MemoryzingProcessor, tokenizer_memory=tokenizer),
        FrGlueProcessor,
        RenamedTaskProcessor({"pos": "POS", "NOMB": "NOMB.", "PERS": "PERS."})
    )
    return iterator_for(tokenizer, max_tokens), processor

