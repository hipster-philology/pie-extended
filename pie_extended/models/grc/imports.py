from functools import partial

from pie_extended.pipeline.build import chained, iterator_for
from .tokenizer import GrcMemorizingTokenizer
from pie_extended.pipeline.postprocessor.proto import ProcessorPrototype
from pie_extended.pipeline.postprocessor.memory import MemoryzingProcessor


def get_iterator_and_processor(max_tokens=256):
    tokenizer = GrcMemorizingTokenizer()
    processor = chained(partial(MemoryzingProcessor, tokenizer_memory=tokenizer), ProcessorPrototype())
    return iterator_for(tokenizer, max_tokens), processor

