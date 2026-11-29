from functools import partial

from pie_extended.pipeline.build import chained, iterator_for
from pie_extended.pipeline.postprocessor.memory import MemoryzingProcessor
from pie_extended.models.occ_cont.tokenizer import OccMemorizingTokenizer
from pie_extended.pipeline.postprocessor.proto import ProcessorPrototype


def get_iterator_and_processor(max_tokens=256):
    tokenizer = OccMemorizingTokenizer()
    processor = chained(partial(MemoryzingProcessor, tokenizer_memory=tokenizer), ProcessorPrototype())
    return iterator_for(tokenizer, max_tokens), processor

