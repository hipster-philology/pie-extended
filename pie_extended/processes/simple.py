""" Models with no tokenizer of their own: Middle Dutch, and a model of Hugging Face that nothing wraps
"""
from pie_extended.processes import Process
from pie_extended.pipeline.postprocessor.proto import ProcessorPrototype
from pie_extended.pipeline.iterators.proto import DataIterator
from pie_extended.pipeline.tokenizers.simple_tokenizer import LengthTokenizer


# ---- from models/dum/imports.py
def dum_pipeline(max_tokens=256):
    tokenizer = LengthTokenizer(35)
    processor = ProcessorPrototype()
    iterator = DataIterator(
        tokenizer=tokenizer,
        max_tokens=max_tokens
    )
    return iterator, processor


# ---- from models/_generic.py
def generic_pipeline(max_tokens=256):
    return DataIterator(max_tokens=max_tokens), ProcessorPrototype()


PROCESSES = {"dum": Process(dum_pipeline), "generic": Process(generic_pipeline)}
