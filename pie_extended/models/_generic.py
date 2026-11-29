""" Processes of a model of Hugging Face that has no wrapper: the simple tokenizer, and the columns of the model as they are """
from pie_extended.pipeline.iterators.proto import DataIterator
from pie_extended.pipeline.postprocessor.proto import ProcessorPrototype


def get_iterator_and_processor(max_tokens=256):
    return DataIterator(max_tokens=max_tokens), ProcessorPrototype()


def addons():
    return True
