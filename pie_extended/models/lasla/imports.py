from functools import partial

from pie_extended.pipeline.build import chained, iterator_for
from ...utils import get_path, ObjectCreator

from ...pipeline.disambiguators.lexicons import (
    NeedsDisambiguation, StraightAutodisambiguation, CategoryAutodisambiguation, GroupAutodisambiguation
)
from ...pipeline.disambiguators.autocat import Autocat, DisambiguationAsTask
from pie_extended.models.lasla.processor import LatinRulesProcessor, LatinGlueProcessor, MoodTenseVoice
from pie_extended.pipeline.iterators.proto import GenericExcludePatterns
from pie_extended.pipeline.postprocessor.proto import ProcessorPrototype
from pie_extended.models.lasla.tokenizer import LatMemorizingTokenizer
from pie_extended.pipeline.postprocessor.memory import MemoryzingProcessor
from pie_extended.pipeline.postprocessor.splitter import SplitterPostProcessor

# Tasks that must be tagged for the disambiguation to run (see `get_tagger(tasks=...)`)
DISAMBIGUATION_TASKS = ("lemma", "pos", "Dis")


def get_iterator_and_processor(max_tokens=256):
    tokenizer = LatMemorizingTokenizer()
    processor = chained(
        partial(LatinRulesProcessor, apply_on_reinsert=True),
        partial(SplitterPostProcessor, prefix="界", split_char="界"),
        partial(MemoryzingProcessor, tokenizer_memory=tokenizer),
        LatinGlueProcessor,
        MoodTenseVoice,
        ProcessorPrototype()
    )
    iterator = iterator_for(tokenizer, max_tokens, exclude=[GenericExcludePatterns.Punctuation_and_Underscore])
    return iterator, processor


def _get_disambiguator():
    pos = CategoryAutodisambiguation.from_file(
        get_path("lasla", "latin-pos.json"), category_key="pos", lemma_key="lemma")
    straight = StraightAutodisambiguation.from_file(
        get_path("lasla", "latin-straight.json"), lemma_key="lemma")
    impossible = NeedsDisambiguation.from_file(
        get_path("lasla", "latin-needs.json"), lemma_key="lemma")
    tasks = DisambiguationAsTask(task_name="Dis", separator="", undisambiguated_marker="?",
                                 lemma_key="lemma", empty_value="_", impossible_disambiguator=impossible)
    return Autocat(GroupAutodisambiguation(lemma_key="lemma", categorizers=(straight, pos, tasks)),
                   required=DISAMBIGUATION_TASKS)


Disambiguator: ObjectCreator = ObjectCreator(_get_disambiguator)


def addons():
    return True
