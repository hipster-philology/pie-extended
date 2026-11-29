from functools import partial

from pie_extended.pipeline.build import chained, iterator_for
import subprocess
import sys

from . import SpacyModel
from .tokenizer import GreCyMemorizingTokenizer
from pie_extended.pipeline.postprocessor.proto import ProcessorPrototype
from pie_extended.pipeline.postprocessor.memory import MemoryzingProcessor

GRECY_VERSION = "v3.8.2"
WHEEL = "https://github.com/jmyerston/greCy/releases/download/{v}/{name}-{v_}-py3-none-any.whl"


def get_iterator_and_processor(max_tokens=256):
    tokenizer = GreCyMemorizingTokenizer()
    processor = chained(partial(MemoryzingProcessor, tokenizer_memory=tokenizer), ProcessorPrototype())
    return iterator_for(tokenizer, max_tokens), processor


def addons(name: str = None) -> bool:
    """ Installs a spaCy pipeline (a wheel published on GreCy's releases) in the current environment

    :param name: Name of the pipeline. By default, the one of the model (`SpacyModel`): changing it there changes
        what the model runs **and** what `pie-extended install-addons grc_grecy` installs
    """
    name = name or SpacyModel
    url = WHEEL.format(v=GRECY_VERSION, v_=GRECY_VERSION.lstrip("v"), name=name)
    command = [sys.executable, "-m", "pip", "install", url]
    print("Running: " + " ".join(command))
    return subprocess.call(command) == 0
