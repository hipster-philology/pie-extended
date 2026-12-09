""" Ancient Greek: tokenizers (Pie, GreCy), pipelines, and what the models of spaCy and Sôtêr install
"""
from pie_extended.processes import Process
import regex as re
from typing import Tuple
import unicodedata
from pie_extended.pipeline.tokenizers.rules import RuleTokenizer
from pie_extended.pipeline.tokenizers.utils.excluder import (
    ReferenceExcluder,
    ExcluderPrototype,
    CharRegistry,
    DEFAULT_CHAR_REGISTRY
)
from functools import partial
from pie_extended.pipeline.build import chained, iterator_for
from pie_extended.pipeline.postprocessor.proto import ProcessorPrototype
from pie_extended.pipeline.postprocessor.memory import MemoryzingProcessor
import subprocess
import sys


# ---- from models/grc/tokenizer.py
class GrcMemorizingTokenizer(RuleTokenizer):
    re_add_space_around_punct = re.compile(r"(\s*)([^\w\s])(\s*)")

    def new_char_registry(self) -> CharRegistry:
        return DEFAULT_CHAR_REGISTRY

    def excluders(self, registry: CharRegistry) -> Tuple[ExcluderPrototype, ...]:
        return (ReferenceExcluder(char_registry=registry),)

    def replace(self, token: str) -> str:
        return unicodedata.normalize("NFKD", token)


# ---- from models/grc/imports.py
def grc_pipeline(max_tokens=256):
    tokenizer = GrcMemorizingTokenizer()
    processor = chained(partial(MemoryzingProcessor, tokenizer_memory=tokenizer), ProcessorPrototype())
    return iterator_for(tokenizer, max_tokens), processor


# ---- from models/grc_grecy/tokenizer.py
# GreCy only handles elisions if they are written with the modifier letter apostrophe (U+02BC)
MODIFIER_APOSTROPHE = "ʼ"
# Every way to write an apostrophe/elision mark: ASCII, right quote, koronis (U+1FBD), psili (U+1FBF), modifier letter
APOSTROPHES = "'’᾽᾿ʼ"
_APOSTROPHES = re.compile("[{}]".format(APOSTROPHES))


class GreCyMemorizingTokenizer(GrcMemorizingTokenizer):
    # Unlike the Pie Greek tokenizer, apostrophes are not split off: in the UD treebanks GreCy is trained on,
    # an elision is part of its word (δι᾽ αὐτοῦ -> `δι᾽`, `αὐτοῦ`). The price: a quote written with `'` stays glued.
    re_add_space_around_punct = re.compile(r"(\s*)([^\w\s{}])(\s*)".format(APOSTROPHES))

    def replacer(self, inp: str):
        for excluder in self.normalizers:
            if not excluder.can_be_replaced and excluder.exclude_regexp.match(inp):
                return inp
        # spaCy models are trained on composed characters; the original is kept in the `treated` column
        return _APOSTROPHES.sub(MODIFIER_APOSTROPHE, unicodedata.normalize("NFC", inp))


# ---- from models/grc_grecy/imports.py
GRECY_VERSION = "v3.8.2"
WHEEL = "https://github.com/jmyerston/greCy/releases/download/{v}/{name}-{v_}-py3-none-any.whl"


def grecy_pipeline(max_tokens=256):
    tokenizer = GreCyMemorizingTokenizer()
    processor = chained(partial(MemoryzingProcessor, tokenizer_memory=tokenizer), ProcessorPrototype())
    return iterator_for(tokenizer, max_tokens), processor


def grecy_addons(model=None, name: str = None) -> bool:
    """ Installs a spaCy pipeline (a wheel published on GreCy's releases) in the current environment

    :param model: The model of the registry. Its spaCy pipeline (`Model.spacy_model`) is the one that is installed: changing
        it there changes what the model runs **and** what `pie-extended install-addons grc_grecy` installs
    :param name: Another pipeline to install
    """
    name = name or model.spacy_model
    url = WHEEL.format(v=GRECY_VERSION, v_=GRECY_VERSION.lstrip("v"), name=name)
    command = [sys.executable, "-m", "pip", "install", url]
    print("Running: " + " ".join(command))
    return subprocess.call(command) == 0


# ---- from models/grc_soter/imports.py
def soter_addons(model=None, name: str = None) -> bool:
    """ What `pie-extended install-addons grc_soter` runs: installs the spaCy pipeline, and fetches Sôtêr (that is then
    in the cache of Hugging Face: it is also downloaded at first use, if you do not run this) """
    if not grecy_addons(model, name):
        return False
    from huggingface_hub import snapshot_download
    repo = model.soter.split(":", 1)[1].split("#")[0]
    print("Fetching " + repo)
    snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "tables/*"])
    return True


# ---- grc_ikelos: the variants `ikelos` and `ikelos-gold` of the model read the analyses of Ikelos, at the commit of the training
IKELOS = "ikelos @ git+https://github.com/jmyerston/ikelos@d0f98292840e7eb827626b4961672ced51e7fcf3"


def ikelos_addons(model=None, name: str = None) -> bool:
    """ What `pie-extended install-addons grc_ikelos` runs: installs Ikelos (it is not on PyPI) at the commit that the model
    was trained with """
    command = [sys.executable, "-m", "pip", "install", name or IKELOS]
    print("Running: " + " ".join(command))
    return subprocess.call(command) == 0


PROCESSES = {"grc": Process(grc_pipeline), "ikelos": Process(grc_pipeline, addons=ikelos_addons), "grecy": Process(grecy_pipeline, addons=grecy_addons),
             "soter": Process(grecy_pipeline, addons=soter_addons)}
