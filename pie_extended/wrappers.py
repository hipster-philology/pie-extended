""" Models as wrappers around the models of Hugging Face.

A model of Pie Extended **is** a model of PaPie 1.0, named by its repository and its variant
(`biblissima-textes/papie-latin#morph`). What Pie Extended adds around it is a *wrapper*: the known processes that go
with the model (tokenizer, processor of the tagset, exclusions, disambiguator), and the short name (`lasla`) that
it has had. The processes are code and stay in their package (`pie_extended/models/<name>`); the wrapper is the
mapping from the Hugging Face model to them.

>>> wrapper_of("biblissima-textes/papie-latin#morph")
'lasla'
>>> wrapper_of("biblissima-textes/papie-latin#morph@abc123")   # a revision does not change the wrapper
'lasla'
>>> wrapper_of("someone/other-model#v") is None
True
>>> hub_key("papie:biblissima-textes/papie-latin#morph@abc123")
'biblissima-textes/papie-latin#morph'
"""
import importlib.util
import types
from typing import Dict, List, Optional, Tuple

from .papie import PAPIE, papie_models, parse
from .spec import model_spec


def hub_key(name: str) -> str:
    """ `repository#variant` of a name of model: the prefix `papie:` and the revision are not part of it """
    repo, variant, _ = parse(name)
    return repo + ("#" + variant if variant else "")


def wrappers() -> Dict[str, str]:
    """ `{repository#variant: name of the package that wraps it}`, for the packages that run one model of PaPie 1.0 """
    from importlib import import_module
    from . import models
    table = {}
    for name in models.modules:
        spec = model_spec(getattr(import_module("{}.{}".format(models.__name__, name)), "Models", ""))
        if len(spec) == 1 and spec[0][0].startswith(PAPIE):
            table[hub_key(spec[0][0])] = name
    return table


def wrapper_of(name: str) -> Optional[str]:
    """ The package that wraps a model of Hugging Face, if there is one """
    return wrappers().get(hub_key(name)) if name.startswith(PAPIE) or "/" in name else None


def is_hub_name(name: str) -> bool:
    return name.startswith(PAPIE) or "/" in name


def hub_tasks(repo: str, variant: Optional[str], revision: Optional[str] = None) -> List[str]:
    """ The heads of a model of Hugging Face, from its `config.json` (a few KB): nothing else is downloaded """
    import json
    from huggingface_hub import hf_hub_download
    if variant and variant.endswith("/*"):
        raise ValueError("The tasks of a pack cannot be known without loading it: give them with --model_path "
                         "\"<papie:{}#{},task,task>\"".format(repo, variant))
    config = hf_hub_download(repo, "{}/config.json".format(variant) if variant else "config.json", revision=revision)
    with open(config, encoding="utf-8") as f:
        return list(json.load(f)["tasks"])


# {repository#variant: package whose processes are used}, set by `wrap_as`
WRAP_AS: Dict[str, str] = {}


def wrap_as(name: str, package: str) -> None:
    """ Runs a model of Hugging Face that has no wrapper with the processes of a package (`lasla`: its tokenizer, tagset
    and disambiguator), instead of the generic ones

    :raises ValueError: If the package does not exist
    """
    from . import models
    if package not in models.modules and not importlib.util.find_spec("{}.{}".format(models.__name__, package)):
        raise ValueError("Unknown wrapper {!r}. Available: {}".format(package, ", ".join(models.modules)))
    WRAP_AS[hub_key(name)] = package


def generic(name: str) -> types.SimpleNamespace:
    """ A model of Hugging Face that has no wrapper: simple tokenizer, no post-processing, the tasks of the model,
    whatever they are. It is a package that is not in the list of the models """
    from . import models
    from .models import _generic
    from .utils import Metadata
    repo, variant, revision = parse(name)
    tasks = hub_tasks(repo, variant, revision)
    key = repo + ("#" + variant if variant else "")
    module = types.SimpleNamespace(
        __name__="{}._generic".format(models.__name__),
        DESC=Metadata(key, "", [], "A model of Hugging Face, with no wrapper (generic tokenizer and columns)",
                      "https://huggingface.co/" + repo),
        DOWNLOADS=[], Models=papie_models(repo, variant, tasks, revision), IMPORTS=_generic,
    )
    package = WRAP_AS.get(key)
    if package:  # the processes of a package, the heads of this model
        module.IMPORTS = importlib.import_module("{}.{}.imports".format(models.__name__, package))
        module.DESC = module.DESC._replace(
            lang=importlib.import_module("{}.{}".format(models.__name__, package)).DESC.lang)
    return module


def resolve(name: str) -> Tuple[Optional[str], Optional[types.SimpleNamespace]]:
    """ (package, None) for a name of a package or a model of Hugging Face that is wrapped by one, (None, generic) otherwise """
    from . import models
    if name in models.modules:
        return name, None
    if is_hub_name(name):
        package = wrapper_of(name)
        return (package, None) if package else (None, generic(name))
    if "/" not in name and importlib.util.find_spec("{}.{}".format(models.__name__, name)):
        return name, None  # A package that is not in the list (no model of Hugging Face to run): its processes can be used
    raise ValueError("Unknown model {!r}. Available: {}, or a model of Hugging Face (`organisation/repository#variant`)".format(
        name, ", ".join(models.modules)))
