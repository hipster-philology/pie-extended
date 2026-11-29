from ...papie import papie_models
from ...utils import Metadata

DESC = Metadata(
        "Middle Dutch",
        "dum",
        ["Mike Kestemont"],
        "Middle Dutch Model",
        "https://github.com/hipster-philology/middle-dutch-model"
)

VERSION = "0.0.1"
# The models are on Hugging Face (papie:), downloaded when first used or by `pie-extended download`
DOWNLOADS = []


Models = papie_models("biblissima-textes/papie-legacy", "dum/*", [
    "lemma"
])
