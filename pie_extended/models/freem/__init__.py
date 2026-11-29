from ...papie import papie_models
from ...utils import Metadata

DESC = Metadata(
        "Early Modern French",
        "freem",
        ["Simon Gabay", "Jean-Baptiste Camps", "Thibault Clérice", "Jean-Baptiste Tanguy", "Matthias Gille-Levenson",
         "Florian Cafiero"],
        "Standardizing linguistic data: method and tools for annotating(pre-orthographic) French",
        "https://github.com/FreEM-corpora/FreEMlpm"
)
VERSION ="v4"
# The models are on Hugging Face (papie:), downloaded when first used or by `pie-extended download`
DOWNLOADS = []


Models = papie_models("biblissima-textes/papie-legacy", "freem/*", [
    "lemma",
    "POS",
    "MODE",
    "TEMPS",
    "PERS",
    "NOMB",
    "GENRE",
    "CAS"
])
