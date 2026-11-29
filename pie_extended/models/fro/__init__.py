from ...papie import papie_models
from ...utils import Metadata

DESC = Metadata(
    "Ancien Francais (ENC)",
    "fro",
    ["Jean-Baptiste Camps", "Ariane Pinche", "Thibault Clérice", "Frédéric Duval", "Lucence Ing", "Naomi KANAOKA"],
    "Model trained on diverse corpora (hagiography, geste, etc.)",
    "https://github.com/chartes/deucalion-model-af"
)

VERSION = "1.0.0"

# The models are on Hugging Face (papie:), downloaded when first used or by `pie-extended download`
DOWNLOADS = []

Models = papie_models("biblissima-textes/papie-french", "old-morph", [
    "MODE",
    "TEMPS",
    "PERS",
    "NOMB",
    "GENRE",
    "CAS",
    "DEGRE",
    "lemma",
    "POS"
])

