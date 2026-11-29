from ...papie import papie_models
from ...utils import Metadata

DESC = Metadata(
    "Moyen Français (ENC)",
    "frm",
    ["Dugaz, Lucien", "Ing, Lucence", "Vidal-Gorène, Chahan", "Duval, Frédéric"],
    "Model trained on diverse corpora (1300–1529) for lemmatization, POS-tagging, and morphological analysis of Middle French",
    "https://zenodo.org/records/20522515"
)

VERSION = "20522515"

BASE_URL = "https://zenodo.org/records/" + VERSION + "/files/"

# The models are on Hugging Face (papie:), downloaded when first used or by `pie-extended download`
DOWNLOADS = []

Models = papie_models("biblissima-textes/papie-french", "middle-morph", [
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

