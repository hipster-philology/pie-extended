from ...papie import papie_models
from ...utils import Metadata


MODEL_NAME = "hy_hye"

DESC = Metadata(
        "Eastern Armenian",
        "hye",  # ISO 639-3
        ["Chahan Vidal-Gorène", "Nadi Tomeh", "Victoria Khurshudyan"],
        "Pie Model for Lemmatization, POS Tagging, and Morphological Analysis of Eastern Armenian, trained using Universal Dependencies for Eastern Armenian.",
        "https://aclanthology.org/2024.nlp4dh-1.42/"
)
# The models are on Hugging Face (papie:), downloaded when first used or by `pie-extended download`
DOWNLOADS = []


Models = papie_models("biblissima-textes/papie-legacy", "hy_hye/*", [
    "lemma",
    "pos",
    "abbr",
    "adptype",
    "animacy",
    "aspect",
    "case",
    "definite",
    "degree",
    "mood",
    "nametype",
    "number",
    "number[psor]",
    "numform",
    "numtype",
    "person",
    "person[psor]",
    "polarity",
    "polite",
    "poss",
    "prontype",
    "subcat",
    "tense",
    "verbform",
    "voice"
])
