from ...papie import papie_models
from ...utils import Metadata

MODEL_NAME = "hy_hyw"

DESC = Metadata(
        "Western Armenian",
        "hyw",  # ISO 639-3
        ["Chahan Vidal-Gorène", "Nadi Tomeh", "Victoria Khurshudyan"],
        "Pie Model for Lemmatization, POS Tagging, and Morphological Analysis of Western Armenian, trained using Universal Dependencies for Western Armenian.",
        "https://aclanthology.org/2024.nlp4dh-1.42/"
)

# The models are on Hugging Face (papie:), downloaded when first used or by `pie-extended download`
DOWNLOADS = []


Models = papie_models("biblissima-textes/papie-legacy", "hy_hyw/*", [
    "lemma",
    "pos",
    "abbr",
    "adptype",
    "animacy",
    "aspect",
    "case",
    "connegative",
    "definite",
    "degree",
    "deixis",
    "echo",
    "hyph",
    "mood",
    "number",
    "numform",
    "numtype",
    "person",
    "person[psor]",
    "polarity",
    "polite",
    "poss",
    "prontype",
    "reflex",
    "style",
    "subcat",
    "tense",
    "typo",
    "verbform",
    "voice"
])
