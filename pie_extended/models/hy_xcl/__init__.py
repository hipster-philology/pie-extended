from ...papie import papie_models
from ...utils import Metadata

MODEL_NAME = "hy_xcl"

DESC = Metadata(
        "Classical Armenian",
        "xcl",  # ISO 639-3
        ["Chahan Vidal-Gorène", "Nadi Tomeh", "Victoria Khurshudyan"],
        "Pie Model for Lemmatization, POS Tagging, and Morphological Analysis of Classical Armenian, trained using Universal Dependencies for Classical Armenian.",
        "https://aclanthology.org/2024.nlp4dh-1.42/"
)

# The models are on Hugging Face (papie:), downloaded when first used or by `pie-extended download`
DOWNLOADS = []


Models = papie_models("biblissima-textes/papie-legacy", "hy_xcl/*", [
    "lemma",
    "pos",
    "aspect",
    "case",
    "deixis",
    "mood",
    "number",
    "numtype",
    "person",
    "poss",
    "prontype",
    "reflex",
    "tense",
    "verbform",
    "voice"
])
