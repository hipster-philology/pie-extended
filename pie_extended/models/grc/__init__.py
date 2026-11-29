from ...papie import papie_models
from ...utils import Metadata

DESC = Metadata(
        "Ancient Greek",
        "grc",
        ["Thibault Clérice", "Oriane Nédey", "Rachel Bawden", "Benoît Sagot"],
        "Ancient and Byzantine Greek: lemmas aligned to the headwords of the LSJ, and the universal part of speech",
        "https://huggingface.co/biblissima-textes/papie-greek"
)

# The models are on Hugging Face (papie:), downloaded when first used or by `pie-extended download`
DOWNLOADS = []

Models = papie_models("biblissima-textes/papie-greek", "gold", ["lemma", "pos"])
