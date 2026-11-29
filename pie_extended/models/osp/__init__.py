from ...papie import papie_models
from ...utils import Metadata

DESC = Metadata(
        "Old Castilian (dummy models)",
        "osp",
        ["Thibault Clérice"],
        "Placeholder lemmatisation and POS-tagging models for Old Castilian",
        "https://github.com/Biblissima-Textes-Global-Corpora/dummy-models/releases/tag/castillan"
)

_RELEASE = "https://github.com/Biblissima-Textes-Global-Corpora/dummy-models/releases/download/castillan/"

# The models are on Hugging Face (papie:), downloaded when first used or by `pie-extended download`
DOWNLOADS = []


Models = papie_models("biblissima-textes/papie-legacy", "osp/*", [
    "lemma",
    "POS"
])
