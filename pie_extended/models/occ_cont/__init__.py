from ...papie import papie_models
from ...utils import Metadata


DESC = Metadata(
    "OccitanContemporain",
    "occ_cont",
    ["Oriane Nédey", "Juliette Janès"],
    "Model trained on ...",
    "https://github.com/DEFI-COLaF/modeles-papie"
)

VERSION = "v0.0.1"
# The models are on Hugging Face (papie:), downloaded when first used or by `pie-extended download`
DOWNLOADS = []

Models = papie_models("biblissima-textes/papie-legacy", "occ_cont/*", [
    "lemma",
    "pos"
])
