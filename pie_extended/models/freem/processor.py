from typing import Dict

from pie_extended.models.fro.processor import FroGlueProcessor


class FrGlueProcessor(FroGlueProcessor):
    """ The features are glued as for Old French (the model gives `MODE=imp` and not `imp`), without the degree """
    GLUE = {"morph": ["MODE", "TEMPS", "PERS.", "NOMB.", "GENRE", "CAS"]}
    EMPTY_TAG: Dict[str, str] = {"CAS": "CAS=x", "NOMB.": "NOMB.=x", "MODE": "MODE=x", "TEMPS": "TEMPS=x",
                                 "GENRE": "GENRE=x", "PERS.": "PERS.=x"}
