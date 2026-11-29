Taggers
=======

A tagger turns tokens into predictions, and drives the whole pipeline: data iterator, disambiguation, processor.

The base
--------

.. automodule:: pie_extended.tagger
   :members:
   :show-inheritance:

Composite (PaPie 1.0, Sôtêr, spaCy)
-----------------------------------

.. automodule:: pie_extended.composite_tagger
   :members:
   :show-inheritance:

Backends
--------

``BACKENDS`` maps the ``Backend`` of a model (``composite``, ``spacy``) to its tagger, and
``pie_extended.backends`` is the one place to import them from (``ExtensibleTagger``, ``SpacyTagger``, ``CompositeTagger``,
``PapieTagger``, ``SoterLemmatizer``): importing it needs neither PaPie, spaCy nor transformers.

spaCy
-----

.. automodule:: pie_extended.spacy_tagger
   :members:
   :show-inheritance:
