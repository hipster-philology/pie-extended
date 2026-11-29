Models and their processes
==========================

The table
---------

.. automodule:: pie_extended.models
   :members: Model, MODELS

The code of a family of languages
---------------------------------

.. autoclass:: pie_extended.processes.Process

Armenian
--------

The three Armenian models (``hy_hye``, ``hy_hyw``, ``hy_xcl``) share one tokenizer, and Classical Armenian has one more step: the
segmentation of its clitics, learned from the treebank (the method is the shared ``LearnedSegmenter``).

.. automodule:: pie_extended.processes.armenian
   :members: ArmenianTokenizer, CliticSegmenter, learn
