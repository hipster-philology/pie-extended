from pie_extended.models.hy_hye.imports import get_iterator_and_processor as _get_iterator_and_processor
from pie_extended.models.hy_xcl import segmenter as clitics
from pie_extended.pipeline.tokenizers.learned import learn


def get_iterator_and_processor(max_tokens=256):
    """ Same tokenization as the other Armenian models, plus the segmentation of the clitics (as in the treebank)
    if it was learned (`pie-extended install-addons hy_xcl`) """
    return _get_iterator_and_processor(max_tokens=max_tokens, segmenter=clitics.load_default())


def addons() -> bool:
    """ Learns where the Universal Dependencies treebank of Classical Armenian cuts the clitics (`զմեղս` -> `զ`, `մեղս`)

    The model expects pre-tokenized words like the ones of this treebank. The treebank is downloaded and the
    segmenter is trained (a few seconds); only what it learned is kept, in the downloads of the model.
    """
    from pie_extended.cli.utils import _download

    learn(clitics.CliticSegmenter, clitics.TREEBANK, clitics.make_tokenizer, clitics.default_path(), _download)
    return True
