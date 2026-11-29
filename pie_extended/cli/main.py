import click
import requests


from pie_extended.cli import utils
from pie_extended.spacy_tagger import PipelineNotFound
from pie_extended.wrappers import wrap_as, wrappers
from typing import Iterable



class ModelName(click.ParamType):
    """ The name of a model of the package (`lasla`), or a model of Hugging Face (`organisation/repository#variant`) """
    name = "model"

    def convert(self, value, param, ctx):
        try:
            utils.get_model(value)
        except ValueError as error:
            self.fail(str(error), param, ctx)
        except Exception as error:  # A model of the Hub that cannot be read
            self.fail("{}: {}".format(type(error).__name__, error), param, ctx)
        return value


MODEL = ModelName()


@click.group("pie-ext")
def pie_ext():
    """ Addon for Pie that allows you to download and install modules that you might be interested in """


@pie_ext.command("list")
@click.option("--full", is_flag=True, help="Display full information on models")
def print_list(full):
    """ List available model to download and use """
    click.echo("Available Models:")
    wrapped = {package: key for key, package in wrappers().items()}
    for module, desc in utils.get_list():
        click.echo("\t- {} ({}) : {}".format(
            click.style(module, bold=True),
            desc.lang,
            click.style(desc.title, underline=True)
        ))
        if module in wrapped:
            click.echo("\t\tWraps: {}".format(wrapped[module]))
        if full:
            click.echo("\t\tAuthor(s): {}".format(", ".join(desc.authors)))
            click.echo("\t\tDescription(s): {}".format(desc.description))
            click.echo("\t\tURL: {}".format(desc.link))


@pie_ext.command("download")
@click.argument("model", type=MODEL)
def download(model):
    """ Download a [model] for future availability. Check list for available models"""
    click.echo(click.style("Starting downloading...", bold=True))
    try:
        for index, file in enumerate(utils.download(model)):
            if index == 0:
                click.echo("{} files to download".format(file))
            else:
                click.echo("- {} downloaded".format(file))
    except requests.RequestException as e:
        raise click.ClickException("Download failed ({}). Nothing was kept for the failed file.".format(e)) from e
    except (ValueError, ImportError) as e:
        raise click.ClickException(str(e)) from e
    click.echo(click.style("Finished !", bold=True))


@pie_ext.command("tag")
@click.argument("model", type=MODEL)
@click.argument("filepath", nargs=-1, type=click.Path(exists=True, dir_okay=False))
@click.option("--no-tokenizer", "no_tokenizer", is_flag=True,
              help="Do not apply advanced tokenizer: new line = one word, two new lines = one sentence")
@click.option("--allow-n-failures", "allowed_failure", type=int, default=5,
              help="Number of failures before things crash")
@click.option("--batch_size", type=int, default=16,
              help="Group of sentences tagged together")
@click.option("--device", type=str, default="cpu",
              help="Use cpu or gpu for prediction")
@click.option("--debug", is_flag=True,
              help="Raise error when a file is not tagged correctly")
@click.option("--model_path", type=str, default=None,
              help="Run another model than the one of the package: its files and tasks, "
                   "\"<lemma.tar,lemma><pos.tar,pos>\", or the name of a spaCy pipeline (grc_proiel_sm)")
@click.option("--reset-exclude-patterns", "reset_patterns", is_flag=True, default=False,
              help="Reset exclude patterns")
@click.option("--add-pattern", "add_pattern",
              help="Add new exclude patterns  for token (Regular expression)", multiple=True)
@click.option("--max-tokens", "max_tokens",
              help="Maximum length of sentence", type=int, default=64)
@click.option("--tasks", "tasks", type=str, default=None,
              help="Comma separated list of columns to produce (e.g. lemma,POS). Models not needed "
                   "for them are neither loaded nor run. Default: everything")
@click.option("--space-after/--no-space-after", "space_after", default=True,
              help="Output a SpaceAfter column (No when the next token is glued to the token). "
                   "Cannot be used with --no-tokenizer")
@click.option("--no-quantize", "no_quantize", is_flag=True, default=False,
              help="Disable int8 dynamic quantization (enabled by default on cpu)")
@click.option("--no-cache", "no_cache", is_flag=True, default=False,
              help="Disable the embedding cache")
@click.option("--cache-size", "cache_size", type=int, default=None,
              help="Size of the embedding cache")
@click.option("--num-threads", "num_threads", type=int, default=None,
              help="Number of torch threads")
@click.option("--wrap", "wrap", type=str, default=None,
              help="For a model of Hugging Face that nothing wraps: the model of the package whose tokenizer, tagset and "
                   "disambiguation are used (e.g. lasla)")
@click.option("--disable-tasks", "disable_tasks", type=str, default=None,
              help="Comma separated list of columns that you do not want (the others are produced): the inverse of --tasks")
def tag(model: str, filepath: str, allowed_failure: int, batch_size: int, device: str, debug: bool,
        model_path: str,
        reset_patterns: bool, add_pattern: Iterable[str],
        no_tokenizer: bool = False,
        max_tokens: int = 64,
        tasks: str = None, no_quantize: bool = False, no_cache: bool = False,
        cache_size: int = None, num_threads: int = None, space_after: bool = True,
        disable_tasks: str = None, wrap: str = None):
    """ Tag as many [filepath] as you want with [model] """
    from tqdm import tqdm
    if space_after and no_tokenizer:
        raise click.UsageError(
            "--no-tokenizer cannot be used with the SpaceAfter column (the original spacing is lost in "
            "pre-tokenized input): add --no-space-after")
    if wrap:
        try:
            wrap_as(model, wrap)
        except ValueError as e:
            raise click.BadParameter(str(e), param_hint="--wrap") from e
    elif model in wrappers().values():
        click.echo("{} wraps {}".format(model, {v: k for k, v in wrappers().items()}[model]), err=True)
    try:
        utils.ensure_files(model, echo=lambda message: click.echo(message, err=True))
    except requests.RequestException as e:
        raise click.ClickException("The files that {} needs could not be downloaded ({}): check the connection, or run "
                                   "`pie-extended download {}` where there is one".format(model, e, model)) from e
    click.echo(click.style("Getting the tagger", bold=True))
    try:
        tagger = utils.get_tagger(
            model, batch_size=batch_size, device=device, model_path=model_path,
            quantize=not no_quantize, cache=not no_cache, cache_size=cache_size, num_threads=num_threads,
            disable=[t for t in disable_tasks.split(",") if t.strip()] if disable_tasks else None,
            tasks=[t for t in tasks.split(",") if t.strip()] if tasks else None
        )
    except ValueError as e:
        raise click.BadParameter(str(e), param_hint="--tasks/--disable-tasks") from e
    except PipelineNotFound as e:  # spaCy: nothing to `download`
        if debug:
            raise e
        raise click.ClickException(str(e)) from e
    except FileNotFoundError as e:
        if debug:
            raise e
        raise click.ClickException("{}: make sure that the files of the model are downloaded (`pie-extended download {}`)".format(
            e, model)) from e
    failures = []
    # Built once for all files: the tagger resets tokenizer and processors before each document
    pipeline = utils.get_pipeline(
        model, tagger, reset_exclude_patterns=reset_patterns,
        exclude_patterns=add_pattern, max_tokens=max_tokens,
        space_after=space_after)
    for file in tqdm(filepath):
        try:
            utils.tag_file(model, tagger, file, no_tokenizer=no_tokenizer, pipeline=pipeline)
        except Exception as E:
            failures.append((file, E))
            click.echo("{} could not be lemmatized".format(file))
            if debug:
                raise E
            if len(failures) > allowed_failure:
                click.echo(
                    click.style("Too many errors, stopping the process", fg="red")
                )
                for failure in failures:
                    print(failure)
                break
    if failures:  # The files that were tagged are written; the exit code tells that some were not
        raise click.ClickException("{} file(s) could not be tagged".format(len(failures)))


@pie_ext.command("install-addons")
@click.argument("model", type=MODEL)
def install(model):
    """ Install addons for specific models"""
    click.echo(click.style("Installing add-ons", bold=True))
    utils.get_addons(model)
    click.echo(click.style("Done", bold=True))


@pie_ext.command("build-lexicons")
@click.argument("category_key")
@click.argument("files", nargs=-1, required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--lemma_key", "lemma_key", default="lemma", help="Key in the TSV files that identifies the lemma")
@click.option("--dis_key", "disambiguation_key", default="Dis",
              help="Key in the TSV files that identifies the disambiguation index")
@click.option("--prefix", "prefix", default="./", help="Prefix of the JSON files that are written")
def build_lexicons(category_key: str, files: Iterable[str], lemma_key: str, disambiguation_key: str, prefix: str):
    """ Learn lexicons for the disambiguation of lemmas from [files] (TSV, with a header).

    [category_key] is the column that tells the disambiguation (for example pos): this writes
    PREFIX + category_key.json, PREFIX + straight.json and PREFIX + needs.json
    """
    from pie_extended.pipeline.disambiguators import detector
    detector.build_lexicons(prefix=prefix, category_key=category_key, lemma_key=lemma_key, files=files,
                            disambiguation_key=disambiguation_key)


@pie_ext.command("details")
@click.argument("model", type=MODEL)
@click.option("--model_path", type=str, default=None,
              help="Provide this with your own model path if you want to test it")
def details(model: str, model_path: str = None):
    """ Get details about known characters by the [model] """
    try:
        utils.ensure_files(model)
    except requests.RequestException as e:
        raise click.ClickException("The files that {} needs could not be downloaded: {}".format(model, e)) from e
    click.echo(click.style("Getting the tagger", bold=True))
    tagger = utils.get_tagger(model, model_path=model_path, quantize=False, cache=False)
    for engine, _ in getattr(tagger, "engines", []):
        annotator = getattr(engine, "annotator", None)
        if annotator is None:  # spaCy pipelines and Sôtêr have no vocabulary to list
            click.echo("{}: no list of characters".format(type(engine).__name__))
            continue
        table = [key for key in annotator.mle.char.table if not (key.startswith("<") and key.endswith(">"))]
        if all(len(key) == 1 and ord(key) < 256 for key in table):
            click.echo("{}: the model reads bytes: any text can be given".format(engine.repo))
        else:
            click.echo(sorted(table))
