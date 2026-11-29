import importlib.util
import os
import subprocess
import sys
from unittest import TestCase, skipUnless
from unittest.mock import patch

from click.testing import CliRunner

from pie_extended.cli.main import pie_ext
from tests.helpers import stub_modules
from pie_extended.cli.utils import get_model, get_tagger, download
from pie_extended.composite_tagger import CompositeTagger
from pie_extended.spec import model_spec
from pie_extended.spacy_tagger import SpacyTagger
from pie_extended.papie import PapieTagger, parse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAS_PAPIE = importlib.util.find_spec("papie") is not None


LATIN_TASKS = ("Mood_Tense_Voice", "Gend", "Person", "Deg", "lemma", "pos", "Numb", "Dis", "Case")


class FakeAnnotator:
    """ What `papie.hub.from_pretrained` gives, without a model """
    tasks = ["lemma", "pos"]
    quantized = False

    def only(self, *tasks):
        self.kept = tasks
        return self

    def quantize(self):
        self.quantized = True
        return self

    def annotate(self, sentences, batch_size=64, workers=1):
        self.batch_size = batch_size
        return [[{"token": t, "lemma": t.lower(), "pos": "P" + str(i)} for i, t in enumerate(s)] for s in sentences]


def fake_hub(calls):
    def from_pretrained(repo, variant=None, revision=None, device="cpu"):
        calls.append((repo, variant, revision, device))
        return FakeAnnotator()
    return type("Hub", (), {"from_pretrained": staticmethod(from_pretrained)})


class TestPapieTagger(TestCase):
    def loaded(self, **kwargs):
        calls = []
        with stub_modules(papie=type("P", (), {}), **{"papie.hub": fake_hub(calls)}):
            engine = PapieTagger("org/repo", "base", "abc", **kwargs).load()
        return engine, calls

    def test_name(self):
        self.assertEqual(parse("papie:org/repo#base@abc"), ("org/repo", "base", "abc"))
        self.assertEqual(parse("org/repo"), ("org/repo", None, None))
        with self.assertRaises(ValueError):
            parse("papie:#base")

    def test_loaded_from_the_hub_with_variant_and_revision_and_quantized(self):
        engine, calls = self.loaded()
        self.assertEqual(calls, [("org/repo", "base", "abc", "cpu")])
        self.assertTrue(engine.annotator.quantized)
        self.assertEqual(engine.tasks, ["lemma", "pos"])

    def test_no_quantization_on_a_gpu_or_when_refused(self):
        self.assertFalse(self.loaded(quantize=False)[0].annotator.quantized)
        self.assertFalse(self.loaded(device="cuda")[0].annotator.quantized)

    def test_tasks_contract(self):
        engine, _ = self.loaded()
        tagged, tasks = engine.tag([["A", "b"], ["C"]])
        self.assertEqual(tasks, ["lemma", "pos"])
        self.assertEqual(tagged, [[("A", ("a", "P0")), ("b", ("b", "P1"))], [("C", ("c", "P0"))]])

    def test_only_the_tasks_asked_for_and_with_the_names_of_the_package(self):
        engine, _ = self.loaded(tasks=["POS"])
        self.assertEqual(engine.annotator.kept, ("pos",), "The other heads are not run")
        self.assertEqual(engine.tag([["a"]]), ([[("a", ("P0",))]], ["POS"]))

    def test_unknown_task(self):
        with self.assertRaises(ValueError) as raised:
            self.loaded(tasks=["morph"])
        self.assertIn("gives lemma, pos", str(raised.exception))

    def test_missing_library_says_how_to_install_it(self):
        with stub_modules(papie=None, **{"papie.hub": None}):
            with self.assertRaises(ImportError) as raised:
                PapieTagger("org/repo").load()
        self.assertIn("pie-extended[papie]", str(raised.exception))


class TestInTheCompositeTagger(TestCase):
    def test_engine_names(self):
        self.assertEqual(CompositeTagger.engine_of("papie:org/r#v")[0], "papie")
        self.assertEqual(CompositeTagger.engine_of("grc_perseus_sm")[0], "spacy")

    def test_papie_with_another_engine_and_one_engine_for_a_task(self):
        tagger = CompositeTagger()
        with patch.object(PapieTagger, "load", lambda self: self), patch.object(SpacyTagger, "add_model"):
            tagger.add_model("papie:org/repo#v", "lemma")
            tagger.add_model("grc_perseus_sm", "pos")
            with self.assertRaises(ValueError):
                tagger.add_model("papie:org/other", "lemma")   # already given
        self.assertEqual([type(e).__name__ for e, _ in tagger.engines], ["PapieTagger", "SpacyTagger"])

    def test_pack_of_networks(self):
        """ A pack is every network of a repository that starts with a name (`pack/*`): one per task """
        calls = []
        pack = type("Hub", (), {"from_pretrained_pack": staticmethod(
            lambda repo, name, revision=None, device="cpu": calls.append((repo, name, revision)) or FakeAnnotator()),
            "from_pretrained": staticmethod(lambda *a, **k: self.fail("A pack is not one model"))})
        with stub_modules(papie=type("P", (), {}), **{"papie.hub": pack}):
            PapieTagger("org/legacy", "hy_xcl/*", "abc").load()
        self.assertEqual(calls, [("org/legacy", "hy_xcl", "abc")])


class TestModels(TestCase):
    """ What the packages say, and what `get_tagger` does with it """
    MODELS = {
        "lasla": ("biblissima-textes/papie-latin#morph", 9), "fro": ("biblissima-textes/papie-french#old-morph", 9),
        "frm": ("biblissima-textes/papie-french#middle-morph", 9), "freem": ("biblissima-textes/papie-legacy#freem/*", 8),
        "grc": ("biblissima-textes/papie-greek#gold", 2), "dum": ("biblissima-textes/papie-legacy#dum/*", 1), "occ_cont": ("biblissima-textes/papie-legacy#occ_cont/*", 2),
        "osp": ("biblissima-textes/papie-legacy#osp/*", 2), "hy_hye": ("biblissima-textes/papie-legacy#hy_hye/*", 25),
        "hy_hyw": ("biblissima-textes/papie-legacy#hy_hyw/*", 30), "hy_xcl": ("biblissima-textes/papie-legacy#hy_xcl/*", 15),
    }

    def test_every_model_of_the_package_is_on_hugging_face(self):
        for name, (where, size) in self.MODELS.items():
            (path, tasks), = model_spec(get_model(name).Models)
            self.assertEqual((path, len(tasks)), ("papie:" + where, size), name)

    def loaded(self, model, **kwargs):
        with patch.object(CompositeTagger, "add_model") as add_model:
            tagger = get_tagger(model, **kwargs)
        return type(tagger).__name__, [c[0] for c in add_model.call_args_list]

    def test_get_tagger_loads_the_engine_of_papie(self):
        kind, calls = self.loaded("lasla", tasks=["lemma", "pos"])
        self.assertEqual(kind, "CompositeTagger")
        self.assertEqual(calls[0][0], "papie:biblissima-textes/papie-latin#morph")
        self.assertLess(len(calls[0][1:]), 9, "Only the heads that are needed")
        self.assertTrue({"lemma", "pos"} <= set(calls[0][1:]))

    def test_model_path_gives_another_model(self):
        _, calls = self.loaded("lasla", model_path="<papie:org/x#y,lemma>")
        self.assertEqual(calls, [("papie:org/x#y", "lemma")])

    def test_download_fetches_the_files_and_the_models(self):
        calls = []
        hub = type("Hub", (), {"snapshot_download": staticmethod(lambda repo, **kw: calls.append((repo, kw)))})
        with stub_modules(huggingface_hub=hub), patch("pie_extended.cli.utils._download"):
            done = list(download("dum"))
        self.assertEqual(done, [1, "biblissima-textes/papie-legacy#dum/*"])
        self.assertEqual(calls, [("biblissima-textes/papie-legacy",
                                  {"revision": None, "allow_patterns": ["papie.json", "pie_thunder.json", "dum/*"]})])

    def test_no_download_option_left_for_a_provider(self):
        result = CliRunner().invoke(pie_ext, ["tag", "--help"])
        self.assertNotIn("--provider", result.output)


class TestEachBackendIsOptional(TestCase):
    def run_without(self, *libraries):
        code = (
            "import sys\nfor lib in {libs!r}: sys.modules[lib] = None\n"
            "import pie_extended.cli.main, pie_extended.backends\n"
            "from pie_extended.cli.utils import get_tagger\n"
            "try:\n    get_tagger('lasla')\nexcept ImportError as error:\n    print(error)\n"
        ).format(libs=list(libraries))
        return subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, cwd=ROOT)

    def test_everything_imports_without_papie_and_a_model_says_what_to_install(self):
        result = self.run_without("pie", "papie", "spacy", "transformers")
        self.assertEqual(result.returncode, 0, result.stderr[-1500:])
        self.assertIn("papie", result.stdout)


@skipUnless(HAS_PAPIE and os.environ.get("PIE_EXTENDED_HUB_TESTS"), "Needs papie and the Hub (PIE_EXTENDED_HUB_TESTS=1)")
class TestWithTheRealModel(TestCase):
    def test_latin(self):
        from pie_extended.cli.utils import get_pipeline
        tagger = get_tagger("lasla")
        iterator, processor = get_pipeline("lasla", tagger, space_after=False)
        annotations = {a["form"]: a for a in tagger.tag_str("Gallia est omnis divisa", iterator=iterator, processor=processor)}
        self.assertTrue(annotations["est"]["lemma"].startswith("sum"))  # the lemmas of LASLA are numbered (sum1)
        self.assertIn("Numb=Sing", annotations["Gallia"]["morph"], "The morphology comes with it")
        self.assertEqual(annotations["Gallia"]["pos"], "NOMpro")
