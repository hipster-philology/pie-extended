from unittest import TestCase
from unittest.mock import patch

from click.testing import CliRunner

from pie_extended.cli.main import pie_ext
from pie_extended.cli.utils import all_but, get_imports, get_model, get_pipeline, get_tagger
from pie_extended.composite_tagger import CompositeTagger
from pie_extended.spec import model_spec
from pie_extended.wrappers import generic, hub_key, resolve, wrapper_of, wrappers

LATIN = "biblissima-textes/papie-latin#morph"


class TestMapping(TestCase):
    def test_every_model_of_the_package_that_runs_one_model_is_wrapped_by_its_hub_name(self):
        table = wrappers()
        self.assertEqual(table[LATIN], "lasla")
        self.assertEqual(table["biblissima-textes/papie-french#old-morph"], "fro")
        self.assertEqual(table["biblissima-textes/papie-french#middle-morph"], "frm")
        self.assertNotIn("biblissima-textes/papie-legacy#hy_xcl/*", {k for k in table if "grc" in k})

    def test_the_hub_name_gives_the_wrapper_of_the_alias(self):
        self.assertIs(get_model(LATIN), get_model("lasla"))
        self.assertIs(get_model("papie:" + LATIN + "@abc"), get_model("lasla"))
        self.assertEqual(resolve("lasla"), ("lasla", None))

    def test_unknown_name_lists_what_exists(self):
        with self.assertRaises(ValueError) as raised:
            resolve("nothing")
        self.assertIn("lasla", str(raised.exception))
        self.assertIn("organisation/repository#variant", str(raised.exception))

    def test_hub_key(self):
        self.assertEqual(hub_key("a/b"), "a/b")
        self.assertEqual(wrapper_of("a/b#c"), None)

    def test_list_shows_the_mapping(self):
        result = CliRunner().invoke(pie_ext, ["list"])
        self.assertIn("Wraps: " + LATIN, result.output)


class TestGenericWrapper(TestCase):
    def fake_config(self, tasks):
        import json
        import tempfile
        directory = tempfile.mkdtemp()
        path = directory + "/config.json"
        with open(path, "w") as f:
            json.dump({"tasks": {task: {} for task in tasks}}, f)
        return path

    def test_a_model_without_wrapper_gets_the_generic_one(self):
        hub = type("Hub", (), {"hf_hub_download": staticmethod(lambda repo, name, revision=None: self.fake_config(["lemma", "pos"]))})
        from tests.helpers import stub_modules
        with stub_modules(huggingface_hub=hub):
            module = generic("someone/model#v1@abc")
        self.assertEqual(module.Models, "<papie:someone/model#v1@abc,lemma,pos>")
        self.assertEqual(module.DOWNLOADS, [])
        iterator, processor = get_imports(module).get_iterator_and_processor()
        self.assertEqual(list(processor.set_tasks(["lemma", "pos"])), ["lemma", "pos"])

    def test_a_pack_has_no_known_tasks(self):
        with self.assertRaises(ValueError):
            generic("someone/legacy#pack/*")


class TestKeepSomeOutputs(TestCase):
    """ `--tasks` keeps columns, `--disable-tasks` removes columns: nothing that is not needed is loaded """
    def loaded(self, model, **kwargs):
        with patch.object(CompositeTagger, "add_model") as add_model:
            tagger = get_tagger(model, **kwargs)
        return tagger, [c[0] for c in add_model.call_args_list]

    def test_tasks_keeps_only_these_columns_and_heads(self):
        tagger, calls = self.loaded(LATIN, tasks=["lemma", "pos"])
        self.assertLess(len(calls[0][1:]), 9)
        self.assertEqual(tagger.selected_outputs, ["lemma", "pos"])

    def test_disable_is_the_inverse(self):
        spec = list(model_spec(get_model("lasla").Models))
        kept = all_but("lasla", ["morph", "Dis"], spec)
        self.assertEqual(kept, ["lemma", "pos", "treated"], "`treated` is a column too, it is kept if not disabled")
        _, calls = self.loaded("lasla", disable=["morph", "dis", "treated"])
        self.assertEqual(self.loaded("lasla", tasks=["lemma", "pos"])[1], calls)

    def test_same_columns_either_way(self):
        by_keeping, _ = self.loaded("lasla", tasks=["lemma", "pos"])
        by_disabling, _ = self.loaded("lasla", disable=["morph", "Dis", "treated"])
        self.assertEqual(by_keeping.selected_outputs, by_disabling.selected_outputs)

    def test_errors(self):
        spec = list(model_spec(get_model("lasla").Models))
        with self.assertRaises(ValueError) as raised:
            all_but("lasla", ["nope"], spec)
        self.assertIn("Available:", str(raised.exception))
        with self.assertRaises(ValueError) as raised:
            all_but("lasla", ["lemma", "pos", "morph", "Dis", "treated"], spec)
        self.assertIn("every task", str(raised.exception))
        with self.assertRaises(ValueError):
            get_tagger("lasla", tasks=["lemma"], disable=["pos"])

    def test_cli(self):
        result = CliRunner().invoke(pie_ext, ["tag", "--help"])
        self.assertIn("--disable-tasks", result.output)
        result = CliRunner().invoke(pie_ext, ["tag", "not a model", "/dev/null"])
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("Unknown model", result.output)

    def test_hub_name_pipeline(self):
        tagger, _ = self.loaded(LATIN, tasks=["lemma"])
        iterator, processor = get_pipeline(LATIN, tagger, space_after=False)
        self.assertIsNotNone(iterator)
