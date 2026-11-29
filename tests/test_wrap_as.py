import json
import tempfile
from unittest import TestCase

from click.testing import CliRunner

from pie_extended import wrappers as wrappers_module
from pie_extended.cli.main import pie_ext
from pie_extended.cli.utils import get_imports, get_model
from pie_extended.wrappers import generic, wrap_as
from tests.helpers import stub_modules


def fake_hub(tasks):
    def download(repo, name, revision=None):
        path = tempfile.mkdtemp() + "/config.json"
        with open(path, "w") as f:
            json.dump({"tasks": {task: {} for task in tasks}}, f)
        return path
    return stub_modules(huggingface_hub=type("Hub", (), {"hf_hub_download": staticmethod(download)}))


class TestWrapAs(TestCase):
    def setUp(self):
        self.addCleanup(wrappers_module.WRAP_AS.clear)

    def test_the_processes_of_a_package_for_a_model_that_has_none(self):
        wrap_as("someone/model#v", "lasla")
        with fake_hub(["lemma", "pos"]):
            module = generic("someone/model#v")
        self.assertIs(get_imports(module).get_iterator_and_processor, get_imports(get_model("lasla")).get_iterator_and_processor)
        self.assertEqual(module.DESC.lang, "lat")
        self.assertEqual(module.Models, "<papie:someone/model#v,lemma,pos>", "The heads are the ones of the model")

    def test_without_wrap_the_generic_processes(self):
        with fake_hub(["lemma"]):
            self.assertEqual(generic("someone/model#v").process, "simple:generic")

    def test_wrap_is_for_one_model_only(self):
        wrap_as("someone/model#v", "lasla")
        with fake_hub(["lemma"]):
            self.assertEqual(generic("someone/model#other").process, "simple:generic")

    def test_unknown_wrapper(self):
        with self.assertRaises(ValueError):
            wrap_as("someone/model#v", "nothing")

    def test_cli_option(self):
        self.assertIn("--wrap", CliRunner().invoke(pie_ext, ["tag", "--help"]).output)
        result = CliRunner().invoke(pie_ext, ["tag", "lasla", "/dev/null", "--wrap", "nothing"])
        self.assertNotEqual(result.exit_code, 0)
