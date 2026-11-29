import os
import tempfile
from unittest import TestCase
from unittest.mock import patch

from click.testing import CliRunner

from pie_extended.cli import utils
from pie_extended.cli.main import pie_ext
from pie_extended.cli.utils import FilesNotDownloaded, ensure_files, get_model, get_tagger, missing_files
from pie_extended.composite_tagger import CompositeTagger


class Files:
    """ The files of `lasla` are somewhere else, and absent """
    def __enter__(self):
        self.directory = tempfile.TemporaryDirectory()
        self.patches = [patch.object(utils, "PATH", self.directory.name),
                        patch.object(utils, "get_path", lambda package, name: os.path.join(self.directory.name, package, name))]
        for p in self.patches:
            p.start()
        return self

    def __exit__(self, *args):
        for p in self.patches:
            p.stop()
        self.directory.cleanup()


class TestMissingFiles(TestCase):
    def test_what_is_missing_is_found(self):
        with Files():
            self.assertEqual([f.name for f in missing_files(get_model("lasla"))],
                             ["latin-straight.json", "latin-pos.json", "latin-needs.json"])
            self.assertEqual(missing_files(get_model("grc")), [], "A model with no extra file misses none")

    def test_the_error_says_what_to_do(self):
        with Files(), self.assertRaises(FilesNotDownloaded) as raised:
            get_tagger("lasla")
        self.assertIn("pie-extended download lasla", str(raised.exception))
        self.assertIsInstance(raised.exception, FileNotFoundError)

    def test_they_are_downloaded_when_asked_and_once(self):
        calls = []

        def fake_download(url, filename):
            calls.append(filename)
            with open(filename, "w") as f:
                f.write("{}")

        with Files(), patch.object(utils, "_download", fake_download):
            messages = []
            self.assertEqual(len(ensure_files("lasla", echo=messages.append)), 3)
            self.assertEqual(len(messages), 3)
            self.assertEqual(ensure_files("lasla"), [], "Nothing more to download")
            self.assertEqual(missing_files(get_model("lasla")), [])
        self.assertEqual(len(calls), 3)

    def test_the_command_downloads_them_and_goes_on(self):
        def fake_download(url, filename):
            with open(filename, "w") as f:
                f.write("{}")

        with Files(), patch.object(utils, "_download", fake_download), \
                patch.object(CompositeTagger, "add_model", side_effect=RuntimeError("stop here")):
            with tempfile.NamedTemporaryFile("w", suffix=".txt") as text:
                text.write("Arma")
                text.flush()
                result = CliRunner().invoke(pie_ext, ["tag", "lasla", text.name])
        self.assertIn("Downloading latin-pos.json", result.output)
        self.assertIsInstance(result.exception, RuntimeError, "It went on to load the model")


class TestExitCodes(TestCase):
    """ A command that did not do what was asked does not end with 0 """
    def test_a_file_that_cannot_be_tagged(self):
        with patch.object(utils, "get_tagger"), patch.object(utils, "get_pipeline"), \
                patch.object(utils, "tag_file", side_effect=ValueError("bad")), tempfile.NamedTemporaryFile("w", suffix=".txt") as text:
            result = CliRunner().invoke(pie_ext, ["tag", "grc", text.name])
        self.assertEqual(result.exit_code, 1)
        self.assertIn("could not be tagged", result.output)

    def test_a_model_that_cannot_be_loaded(self):
        with patch.object(utils, "get_tagger", side_effect=FileNotFoundError("nothing there")), \
                tempfile.NamedTemporaryFile("w", suffix=".txt") as text:
            result = CliRunner().invoke(pie_ext, ["tag", "grc", text.name])
        self.assertEqual(result.exit_code, 1)
        self.assertIn("pie-extended download grc", result.output)

    def test_what_works_ends_with_zero(self):
        with patch.object(utils, "get_tagger"), patch.object(utils, "get_pipeline"), patch.object(utils, "tag_file"), \
                tempfile.NamedTemporaryFile("w", suffix=".txt") as text:
            result = CliRunner().invoke(pie_ext, ["tag", "grc", text.name])
        self.assertEqual(result.exit_code, 0, result.output)


class TestDetails(TestCase):
    def tagger_with(self, table):
        from types import SimpleNamespace
        annotator = SimpleNamespace(mle=SimpleNamespace(char=SimpleNamespace(table={key: i for i, key in enumerate(table)})))
        return SimpleNamespace(engines=[(SimpleNamespace(annotator=annotator, repo="org/model"), ["lemma"])])

    def run_details(self, table):
        with patch.object(utils, "get_tagger", return_value=self.tagger_with(table)):
            return CliRunner().invoke(pie_ext, ["details", "grc"])

    def test_a_model_of_characters(self):
        result = self.run_details(["<UNK>", "<PAD>", "a", "é", "α"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("['a', 'é', 'α']", result.output)

    def test_a_model_of_bytes(self):
        result = self.run_details(["<UNK>", "<PAD>"] + [chr(i) for i in range(256)])
        self.assertIn("org/model: the model reads bytes", result.output)
