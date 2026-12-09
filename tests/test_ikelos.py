from unittest import TestCase
from unittest.mock import patch

from pie_extended.cli.utils import get_model
from pie_extended.processes import greek


class TestIkelos(TestCase):
    def test_model_runs_the_ikelos_variant_of_papie(self):
        model = get_model("grc_ikelos")
        self.assertEqual(model.lang, "grc")
        self.assertEqual(model.Models, "<papie:biblissima-textes/pie-thunder-greek#ikelos-gold,lemma,pos>")
        self.assertIs(greek.PROCESSES["ikelos"].addons, greek.ikelos_addons)

    def test_addons_install_ikelos_at_the_commit_of_the_training(self):
        with patch.object(greek.subprocess, "call", return_value=0) as call:
            self.assertTrue(greek.ikelos_addons(get_model("grc_ikelos")))
        command = call.call_args[0][0]
        self.assertEqual(command[1:4], ["-m", "pip", "install"])
        self.assertIn("jmyerston/ikelos@d0f98292840e7eb827626b4961672ced51e7fcf3", command[-1])

    def test_same_tokenizer_as_grc(self):
        self.assertIs(greek.PROCESSES["ikelos"].pipeline, greek.grc_pipeline)
