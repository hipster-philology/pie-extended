import contextlib
import io
import os
import re
from unittest import TestCase

DOC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "extending.md")
BLOCK = re.compile(r"^```(\w+)\n(.*?)^```$", re.S | re.M)


class TestExtendingDocumentation(TestCase):
    """ The code of `docs/extending.md` runs as it is written, and gives what the page says it gives.

    The blocks written ```python are run, one after the other, in the same namespace; the ```text block that follows one is
    what it prints. The blocks written ```py need a model, the network or a change of the package: they are not run.
    """
    def test_the_examples_run_and_print_what_is_written(self):
        with open(DOC, encoding="utf-8") as f:
            blocks = BLOCK.findall(f.read())
        namespace, ran, checked = {}, 0, 0
        for index, (language, code) in enumerate(blocks):
            if language != "python":
                continue
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                exec(compile(code, "extending.md block {}".format(index), "exec"), namespace)  # noqa: S102
            ran += 1
            if index + 1 < len(blocks) and blocks[index + 1][0] == "text":
                self.assertEqual(printed.getvalue().strip(), blocks[index + 1][1].strip(), "block {}".format(index))
                checked += 1
        self.assertGreaterEqual(ran, 4)
        self.assertGreaterEqual(checked, 4)
