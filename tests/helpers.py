"""Helpers shared by the tests"""
import contextlib
import sys


@contextlib.contextmanager
def stub_modules(**replacements):
    """ Puts modules in `sys.modules` (`None` forbids one), and puts back only these: `patch.dict(sys.modules)` also
    forgets what was imported meanwhile, and torch cannot be imported twice """
    missing = object()
    before = {name: sys.modules.get(name, missing) for name in replacements}
    sys.modules.update(replacements)
    try:
        yield
    finally:
        for name, module in before.items():
            if module is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
