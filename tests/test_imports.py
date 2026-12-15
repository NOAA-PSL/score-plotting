"""Every module in the package imports (catches missing modules and syntax errors)."""

import importlib
import pkgutil
import sys

import pytest

import score_plotting

MODULES = sorted(m.name for m in pkgutil.walk_packages(score_plotting.__path__,
                                                        'score_plotting.'))


@pytest.mark.parametrize('module', MODULES)
def test_module_imports(module, monkeypatch):
    # some scripts parse command-line arguments when imported; give them none
    monkeypatch.setattr(sys, 'argv', [module])
    importlib.import_module(module)
