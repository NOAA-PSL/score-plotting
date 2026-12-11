"""Test setup: tests never touch a real database or MPI.

score_db, score_hv and mpi4py (including any of their submodules) are replaced
by stand-ins before any score_plotting module is imported, so the tests need no
database credentials and no MPI installation. Tests that need data replace
score_db.score_db_base.handle_request (e.g. with pytest's monkeypatch).
"""

import importlib.abc
import importlib.machinery
import os
import pathlib
import sys
import types
from unittest import mock

os.environ.setdefault('MPLBACKEND', 'Agg')
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))

STUBBED_PACKAGES = ('score_db', 'score_hv', 'mpi4py')


class FakeComm:
    """Single-process stand-in for mpi4py.MPI.COMM_WORLD (rank 0 of 1)."""

    def Get_rank(self):
        return 0

    def Get_size(self):
        return 1

    def send(self, obj, dest, tag=0):
        raise RuntimeError('FakeComm has a single rank; nothing to send to')

    def recv(self, source=0, tag=0):
        raise RuntimeError('FakeComm has a single rank; nothing to receive')


class _StubModule(types.ModuleType):
    """Module whose missing attributes are MagicMocks (created on first use)."""

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        value = mock.MagicMock(name=f'{self.__name__}.{name}')
        setattr(self, name, value)
        return value


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Import hook that serves _StubModules for STUBBED_PACKAGES."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition('.')[0] in STUBBED_PACKAGES:
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        return _StubModule(spec.name)

    def exec_module(self, module):
        if module.__name__ == 'mpi4py':
            module.MPI = types.SimpleNamespace(COMM_WORLD=FakeComm())
        elif module.__name__ == 'mpi4py.MPI':
            module.COMM_WORLD = FakeComm()


sys.meta_path.insert(0, _StubFinder())
