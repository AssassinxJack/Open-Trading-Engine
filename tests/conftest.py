"""Shared test setup."""
import importlib
import importlib.util
import os
from pathlib import Path
import random
import sys
import types

TESTS = Path(__file__).resolve().parent
sys.path[:0] = [str(TESTS.parent), str(TESTS), str(TESTS.parent / "tools")]

from move_tests import read_layout

_MOVED = {Path(name).stem: TESTS / folder / name for name, folder in read_layout().items()}


class _MovedTestModule(types.ModuleType):
    @property
    def __file__(self):
        # Pytest checks the actual file. Test code uses the original fixture base.
        return self.__spec__.origin


class _MovedTestLoader:
    def __init__(self, loader):
        self.loader = loader

    def create_module(self, spec):
        if self.loader is None:
            return importlib.import_module(spec.name.removeprefix("tests."))
        return self.loader.create_module(spec)

    def exec_module(self, module):
        if self.loader is None:
            return  # The flat import already executed the module.
        module.__class__ = _MovedTestModule
        module.__dict__["__file__"] = str(TESTS / Path(module.__spec__.origin).name)
        self.loader.exec_module(module)


class _MovedTestFinder:
    def find_spec(self, name, path=None, target=None):
        if name.startswith("tests.") and name[6:] in _MOVED:
            # The alias shares the flat module. Keep its file visible to inspect and PyTorch.
            return importlib.util.spec_from_loader(name, _MovedTestLoader(None), origin=str(_MOVED[name[6:]]))
        if name in _MOVED:
            for finder in sys.meta_path:
                if finder is self:
                    continue
                spec = finder.find_spec(name, [str(_MOVED[name].parent)], target)
                if spec is not None and spec.origin == str(_MOVED[name]):
                    # Preserve pytest's assertion rewriter when it supplies the loader.
                    spec.loader = _MovedTestLoader(spec.loader)
                    return spec


sys.meta_path.insert(0, _MovedTestFinder())


def _lazy_api(pkg, names):
    """Load dependency API modules only if a function is called so offline test collection avoids importing them."""
    full = f"{pkg}.api"
    if pkg in sys.modules or full in sys.modules:
        return
    spec = importlib.util.find_spec(pkg)
    if spec is None or not spec.origin:
        return
    real = {}

    def load():
        if "m" not in real:
            s = importlib.util.spec_from_file_location(full, os.path.join(os.path.dirname(spec.origin), "api.py"))
            real["m"] = importlib.util.module_from_spec(s)
            s.loader.exec_module(real["m"])
        return real["m"]

    mod = types.ModuleType(full)
    for name in names:
        setattr(mod, name, lambda *a, _n=name, **k: getattr(load(), _n)(*a, **k))
    sys.modules[full] = mod


_lazy_api("charset_normalizer", ("from_bytes", "from_fp", "from_path", "is_binary"))
_lazy_api("requests", ("delete", "get", "head", "options", "patch", "post", "put", "request"))

import risk  # noqa: E402

risk.FLAT_RECHECK_S = 0   # RISK's pause before it asks OKX a second time; the fake exchanges need none

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def no_round_costs_left_over(monkeypatch):
    monkeypatch.setenv("OKX_ROUND_COSTS", "")   # a made-up round sets it in this process; the next test starts without


@pytest.fixture(autouse=True)
def nobody_asks_claude(monkeypatch):
    monkeypatch.setenv("OKX_CLAUDE", "no-claude-in-the-tests")   # Disable external AI calls in parent and child test processes.


@pytest.fixture(autouse=True)
def clear_binance_share():
    from engine.market.live_inputs import BINANCE_SHARE

    BINANCE_SHARE.__init__()
    yield
    BINANCE_SHARE.__init__()


@pytest.fixture
def measured_costs(monkeypatch):
    """A made-up desk whose cost numbers count as measured (one order book, one Live fill): a round refuses assumed costs."""
    from engine.demo import fill_sim
    real = fill_sim.calibrate
    monkeypatch.setattr(fill_sim, "calibrate", lambda _logs: {**real(None), "books_read": 1, "live_fills": 1})


@pytest.fixture(autouse=True)
def crowd_credential_fixture(request, monkeypatch):
    if request.node.path.name == "test_crowd.py":
        request.getfixturevalue("no_key_unless_a_test_writes_one")
        import crowd

        fixture = request.getfixturevalue("tmp_path") / "coinalyze-fixture.txt"
        monkeypatch.setattr(crowd, "KEY_FILE", fixture)


def pytest_collection_modifyitems(items):
    """Fix the shuffled test order so dependencies between tests can be reproduced."""
    if seed := os.environ.get("RELEASE_SEED"):
        random.Random(seed).shuffle(items)


def pytest_configure(config):
    config.addinivalue_line("markers", "real_window: look for the real Configure OKX Keys window")
    config.addinivalue_line("markers", "four_accounts: Demo's rule of who has an account holds (engine/demo/places.py)")


OLD_ROUND = {"test_compass_historical_inputs", "test_compass_publication", "test_compass_round", "test_compass_scheduler_recovery", "test_compass_windows",
             "test_research_round", "test_round_plan", "test_strategy_round", "test_train_pause"}


@pytest.fixture(autouse=True)
def the_old_round(request, monkeypatch):
    """A new round is a One Engine round. The old round's code stays until its own deletion, for a round that was stopped, and so do its tests."""
    if request.node.path.stem in OLD_ROUND:
        from engine.learning import auto_train
        monkeypatch.setattr(auto_train, "ENGINE", False)


@pytest.fixture(autouse=True)
def old_demo_accounts(request, monkeypatch):
    """The old lanes' code is still there until its own deletion release, and so are its tests: they make their accounts."""
    if request.node.get_closest_marker("four_accounts") is None:
        from engine.demo import places
        monkeypatch.setattr(places, "free", lambda *_: True)
