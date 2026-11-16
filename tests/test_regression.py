"""End-to-end: the same check CI runs, plus the deliberately bad change it must catch.

Loads real embedding models; marked so it can be deselected locally with -m 'not models'.
"""

import pytest

from groundtruth.config import Config
from groundtruth.evaluate import load, run_eval
from groundtruth.gate import check

from .conftest import ROOT

pytestmark = pytest.mark.models
CORPUS, GOLDEN = ROOT / "data" / "corpus", ROOT / "data" / "golden" / "golden_v1.jsonl"


@pytest.fixture(scope="module")
def baseline():
    return load(ROOT / "baselines" / "production.json")


def _run(name):
    return run_eval(Config.load(ROOT / "configs" / f"{name}.yaml"), CORPUS, GOLDEN, log=lambda *_: None)


def test_production_config_holds_the_baseline(baseline):
    assert check(baseline, _run("production"), max_drop=1.0).passed


def test_gate_catches_the_bad_change(baseline):
    res = check(baseline, _run("bad_change"), max_drop=1.0)
    assert not res.passed, res.report
