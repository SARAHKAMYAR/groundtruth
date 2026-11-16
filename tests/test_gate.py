import pytest

from groundtruth.gate import check

from .conftest import make_run

BASE = {f"q{i}": 1.0 for i in range(100)}


def test_gate_passes_within_tolerance():
    cand = dict(BASE, q0=0.0)  # -1.0 point exactly: allowed
    assert check(make_run("base", "fp", BASE), make_run("cand", "fp", cand), max_drop=1.0).passed


def test_gate_fails_beyond_tolerance():
    cand = dict(BASE, q0=0.0, q1=0.5)  # -1.5 points
    res = check(make_run("base", "fp", BASE), make_run("cand", "fp", cand), max_drop=1.0)
    assert not res.passed and res.delta_points == pytest.approx(-1.5)
    assert "FAIL" in res.report and "q0" in res.report


def test_gate_refuses_to_compare_different_datasets():
    with pytest.raises(SystemExit, match="fingerprint mismatch"):
        check(make_run("base", "v1", BASE), make_run("cand", "v2", BASE))
    assert check(make_run("base", "v1", BASE), make_run("cand", "v2", BASE), allow_dataset_change=True).passed


def test_gate_writes_github_step_summary(tmp_path, monkeypatch):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    check(make_run("base", "fp", BASE), make_run("cand", "fp", BASE))
    assert "Groundtruth retrieval gate: PASS" in summary.read_text()


# ---- regression tests for audit findings (gate could pass on incomparable runs) ----

from groundtruth.gate import GateError  # noqa: E402


def test_gate_refuses_zero_query_candidate():
    empty = make_run("cand", "fp", {"q0": 1.0})
    empty["queries"] = []
    with pytest.raises(GateError, match="zero queries"):
        check(make_run("base", "fp", BASE), empty)


def test_gate_refuses_candidate_that_skipped_hard_queries():
    easy_only = make_run("cand", "fp", {q: 1.0 for q in list(BASE)[:60]})
    with pytest.raises(GateError, match="not evaluated on the baseline's queries"):
        check(make_run("base", "fp", BASE), easy_only)


def test_gate_scores_per_query_rows_not_the_stored_summary():
    cand = make_run("cand", "fp", dict(BASE, q0=0.0, q1=0.0))  # really -2 pts
    cand["overall"]["recall@10"] = 1.0  # a stale or tampered summary must not matter
    assert not check(make_run("base", "fp", BASE), cand).passed


def test_gate_refuses_changed_or_unpinned_corpus():
    base, cand = make_run("base", "fp", BASE), make_run("cand", "fp", BASE)
    cand["meta"]["corpus_fingerprint"] = "corpus-without-distractors"
    with pytest.raises(GateError, match="corpus fingerprint"):
        check(base, cand)
    del base["meta"]["corpus_fingerprint"]
    with pytest.raises(GateError, match="corpus fingerprint"):
        check(base, make_run("cand", "fp", BASE))
    assert check(base, cand, allow_corpus_change=True).passed


def test_gate_cli_exits_nonzero_on_empty_candidate(tmp_path):
    import json
    import subprocess
    import sys

    base, cand = make_run("base", "fp", BASE), make_run("cand", "fp", BASE)
    cand["queries"] = []
    (tmp_path / "b.json").write_text(json.dumps(base))
    (tmp_path / "c.json").write_text(json.dumps(cand))
    r = subprocess.run([sys.executable, "-m", "groundtruth.cli", "gate", "--baseline", str(tmp_path / "b.json"),
                        "--candidate", str(tmp_path / "c.json")], capture_output=True, text=True)
    assert r.returncode != 0 and "zero queries" in (r.stderr + r.stdout)
