"""Notice that a run's A/B grades cannot be told from chance (#340)."""
from __future__ import annotations

import logging
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from forgedge import (
    AlphaConfig,
    AlphaDiscovery,
    DiscoveryConfig,
    EventDiscovery,
    PipelineContext,
    config_report,
    forge,
)
from forgedge.alpha_discovery import GradeSupport, assess_grade_support
from forgedge.alpha_discovery.grade_support import search_p_value
from forgedge.event_discovery.models import GateParams

from test_m2_fft_reuse import _table

_CFG = AlphaConfig(asset="SYN", timeframe="1H", horizon_grid=(1, 2, 3, 4))


def _contract(grade, n, p=0.5):
    return SimpleNamespace(
        alpha_score=SimpleNamespace(grade=grade) if grade else None,
        event_stats=SimpleNamespace(n_activations=n),
        derived_target=SimpleNamespace(p_search=p))


# ── The summary ──────────────────────────────────────────────────────────

def test_search_p_value():
    assert search_p_value(np.array([3.0, 1.0, 2.0, 3.0, 4.0])) == pytest.approx(3 / 5)
    assert search_p_value(np.array([3.0, -np.inf, 1.0])) == pytest.approx(1 / 2)
    for empty in (None, np.array([]), np.array([2.0]), np.array([-np.inf, 1.0])):
        assert np.isnan(search_p_value(empty))


def test_counts():
    contracts = [_contract("A", 50), _contract("B", 199), _contract("B", 200),
                 _contract("C", 10), _contract(None, 10, p=float("nan"))]
    s = assess_grade_support(contracts, 200, search_p=0.01)
    assert (s.n_graded, s.n_ab, s.n_ab_low, s.n_significant) == (4, 3, 2, 0)


def test_significant_across_candidates_pays_for_their_number():
    """One p of 0.01 counts among 10 candidates, not among 1,000."""
    few = [_contract("C", 500, p=0.01)] + [_contract("C", 500, p=0.9)] * 9
    many = [_contract("C", 500, p=0.01)] + [_contract("C", 500, p=0.9)] * 999
    assert assess_grade_support(few, 200).n_significant == 1
    assert assess_grade_support(many, 200).n_significant == 0


@pytest.mark.parametrize("n_ab,n_low,minimum,p,weak", [
    (10, 0, 200, 0.01, False),
    (10, 4, 200, 0.01, False),
    (10, 5, 200, 0.01, True),              # half of the A/B on too few cases
    (10, 0, 200, 0.06, True),              # the search does not beat its null
    (10, 0, 200, float("nan"), False),     # null not computed: no claim
    (10, 10, 0, 0.01, False),              # activation check disabled
    (0, 0, 200, 0.90, False),              # no A/B grade to doubt
])
def test_weak(n_ab, n_low, minimum, p, weak):
    s = GradeSupport(100, n_ab, n_low, minimum, p, 0)
    assert s.weak is weak
    assert ("not distinguishable from chance" in s.describe()) is weak


# ── Alpha Discovery ──────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def graded():
    ed = EventDiscovery(_table(), DiscoveryConfig(timestamp_col="open_dt"))
    events = ed.run()
    return ed, events


def _run(graded, **over):
    ed, events = graded
    return AlphaDiscovery(ed.df, events, replace(_CFG, **over)).run()


def test_the_notice_changes_no_result(graded):
    """Whatever the threshold, contracts differ only by the diagnostic."""
    off, on = _run(graded, min_grade_activations=0), _run(graded, min_grade_activations=10**9)
    n_ab = sum(c.alpha_score.grade in ("A", "B") for c in off)
    assert n_ab, "fixture must produce A/B grades"
    noted = 0
    for a, b in zip(off, on):
        extra = [d for d in b.diagnostics if d not in a.diagnostics]
        assert all("not distinguishable from chance" in d for d in extra)
        assert len(extra) == (b.alpha_score.grade in ("A", "B"))
        noted += len(extra)
        assert repr(replace(a, diagnostics=[])) == repr(replace(b, diagnostics=[]))
    assert noted == n_ab


def test_p_search_is_the_rotation_p_of_the_best_horizon(graded):
    contracts = _run(graded)
    ps = np.array([c.derived_target.p_search for c in contracts])
    assert np.isfinite(ps).any() and np.nanmin(ps) > 0 and np.nanmax(ps) <= 1
    for c in contracts:
        # Choosing the best horizon can only cost, never help.
        single = [p for p in c.derived_target.p_value_by_h.values() if np.isfinite(p)]
        if single and np.isfinite(c.derived_target.p_search):
            assert c.derived_target.p_search >= min(single) - 0.02


def test_negative_threshold_rejected():
    with pytest.raises(ValueError, match="min_grade_activations"):
        AlphaConfig(min_grade_activations=-1)


# ── forge() ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("two_pass", [True, False])
def test_forge_reports_once(caplog, capsys, two_pass):
    kw = dict(timeframe="1H", run_rule_discovery=False, run_registry=False, n_jobs=1,
              two_pass_composition=two_pass)
    with caplog.at_level(logging.INFO, logger="forgedge.forge"):
        r = forge(_table(), alpha_config=replace(_CFG, min_grade_activations=10**9),
                  progress=False, **kw)
    s = r.grade_support
    singles = r.grading_contracts if two_pass else r.contracts
    assert s.n_graded == len(singles) and np.isfinite(s.search_p)
    assert s.n_ab == s.n_ab_low > 0 and s.weak
    lines = [x for x in caplog.records if "grade support" in x.getMessage()]
    assert [x.levelno for x in lines] == [logging.WARNING]
    assert capsys.readouterr().err.count("grade support") == 0

    forge(_table(), alpha_config=replace(_CFG, min_grade_activations=10**9), progress=True, **kw)
    assert capsys.readouterr().err.count("grade support") == 1


def test_forge_without_the_fast_null_makes_no_claim_on_search_p():
    r = forge(_table(), alpha_config=_CFG, timeframe="1H", run_rule_discovery=False,
              run_registry=False, n_jobs=1, fast_null=False, progress=False)
    assert np.isnan(r.grade_support.search_p) and "search p=n/a" in r.grade_support.describe()


# ── config_report ────────────────────────────────────────────────────────

def _finding(months, tpm, alpha=None, timeframe="1D"):
    rep = config_report(
        DiscoveryConfig(gate_params=GateParams(min_tpm=tpm)), alpha or AlphaConfig(),
        ctx=PipelineContext(span_months=months, timeframe=timeframe))
    return next((f for f in rep.findings if f.code == "grade_activations_low"), None)


def test_config_report_warns_before_the_run():
    f = _finding(57, 1.0)                       # ~5 years of daily bars
    assert f is not None and f.level == "WARN"
    assert "circa 112 attivazioni" in f.message and "102 mesi" in f.message


def test_config_report_is_silent_when_there_is_enough():
    assert _finding(110, 1.0) is None           # 9 years at the same rate
    assert _finding(40, 24.0, timeframe="1H") is None
    assert _finding(57, 1.0, AlphaConfig(min_grade_activations=0)) is None
    assert _finding(57, 1.0, AlphaConfig(min_grade_activations=100)) is None
    assert _finding(None, 1.0) is None
