"""Tests for process parallelism (``forge(n_jobs=...)``).

Every parallel path must return results identical to the sequential one:
items are independent and collected in input order.
"""
from __future__ import annotations

import multiprocessing as mp
import sys
from dataclasses import asdict

import numpy as np
import pytest

import forgedge.parallel as par
from forgedge import AlphaConfig, AlphaDiscovery, DiscoveryConfig, EventDiscovery, forge
from forgedge.alpha_discovery import discovery as ad_mod
from forgedge.alpha_discovery.rotation_cache import RotationNullCache, SearchNullAccumulator
from forgedge.timebudget import TimeBudget

from test_m2_fft_reuse import _table

_CFG = AlphaConfig(asset="SYN", timeframe="1H", horizon_grid=(1, 2, 3, 4))


class TestResolve:
    def test_values(self):
        assert par.resolve_n_jobs(None) == 1
        assert par.resolve_n_jobs(1) == 1
        assert par.resolve_n_jobs(3) == 3
        assert par.resolve_n_jobs(-1) >= 1

    @pytest.mark.parametrize("bad", [0, -2, 1.5, "2", True])
    def test_rejects(self, bad):
        with pytest.raises((ValueError, TypeError)):
            par.resolve_n_jobs(bad)

    def test_start_method(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "linux")
        assert par.start_method() == "fork"
        for plat in ("darwin", "win32"):
            monkeypatch.setattr(sys, "platform", plat)
            assert par.start_method() == "spawn"

    def test_daemon_stays_sequential(self, monkeypatch):
        monkeypatch.setattr(par, "can_fork_workers", lambda: False)
        assert par.effective_workers(8, 1000) == 1

    def test_small_pools_stay_sequential(self):
        assert par.effective_workers(4, 10, min_items_per_worker=32) == 1
        assert par.effective_workers(4, 1000, min_items_per_worker=32) == 4
        assert par.effective_workers(1, 1000) == 1


@pytest.fixture(scope="module")
def pipeline():
    df = _table()
    ed = EventDiscovery(df.copy(), DiscoveryConfig(timestamp_col="open_dt"))
    cands = ed.run()
    budget = TimeBudget.build(
        n_bars=len(ed.df), train_ratio=_CFG.train_ratio,
        horizon_bars=max(_CFG.horizon_grid), embargo_bars=_CFG.embargo_bars,
    )
    return ed, cands, budget


def _run_ad(ed, cands, budget, n_jobs, seeded=None):
    cache = RotationNullCache()
    acc = seeded.seeded() if seeded is not None else SearchNullAccumulator()
    contracts = AlphaDiscovery(
        ed.df, cands, _CFG, time_budget=budget,
        rotation_cache=cache, search_null=acc, n_jobs=n_jobs,
    ).run()
    return [repr(asdict(c)) for c in contracts], acc, cache


@pytest.mark.parametrize("method", ["fork", "spawn"])
def test_alpha_discovery_parallel_identical(pipeline, monkeypatch, method):
    if method not in mp.get_all_start_methods():
        pytest.skip(f"{method} unavailable")
    ed, cands, budget = pipeline
    # Force real workers on this small pool, under each start method.
    monkeypatch.setattr(ad_mod, "_MIN_CANDIDATES_PER_WORKER", 1)
    monkeypatch.setattr(par, "start_method", lambda: method)
    seq, acc1, cache1 = _run_ad(ed, cands, budget, 1)
    para, acc2, cache2 = _run_ad(ed, cands, budget, 2)
    assert para == seq
    np.testing.assert_array_equal(acc2.best, acc1.best)
    assert acc2.n_used == acc1.n_used
    assert acc2.covered == acc1.covered
    assert len(cache2) == len(cache1)


def test_alpha_discovery_parallel_seeded(pipeline, monkeypatch):
    # Pass-2 shape: a seeded accumulator + shared cache across passes.
    ed, cands, budget = pipeline
    monkeypatch.setattr(ad_mod, "_MIN_CANDIDATES_PER_WORKER", 1)
    half = cands[: len(cands) // 2]
    _, seed, _ = _run_ad(ed, half, budget, 1)
    seq, a1, _ = _run_ad(ed, cands, budget, 1, seeded=seed)
    para, a2, _ = _run_ad(ed, cands, budget, 3, seeded=seed)
    assert para == seq
    np.testing.assert_array_equal(a2.best, a1.best)
    assert a1.valid and a2.valid


@pytest.mark.slow
@pytest.mark.parametrize("two_pass", [True, False])
def test_forge_parallel_identical(monkeypatch, two_pass):
    from test_forge import _FAST_ED_CONFIG, _FAST_RD_CONFIG, _ohlc_kpi_table

    monkeypatch.setattr(ad_mod, "_MIN_CANDIDATES_PER_WORKER", 1)
    forge_mod = sys.modules["forgedge.forge"]
    monkeypatch.setattr(forge_mod, "_MIN_CONTRACTS_PER_WORKER", 1)
    kw = dict(
        asset="TEST", timeframe="4H",
        event_discovery_config=None if two_pass else _FAST_ED_CONFIG,
        rule_discovery_config=_FAST_RD_CONFIG,
        two_pass_composition=two_pass, progress=False,
    )
    df = _ohlc_kpi_table()
    seq = forge(df, n_jobs=1, **kw)
    para = forge(df, n_jobs=2, **kw)
    assert len(seq.rule_responses) > 0
    assert [repr(asdict(c)) for c in para.contracts] == [repr(asdict(c)) for c in seq.contracts]
    if seq.calibration is not None:
        assert para.calibration.null_arrays == seq.calibration.null_arrays
        assert para.calibration.tippett_p == seq.calibration.tippett_p
    assert [(c.alpha_id, r.verdict, r.rejection_reasons) for c, r in para.rule_responses] == \
        [(c.alpha_id, r.verdict, r.rejection_reasons) for c, r in seq.rule_responses]
    assert [repr(r.validated_rule) for _, r in para.rule_responses] == \
        [repr(r.validated_rule) for _, r in seq.rule_responses]


def test_forge_rejects_bad_n_jobs():
    with pytest.raises(ValueError):
        forge(_table(n=300), timeframe="1H", n_jobs=0, progress=False)


def test_ordered_map_pool_closed_when_exhausted(monkeypatch):
    """The worker pool must be torn down as soon as its results are consumed
    (forge's M3 loop used to leave it alive through M4)."""
    import multiprocessing as mp_
    if "fork" not in mp_.get_all_start_methods():
        pytest.skip("fork unavailable")
    monkeypatch.setattr(par, "start_method", lambda: "fork")
    gen = par.ordered_map(abs, list(range(-20, 0)), 2)
    out = []
    for x in gen:
        out.append(x)
    assert out == list(range(20, 0, -1))
    assert mp_.active_children() == []
